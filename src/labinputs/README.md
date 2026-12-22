# Camera Lab inputs

## Bring your own fisheyes

Copy [site.example.json](site.example.json) outside the repository. Replace the example measurements with your calibration. Add one entry per camera. Set each URL in its named environment variable, keeping credentials and camera tokens out of JSON and shell history. For UniFi Protect, use a raw circular camera stream. A dewarped panorama, virtual PTZ crop or pinhole camera requires a different projection.

| Field | Meaning |
| --- | --- |
| `cam` | Unique integer 0–99. The reader for camera 3 is named `F03`. |
| `url_env` | Name of an environment variable containing the complete RTSP or RTSPS URL. The reader uses TCP. |
| `size`, `diameter` | Decoded width and height, then diameter of the visible lens circle in source pixels. Diameter defaults to the shorter side. |
| `K`, `D` | OpenCV fisheye intrinsics in native pixel-center coordinates and four radial coefficients. Keep the stream resolution fixed. |
| `C` | Camera center `[X, Y, height]` in the common warehouse coordinate system, with the floor at Z = 0. Use the same units across cameras. |
| `H` | 3×3 homography from **undistorted normalized rays** to floor coordinates. |
| `points` | Alternative to `H`. Supply at least four well-spaced `[u, v, X, Y]` correspondences between raw image pixels and measured points on the floor. The reader undistorts them and fits the homography. Check additional landmarks in overlaps before evaluating tracks. |

RTSPS requests certificate verification by default. For a private CA, configure trust in the decoder environment. The optional `"tls_verify": false` setting disables certificate verification and is intended for isolated tests with a self-signed server.

The following local check opens all readers, runs the contact CNN and OSNet on a fresh set of views, and closes each reader. Run it from the repository root after setting the camera URL environment variables.

```bash
uv run --frozen python - /path/to/site.json <<'PY'
import sys, time
from labinputs import LabDetector
from liveinputs import open_site

detector = LabDetector("cnn")
rig, sources = open_site(sys.argv[1])
try:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        images = {name: reader.read(0) for name, reader in sources.items()}
        if all(image is not None for image in images.values()):
            batch = []
            for cam in rig:
                name = f"F{cam['cam']:02d}"
                batch.append((name, cam, images[name], []))
            groups = detector.detect_batch(batch)
            print({name: len(hits) for name, hits in zip(sources, groups)})
            break
        time.sleep(0.05)
    else:
        raise SystemExit({name: r.status for name, r in sources.items()})
finally:
    for reader in sources.values():
        reader.close()
PY
```

Each reader keeps only its newest decoded image and returns `None` during reconnects or after two seconds without an update. This favors low latency. The images are sampled together on the host, without hardware synchronization or compensation for individual network delays. The decoder centers and scales each circle to 1024 × 1024 BGR before detection. The returned rig uses the same pixel space. A resolution mismatch stops that input until the calibration is corrected.

For RF-DETR or hybrid inference pass the raw predictions for each normalized image in place of `[]`, in the same 1024-pixel coordinates. Keep one detector per replay so its background model can update per camera. Pass `fps` for the actual analysis cadence and `describe=False` between appearance updates if needed. The live tracker consumes all views for each increasing timestamp together.

## Warehouse replay

The demo uses [Shift 02 calibration](shift02.json) registered to the reconstructed floor. [aligned_rig](rig.py) fits a common scale, yaw and translation to corresponding camera centers and skips prior-only public estimates when fitting. It uses no person positions, forklift trajectories or identities. This registration is specific to the same warehouse and fixed mounts. External sites use the supplied calibration directly.

[LabDetector](detector.py) decodes the [contact CNN and OSNet](../../assets/README.md) and accepts optional [RF-DETR boxes](../rf.py). The CNN predicts a floor contact. A box has no measured contact, so its projection uses a class-specific height prior. In hybrid mode a matched CNN contact takes precedence. The detector preserves people near forklift cabs for the tracker. OSNet compares radial crops of people. Forklift matching uses geometry and motion. The pose overlays are separate from the contact estimation.

[extract](build.py) can rebuild observations on the two-minute videos at 3, 6 or 30 Hz. The sampled comparison uses saved RF-DETR outputs at 3 Hz and recomputes appearance and causal background motion. [fetch](archive.py) instead downloads the SHA-256-pinned 30 Hz Camera Lab observations for the original retrospective benchmark. That archive includes 6 Hz person descriptors, a full-clip median background motion score, and the original calibration. Live input uses a running background computed from past frames. OpenCV video decoding can also differ slightly from the original Apple video decoder.

| Cache entry | Data |
| --- | --- |
| `hits/F00.json` | `fps` and frame lists of `[is_vehicle, confidence, center_u, center_v, floor_u, floor_v]` in raw 1024-pixel space. |
| `motion/F00.npy` | Foreground fraction for each detection in flattened frame order. |
| `reid/F00.npz` | `ix` indexes sampled people in that same order. `vec` stores their 512-dimensional descriptors. |

The archive contains detector observations, without tracking results or ground-truth identities. The tracker reruns for each evaluation. Benchmark scores are specific to the recorded warehouse. Check performance separately on a new site.
