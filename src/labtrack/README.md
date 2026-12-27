# Camera Lab tracking

Use `LiveTracker` for streaming. Use `track` to reproduce the retrospective Shift 03 experiment. Both consume calibrated detections. Only the independent [benchmark](../labbenchmark) reads reference trajectories.

## Live inference

```python
from labinputs.detector import LabDetector
from labtrack import LiveTracker

def follow(rig, stream, hz=6):
    detector = LabDetector("cnn", fps=hz)
    tracker = LiveTracker(rig, appearance=True)
    for seconds, views in stream:
        # Each synchronized batch contains (camera name, calibration, BGR image, boxes).
        # The CNN ignores the last field. Pass [] for boxes.
        groups = detector.detect_batch(views)
        hits = [hit for group in groups for hit in group]
        yield seconds, tracker.update(hits, seconds), groups
```

Pass each time once, in increasing seconds. Missing cameras are fine. Submit an empty batch when no observations arrive. Each image is a centered 1024 × 1024 fisheye frame. The rig is a list of calibration dictionaries with `K`, `D`, `H`, and camera center `C`. Integer `cam` values identify cameras, for example 19 for F19. Preserve these values when selecting a subset.

The detector predicts a center and floor point on the raw image. The tracker combines the projected contact with a height-adjusted center estimate. It normalizes distances by median camera height and fuses nearby observations with one vote per camera. A Hungarian assignment combines motion and confidence with cosine similarity between person embeddings. The forklift path uses geometry, confidence and foreground motion. A driver follows a cab through occlusion only after repeated nearby observations during movement.

Worker stabilization is on by default. For gaps under half a second, the tracker predicts the next position from the last position and velocity. It gives the new measurement a weight of `dt / (dt + 0.22)`, with `dt` in seconds. A sustained series of observations can confirm a worker with a mean score of at least 0.63 over at least 450 ms. Repeated multi-view support has its own confirmation rule. The filter skips forklift and linked driver positions. Use `LiveTracker(rig, stabilize_people=False)` or `warehouse --no-stabilize-people` to opt out. Use `appearance=False` separately to disable appearance costs.

There is one global tracker. The client projects each camera's observations to the same floor and groups nearby observations **before** assigning track IDs. It does not produce separate per-camera tracklets first. Later offline linking acts on global fragments.

In the default live demo, OSNet refreshes appearances for both new and existing people. Each update selects up to four cameras that went longest without a refresh, then up to four high-confidence person crops per selected camera. A view is eligible again after 160 ms of source time. Adjust `--reid-batch` and `--reid-per-view` to change these limits. When a match has an embedding, the track blends 83% of the previous descriptor with 17% of the new one and normalizes the result. Without an embedding, the existing descriptor stays intact. With `--cloud-pose --reid-policy events`, [the scheduler](reid.py) prioritizes ambiguous assignments, new people, reacquisitions and periodic refreshes. It requests at most one crop per candidate across views.

Each call returns confirmed `tracking.Track` objects. The tracker writes their IDs back to matching `Hit.identity` fields. Zero means unassigned. A returned track with `inferred=True` represents an occluded driver with a currently observed vehicle. Startup confirmation delays the first output. Later calls never rewrite previously emitted positions. Async fusion can also emit short inferred tracks during gaps. See the [streaming guide](../../README.md#asynchronous-fusion-at-6-hz).

## Retrospective replay

```python
import json
from pathlib import Path
from labtrack import track, live_replay

cache = Path("run/lab-3hz/cnn")
rig = json.loads((cache / "estimates.json").read_text())
offline = track(rig, cache)
online = live_replay(rig, cache, past_motion=True)
```

Use [the benchmark](../labbenchmark) to build the cache. The archived 30 Hz run uses the original motion estimates computed from the whole clip. Use those only for retrospective scoring. Set `past_motion=True` only with caches generated using previous frames, such as the 3 Hz cache above. Leaving it off skips cached motion altogether.

The retrospective implementation ports Camera Lab's Shift 03 person fusion, vehicle consensus, segment linking and handoff passes. It associates vehicles at up to 30 Hz and people at up to 6 Hz. It can join track fragments using later observations, reconcile overlaps, interpolate short gaps and smooth paths. The full-rate archive reproduces the original track rows across all 3,600 frames. A lower-rate detector changes the observations available to these passes.

Both replay functions return a 30 Hz timeline. Each row is `[id, x, y, 0, null, 0, observed_cameras, class]` in JSON. Coordinates are in the calibration's floor units. Empty camera lists indicate an inferred or interpolated observation. IDs are local to a run. The live replay helper evaluates the forward-only tracker at the embedding cadence, up to 6 Hz, leaving intermediate slots empty. Score live outputs at their actual sample times.

Each camera contributes the following files.

- `hits/F19.json` stores `fps` and a list of `frames`. Each detection is `[vehicle, confidence, center_u, center_v, floor_u, floor_v]`, with 0 for people and 1 for forklifts.
- `motion/F19.npy` contains a foreground score per detection, flattened in frame order.
- `reid/F19.npz` contains `ix`, the flattened indices for person observations at embedding ticks, and `vec`, their 512-dimensional OSNet vectors.

Run `uv run --frozen python -m unittest -v labtrack.test_tracker` from the repository root for deterministic tests with synthetic calibration and detections.
