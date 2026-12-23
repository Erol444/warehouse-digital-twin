# Warehouse digital twin

![Warehouse digital twin flanked by six synchronized fisheye views with worker and forklift keypoints](assets/warehouse.gif)

Follow people and forklifts across overhead fisheyes as the video arrives. The demo streams the [two-minute warehouse shift](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) at playback speed or takes calibrated **RTSP / RTSPS** feeds. [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) runs RF-DETR. The local client fuses observations, matches identities with OSNet and updates [Rerun](https://rerun.io/) during inference.

The GIF shows the original Camera Lab visualization of the simulated warehouse. The live client uses Rerun. An operator can inspect the whole floor, six annotated camera panes and the same track ID in overlapping views.

[Tracking benchmarks](src/labbenchmark/) · [Camera setup](src/labinputs/) · [Keypoint models](src/pose/) · [Detector weights](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v2.0.0) · [Tracking data](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v3.0.0)

## Run the recorded warehouse live

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), Git and [Blender 5.1](https://www.blender.org/download/). Put Blender on PATH or set `BLENDER` to its executable. The standard macOS application path also works. Allow several GB of free space. No Hugging Face login is required.

```bash
git clone https://github.com/Erol444/warehouse-digital-twin.git
cd warehouse-digital-twin
uv python install 3.11
uv sync --frozen
uv run --frozen warehouse --prepare-only
```

Preparation verifies all 36 videos, checks the shared fisheye lens, matches SIFT features across views, refines poses with bundle adjustment and builds the [Blender scene](src/solver/README.md). The [original Opus 5.6 brief](src/solver/original-brief.txt) asked for matching and bundle adjustment. Opus chose SIFT and wrote the reconstruction scripts. This repo runs the [adapted scripts](src/solver/README.md) locally using the first frame of each video and a prior layout for this warehouse. No Claude API key is required.

The [calibration sweep](src/solver/README.md#calibration-results) tested 69 configurations. Preparation now uses the winning `circle` + `13-recall` settings for these full 180° images. The demo automatically rebuilds older caches. F10, F16 and F27 depend on architectural priors. Inspect `run/quality.json`. The fixed-site demo registers [earlier Shift 02 calibration](src/labinputs/shift02.json) to the new floor using estimated camera centers. Use `--fresh-rig` to evaluate the new fit alone. No reference tracks are loaded by the live client.

**Cloud previews are metered**, including startup. The 36-camera default requests eight Small jobs, about 0.0267 credits for two minutes of processing plus startup and shutdown. Check [rates and limits](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/pricing-and-limits). Use a private workspace key with permission to run previews. The first `--deploy` also needs project creation and model upload permissions. It installs the checksum-verified [RF-DETR Nano fine-tune](training/) once and keeps the model private. Conversion can take several minutes. Skip the export if your key is already set.

```bash
export ROBOFLOW_API_KEY="$(uv run --frozen python -c 'import getpass; print(getpass.getpass("Roboflow API key: "))')"
uv run --frozen warehouse --deploy
```

Subsequent runs can omit `--deploy`. To bring an existing two-class model, pass `--model-id WORKSPACE/MODEL` with class names `person` and `forklift`. These commands start new previews.

```bash
uv run --frozen warehouse --cameras F19 F35 --seconds 15
uv run --frozen warehouse --gpu small --sessions 4 --seconds 120 --no-viewer
```

The viewer smooths positions and holds a missing camera annotation for up to 160 ms or a world marker for up to 200 ms. These display estimates never enter the tracker or scores.

Rerun opens before the first workflow result. Wait for all workflows to warm up. Use the live timeline to follow tracks, or pause and scrub. Blue skeletons show people, amber points show trucks and mint arrows show heading. A dot indicates a confirmed identity without a fitted pose. With `--no-viewer`, the client streams to `run/live.rrd`. Reopen it with `uv run --frozen rerun run/live.rrd` without spending more credits. Each run replaces the previous outputs. Press Ctrl+C once for graceful shutdown.

### Fast three-camera live view

This is the camera selection and inference configuration used for the native Rerun shot. The video used a portrait viewer layout. The repository opens the interactive warehouse layout. Three jobs each receive one full circular view. These are recorded videos processed at playback speed.

```bash
uv run --frozen warehouse --cameras F19 F35 F15 --seconds 18 --start 12 --gpu small --detector rfdetr --poses forklifts
```

On the test Mac we matched 29.94 predictions per second per camera and updated global tracks 29.50 times per second. The exported six-second clip had 22.5 distinct map updates per second on average. The labels on people use global track IDs. This mode skips human skeleton fitting to keep up.

## Switch to CCTV or UniFi Protect

Use raw circular overhead fisheye feeds. Copy [site.example.json](src/labinputs/site.example.json) outside the repo and supply the actual resolution, intrinsics, distortion, camera centers and either a floor homography or measured floor correspondences. [Camera setup](src/labinputs/) includes a local connection check. Put URLs in environment variables named in the file.

```bash
export WAREHOUSE_F00_URL="$(uv run --frozen python -c 'import getpass; print(getpass.getpass("Camera RTSP(S) URL: "))')"
uv run --frozen warehouse --site /path/to/site.json --seconds 120
```

This skips the Hugging Face downloads and Blender scene, shows a calibrated floor with your cameras, and writes under `run/site/`. The local relay opens the feeds over TCP and sends video to Roboflow. Camera URLs stay local. Use only authorized footage. The reader uses the latest decoded frame at each tick, so match your camera clocks and network delays. The example model was trained on simulated fisheyes. Pinhole cameras, panoramas and virtual PTZ crops need a different projection. Verify detection and calibration on your own footage.

## How many sessions?

For the complete array use **eight Small previews**. The best measured live IDF1 used two jobs per publisher as described below. For a lower-cost run use **four Small previews** with `--sessions 4`. In that mode each WHIP connection carries a synchronized 3×3 grid. The [workflow](src/streams.py) slices it into nine separate 448×448 fisheyes **before detection**, then maps the results back to the original camera pixels. Every grid contains all nine views at once. There is no round-robin frame selection. For subsets of fewer than 36 cameras the default is up to four jobs. With four or fewer cameras each gets its own 640×640 stream by default. Choose fewer jobs with `--sessions 1` through `--sessions 4`, up to nine cameras per job.

The workspace rejected a fifth outstanding temporary publisher grant. This limit applies to [temporary publishers](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source), not to all Roboflow camera deployments. These are bounded previews, up to 3,400 seconds for a custom site. Use persistent connectors for unattended operation.

At standard rates, four Small jobs cost 0.4 credits/hour together, about 0.0133 credits for two minutes plus startup and teardown. Medium costs twice as much and Large four times as much. The 30 FPS target is a cap. Use the measured counts for your machine and network.

### Five cameras per job

The full demo uses eight concurrent jobs on four publishers. Each publisher sends a 1920×768 frame with two rows. One job crops the top five views, the other crops the bottom four. Both slice their row into native circular views at 384×384 for RF-DETR. Each returns its own frame numbers and predictions, which the client converts to the original camera coordinates. The jobs share the source clock but can drop frames independently.

```bash
uv run --frozen warehouse --sessions 8 --gpu small --seconds 120
```

[Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) assigns each job one source and one GPU size. This layout groups views before publishing. It doesn't require a separate publisher per physical camera. It changes the detector input resolution, so the comparison with four jobs is not an isolated GPU benchmark. Eight Small jobs cost 0.8 credits/hour at standard rates. Eight Large jobs (`--gpu large`) cost 3.2 credits/hour. Our eight-Large test timed out after only three jobs returned results in the 135-second startup window. All jobs were cancelled. Allocation depends on service capacity.

### Cloud keypoints for people and forklifts

[Download both ONNX models](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-onnx.zip) · [PyTorch checkpoints](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-torch.zip) · [Run on one image](training/#two-stage-fisheye-keypoints) · [Live benchmark data](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/live-fisheye-pose.zip)

Use `--cloud-pose` with a hosted two-stage model accessible to your Roboflow workspace. The original hosted deployment is private. The public weights run locally using the example above. The Nano `--deploy` command only provisions the box model.

```bash
# Set POSE_MODEL_ID to your own two-stage model ID and export ROBOFLOW_API_KEY first.
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --gpu small --sessions 8 --seconds 120 --no-viewer
```

RF-DETR Small detects people and forklifts. RF-Pose Small predicts their joints in the same workflow. Each job receives four or five views. The client restores keypoints to native camera coordinates, projects the forklift floor anchor and person ankle midpoint to the floor, and applies Camera Lab tracking with local OSNet. This mode disables local contact and pose inference. The tracker still combines contact evidence with its height prior.

| Live Shift 03, eight Small jobs | Matched FPS per camera | Mean views per update | Updates/s | Median delay | People IDF1 / switches | Forklifts IDF1 / switches |
|---|---:|---:|---:|---:|---:|---:|
| Low delay, `--pose-window 0` | 2.95 | 4.7 | 8.10 | 493 ms | 17.63% / 60 | 46.23% / 5 |
| Buffered, `--pose-window 10` (cloud pose default) | 3.40 | 32.4 | 3.00 | 862 ms | 78.68% / 21 | 98.16% / 0 |

Both wall-clock runs covered the same 120 seconds of simulated footage on 36 cameras. Input video runs at 30 FPS. The buffered run matched 14,681 of 129,600 possible camera frames. Individual views ranged from 2.23 to 4.65 FPS. Each 384 px tile is resized for the detector. Drivers were especially hard to see. Only 682 of 4,320 driver observations matched in the buffered run. The main demo retains the faster Nano hybrid default.

The buffered mode takes the newest available observation per camera in each ten-frame interval, waiting up to 800 ms after the interval ends. Late results expire. The tracker never rewinds. Delay is measured from the newest contributing source frame. The two runs had different service speeds, so the comparison includes both synchronization and throughput changes. The [same scorer](src/labbenchmark/#score-an-existing-live-recording) evaluates the saved source-time tracks at 6 Hz. To reproduce scores, unzip the benchmark data and supply `--live sync8` or `--live small8` to that scorer.

### Measured live performance

Each row is a separate wall-clock run of the entire two-minute Shift 03 on an M4 Max. All 36 cameras returned detections or empty prediction lists with verified frame indices. The detector, fusion and Rerun run at different rates. The results below use the recorded feeds, the default six pose panes and the headless Rerun recorder.

| Configuration | Mean matched FPS per camera | Global updates/s | Rerun updates/s | Median delay to global update | People IDF1 / switches | Forklifts IDF1 / switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight Small, split hybrid, CPU contacts and Core ML OSNet | 21.05 | 3.24 | 1.72 | 660 ms | 85.70% / 50 | 91.50% / 0 |
| Four Small, split hybrid, CPU contacts and Core ML OSNet | 17.39 | 2.92 | 1.47 | 740 ms | 82.71% / 87 | 91.50% / 0 |
| Four Small, split hybrid, CPU | 13.86 | 2.03 | 1.26 | 929 ms | 78.14% / 57 | 87.00% / 0 |
| Four Medium, split hybrid, CPU | 10.94 | 1.84 | 1.31 | 906 ms | 64.44% / 97 | 82.70% / 1 |
| Four Small, split hybrid, Core ML for both local models | 17.30 | 2.41 | 1.77 | 474 ms | 51.37% / 107 | 42.81% / 6 |
| Four Small, RF-DETR Nano boxes alone, Core ML OSNet | 18.60 | 10.97 | 2.61 | 402 ms | 57.72% / 209 | 88.45% / 6 |

These runs fell short of sustained 30 FPS per camera. Network, host contention, missing camera groups and tracker cadence all affect these numbers. The fully accelerated run suffered long stalls in the second half. One Medium job matched only 5.62 FPS. In separate 20-second trials, Small, Medium and Large averaged 16.60, 20.91 and 21.41 matched FPS per camera respectively. Larger GPUs did little to improve local fusion. Check your own network before sizing a deployment.

The eight-job run also includes parallel camera JPEG encoding. Its results are available in [eight-small.zip](https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/eight-small.zip). The [live scoring guide](src/labbenchmark/#score-an-existing-live-recording) uses 6 Hz reference ticks and holds the last observation for up to half a second. Longer gaps count as misses. Download [live-benchmark.zip](https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/live-benchmark.zip) for the reported runs. Run `--live-backend cpu` to keep both local models on CPU, `auto` to accelerate OSNet on Apple Silicon, or `coreml` to try accelerating both. Unavailable providers fall back to CPU. The reference benchmark always uses CPU for local model execution.

A separate 12-second loopback test used two concurrent RTSP and RTSPS feeds carrying the same demo camera on two Small jobs. It reached 29.88 matched FPS per camera and 29.83 global updates/s. This verifies the transport on a local server. Physical UniFi hardware and independent camera clocks still need site validation.

## What runs where?

- The publisher puts a clock in the unused corner of each grid. A separate workflow step decodes it. A WebSocket per job returns predictions and their source index. The client matches the exact original images in a bounded buffer. It drops late results and skips frames under load to stay near live time. When a cloud group misses the fusion deadline in either hybrid mode, the client can still use a recent local contact within two frames. The log flags these cameras as `local_only`.
- The default `split_hybrid` uses local contact CNN measurements for people and combines cloud RF-DETR and local contacts for forklifts. The cloud model runs both classes. Use `--detector rfdetr` for cloud boxes alone or `--detector hybrid` to merge both classes. The [projection](src/labinputs/detector.py) undistorts individual points and applies the floor homography. For boxes it corrects the center using class height priors from Shift 02.
- The [causal tracker](src/labtrack/) fuses synchronized observations using geometry, motion and fine-tuned OSNet descriptors for people. It retains driver evidence. The client rotates OSNet work across up to four cameras per update, prioritizing up to four high-confidence people per view. Adjust `--reid-batch` and `--reid-per-view` to match local compute. Local pose fitting runs on displayed cameras independently of association. Use `--poses forklifts` or `--poses off` to save CPU and skip the RF-Pose backbone download.
- Inspect `live.jsonl` as results arrive. Each row includes the source frames used, elapsed wall time and current tracks. At shutdown `live-stats.json` reports per-session matched FPS and latency, camera counts, association rate and viewer refresh count. `tracks.json` and `tracking-rig.json` are the matching trajectory and calibration for scoring.

## Why the earlier scores differ

The [v2 tutorial](src/benchmark/) used a simple 3 Hz tracker, a smaller lens radius and a rule that removed people near forklifts. The scorer still counted drivers. Camera Lab used calibrated contacts, stationary-worker and driver evidence, and a retrospective pass that could join fragments using future frames. The online tracker uses only evidence available so far.

| Two-minute Shift 03 comparison | People IDF1 / switches | Forklift IDF1 / switches |
| --- | ---: | ---: |
| Previous tutorial, CNN at 3 Hz | 48.39% / 413 | 82.75% / 5 |
| Camera Lab offline, same 3 Hz CNN cadence | 93.03% / 5 | 98.63% / 0 |
| Camera Lab offline, CNN people and cloud trucks at 3 Hz | 93.20% / 5 | 100% / 0 |
| Causal replay, CNN people and hybrid trucks at 3 Hz | 88.83% / 24 | 92.36% / 0 |
| Camera Lab offline, original 30 Hz observations, 6 Hz scoring | 95.66% / 3 | 98.64% / 0 |

These are controlled replays. The full-rate reference uses the original contact detector and 6 Hz person association. It includes future information. The [benchmark guide](src/labbenchmark/) includes calibration and Re-ID ablations, reduced layouts and commands to score your actual live run.

```bash
mkdir -p run
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip
uv run --frozen python -m labbenchmark.score run/labbenchmark.zip
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method reference
# After a full, uninterrupted two-minute live demo
uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --live run
```

### Offline options

`--prepare-only` reconstructs the warehouse without inference. For comparison with the old tutorial, `--example` replays archived cloud predictions, `--local` runs Nano on CPU and `--detector cnn` runs the contact detector locally. These explicit v2 options use the old tracker and write `run/warehouse.rrd`. They need no API key. Use the benchmark commands above for the Camera Lab tracker.

### Troubleshooting

- For a 401 or 403 check key permissions. For a 409 check active temporary publishers. Allow outbound WHIP and WebSockets. Check the Cloud Streaming dashboard after a forced shutdown.
- The live client waits for all requested jobs. If capacity is unavailable or the local machine falls behind, try two feeds first. Use `--no-viewer` on headless machines.
- Run `uv run --frozen python -m unittest discover -s src -v` for local checks. [Model hashes and licenses](assets/README.md) are included.

## License

The [MIT License](LICENSE) covers the original source code and documentation in this repository. Keep the copyright and permission notices when you redistribute them.

Model weights, datasets, videos, meshes and other assets are outside this grant. See the [model notes](assets/README.md), [RF-Pose and DINOv3 terms](src/pose/README.md#attribution) and [dataset card](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360). Third-party components retain their own licenses.

## Credits

[RF-DETR](https://github.com/roboflow/rf-detr), [RF-Pose and DINOv3](src/pose/README.md#attribution), Roboflow’s reid library, [OSNet](https://huggingface.co/kaiyangzhou/osnet) ([MIT notice](assets/OSNet-MIT.md)), OpenCV, SciPy, Blender, ONNX Runtime and Rerun. The [dataset card](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) describes the changes to NVIDIA PhysicalAI SmartSpaces, CC BY 4.0 attribution, Poly Haven textures and the [Microsoft Rocketbox notice](assets/Rocketbox-MIT.md).
