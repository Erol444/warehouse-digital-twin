# Warehouse digital twin

![Warehouse digital twin flanked by six synchronized fisheye views with worker and forklift keypoints](assets/warehouse.gif)

Follow people and forklifts across overhead fisheyes as the video arrives. The demo streams the [two-minute warehouse shift](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) at playback speed or takes calibrated **RTSP / RTSPS** feeds. [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) runs RF-DETR. The local client fuses observations, matches identities with OSNet and updates [Rerun](https://rerun.io/) during inference.

The GIF shows the original Camera Lab visualization of the simulated warehouse. The live client uses Rerun. An operator can inspect the whole floor, six annotated camera panes and the same track ID in overlapping views.

[Tracking benchmarks](src/labbenchmark/) · [Camera setup](src/labinputs/) · [Single-stage keypoints](#single-stage-cloud-keypoints) · [Local pose models](src/pose/) · [Detector weights](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v2.0.0) · [Tracking data](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v3.0.0)

## Single-stage cloud keypoints

[**v5.0.0**](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v5.0.0) · [Benchmark data](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/live-keypoints.zip) · [Reproduce the scores](src/labbenchmark/#reproduce-the-v5-live-comparison) · [Try one frame on CPU](training/) · [SHA-256](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/SHA256SUMS)

A single RF-DETR Keypoint model detects people and forklifts and predicts their landmarks in Roboflow Cloud Streaming. Locally, the CPU projects ankle midpoints and forklift floor anchors onto the warehouse floor, fuses tracks and runs OSNet for people. Forklifts use position and motion. No local detector, contact CNN or pose model runs in this mode.

| Model input | Logged epochs | ONNX with Python example | PyTorch |
|---|---:|---|---|
| 576 × 576 | 18 | [Download ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-onnx.zip) | [Download checkpoint](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-torch.zip) |
| 768 × 768 | 40 | [Download ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-onnx.zip) | [Download checkpoint](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-torch.zip) |

### Live results on 36 cameras

Each run used the same 120 seconds of simulated Shift 03 at playback speed. Four publishers sent nine cameras each to eight Small jobs. Each job processed four or five views. The cameras were tiled at 384 px before the model resized each view. The 768 model therefore saw the same source detail as the 576 model.

| Cloud model | Sent FPS | Matched FPS | Delay | CPU cores | People IDF1 / switches | Forklifts IDF1 / switches |
|---|---:|---:|---:|---:|---:|---:|
| RF-DETR Small + RF-Pose Small | 29.93 | 3.69 | 878 ms | 4.94 | 78.61% / 17 | **98.59% / 0** |
| RF-DETR Keypoint 576 | 29.99 | 6.29 | 884 ms | 4.72 | 90.01% / 15 | 91.48% / 2 |
| RF-DETR Keypoint 768 | 29.99 | 6.53 | 889 ms | 5.04 | **94.56% / 3** | 91.08% / 1 |

**The 768 model kept worker IDs most consistently.** For forklift tracking, the two-stage model still led. The 768 run matched 28,194 camera frames across all 36 feeds, ranging from 4.52 to 9.07 FPS per camera. Its 360 tracker updates covered the full shift. Two of 720 scoring ticks had no state at startup.

FPS is the mean per camera. Matched FPS counts cloud responses tied to source frames, including empty results. The tracker used ten-frame windows with up to 800 ms of waiting, about three updates per second. Delay is the median time from the newest contributing frame to the tracker update. CPU use is the average number of logical cores on a 16-core M4 Max, including video publishing and Rerun recording with the viewer closed. Only scoring used ground truth after the shift. These are single runs with variable cloud throughput.

[Download the 768 run in Rerun](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-768-live.rrd) (491 MiB). After installing the dependencies below, open it with `uv run --frozen rerun /path/to/warehouse-768-live.rrd`. Playback and scoring need no API key.

### Run with a hosted keypoint model

Complete the [preparation steps](#run-the-recorded-warehouse-live) below. Stop before the Nano deployment command. The publisher check uses local recordings and opens no cloud jobs. It tests decoding, resizing, QR timestamps and H.264 encoding. It exits with an error if any publisher falls below 28.5 FPS.

```bash
uv run --frozen warehouse --publisher-check --cloud-pose --sessions 8 --seconds 10
```

Set `ROBOFLOW_API_KEY` and `POSE_MODEL_ID` for a compatible **hosted** keypoint model your workspace can access. The benchmark deployments are private. The downloadable files support local inference. The `--deploy` flag provisions Nano boxes only.

The following command starts eight **metered** previews. Remove `--no-viewer` to watch in Rerun.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --live-backend cpu --reid-policy events --gpu small --sessions 8 \
  --seconds 120 --pose-window 10 --pose-wait-ms 800 --no-viewer
```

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

**The default deployment uses RF-DETR Nano and local contact models.** For cloud keypoints and CPU-only local tracking, [use the hosted keypoint command](#run-with-a-hosted-keypoint-model) instead.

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

The full 36-camera demo defaults to **eight Small previews**. Each publisher combines same-time fisheye frames into a grid. A workflow splits the grid into individual images before detection and the client restores the predictions to native camera coordinates.

| Sessions | Publishers | Cameras per job | Tile size | Grid per publisher |
|---|---|---|---|---|
| 8 | 4 | 4 or 5 | 384 px | Two rows, one job per row |
| 4 | 4 | 9 | 448 px | 3 × 3 |
| 3 | 3 | 12 | 384 px | 4 × 3 |
| 2 | 2 | 18 | 320 px | 6 × 3 |

For example, `uv run --frozen warehouse --sessions 3 --gpu medium --no-viewer` starts a metered three-job preview. The same layouts work with `--cloud-pose` and a compatible model ID. Each source supports up to 18 cameras in single-job mode, with up to 36 cameras total. Subsets default to up to four jobs. A single camera per publisher uses 640 px. Incomplete grids use black padding.

[Roboflow's native multi-camera input](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/multi-camera-quickstart) collects frames from multiple sources in a workflow pass and bills each source separately. Here each job reads one composite stream. The detector receives image slices, but the service controls how many it executes in a single GPU pass. The client does not wait for future frames to build an image batch.

The workspace rejected a fifth outstanding temporary publisher grant. This limit applies to [temporary publishers](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/connect-a-source), not to all Roboflow camera deployments. These are bounded previews, up to 3,400 seconds for a custom site. Use persistent connectors for unattended operation.

At standard rates, four Small jobs cost 0.4 credits/hour together, about 0.0133 credits for two minutes plus startup and teardown. Medium costs twice as much and Large four times as much. The 30 FPS target is a cap. Use the measured counts for your machine and network.

### Five cameras per job

The full demo uses eight concurrent jobs on four publishers. Each publisher sends a 1920×768 frame with two rows. One job crops the top five views, the other crops the bottom four. Both slice their row into native circular views at 384×384 for RF-DETR. Each returns its own frame numbers and predictions, which the client converts to the original camera coordinates. The jobs share the source clock but can drop frames independently.

```bash
uv run --frozen warehouse --sessions 8 --gpu small --seconds 120
```

[Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) uses one source per job in this demo. This layout groups views before publishing. It doesn't require a separate publisher per physical camera. It changes the detector input resolution, so the comparison with four jobs is not an isolated GPU benchmark. Eight Small jobs cost 0.8 credits/hour at standard rates. Eight Large jobs (`--gpu large`) cost 3.2 credits/hour. Our eight-Large test timed out after only three jobs returned results in the 135-second startup window. All jobs were cancelled. Allocation depends on service capacity.

### Two-stage cloud keypoints for people and forklifts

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

### Two-stage CPU client experiments

This opt-in path runs RF-DETR Small and RF-Pose Small in Cloud Streaming. The client uses CPU ONNX Runtime for person Re-ID. It also handles video transport, projection, association and Rerun recording. It loads no local contact CNN or pose model. For this test the Rerun viewer stayed closed. Run the preparation steps first and use a workspace that can access the hosted two-stage model.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --live-backend cpu --reid-policy events --no-viewer --seconds 120 \
  --sessions 4 --gpu small --pose-diameter 341 --pose-window 10 --pose-wait-ms 800
```

This command starts metered previews. At standard rates the four Small jobs use 0.4 credits/hour. The 36 input videos are packed into four streams with nine circular views each. Each 1344 px composite goes through the fixed 1024 px detector as one image, so a camera occupies about 341 detector pixels. The pose head processes object crops. No tenant-controlled GPU tensor batch size is assumed. The 384 setting packs four or five cameras per detector image. The 512 setting packs up to four. The 640 setting pads individual views. Omit `--pose-diameter` to run each camera separately through the detector after slicing. None of these settings replaces the model or changes its 1024 px detector tensor size.

`--reid-policy events` schedules a representative crop for new, ambiguous or returning people, with a five-second refresh for established paths. The four-camera and four-crop limits still apply. The default `periodic` setting rotates cameras. Forklifts rely on position and motion. `--pose-window` sets the interval in source frames and `--pose-wait-ms` sets how long the client waits after it closes. Each additional camera group arriving too late is dropped from fusion.

Each row is a separate 120-second Shift 03 live run. FPS measures matched cloud responses per camera. Global Hz counts tracker updates. CPU counts average logical core equivalents for the whole client process on a 16-core M4 Max. Accuracy cells report IDF1 and ID switches. Input detail, service throughput and synchronization differ across runs.

| Small jobs | Effective diameter | Window / wait | FPS | Global Hz | Delay | CPU cores | People | Forklifts |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 8 | individual | 10 / 800 ms | 2.96 | 2.98 | 884 ms | 4.86 | 76.78% / 17 | 96.34% / 0 |
| 4 | 341 | 10 / 800 ms | 6.89 | 3.0 | 867 ms | 4.72 | 74.1% / 26 | 98.64% / 0 |
| 4 | 512 | 10 / 800 ms | 2.58 | 2.96 | 917 ms | 4.37 | 49.53% / 42 | 58.52% / 8 |
| 4 | 384 | 10 / 800 ms | 4.64 | 3.0 | 889 ms | 5.07 | 69.74% / 24 | 94.32% / 0 |
| 4 | 640 | 10 / 800 ms | 1.88 | 2.92 | 951 ms | 4.74 | 41.44% / 45 | 59.82% / 9 |
| 4 | 341 | 5 / 450 ms | 5.7 | 5.95 | 520 ms | 4.78 | 70.02% / 24 | 91.43% / 0 |
| 8 | 384 | 5 / 500 ms | 8.33 | 6.0 | 555 ms | 4.71 | 73.45% / 18 | 93.79% / 1 |

The four-job 341 px run with the longer wait matched only 36 of 4,320 driver observations. Include seated drivers in your site tests before choosing a layout. None of these results demonstrates 15 FPS per camera with full cloud keypoints.

### Dense stream comparison

These additional full Shift 03 runs used one composite stream per job on the same Mac. FPS counts tagged results matched to source frames. Tracking updates run at a different rate. Each accuracy cell gives IDF1 / ID switches. Credits assume 240 hours, excluding warm-up.

| Mode | Jobs | Credits | FPS per camera | Global Hz | Median delay | People | Forklifts |
|---|---|---:|---:|---:|---:|---:|---:|
| Split hybrid | 2 Small | 48 | 20.60 | 4.72 | 523 ms | 83.94% / 153 | 93.21% / 0 |
| Split hybrid | 3 Small | 72 | 20.31 | 4.20 | 595 ms | 83.12% / 161 | 90.56% / 0 |
| Split hybrid | 4 Small, repeat | 96 | 21.53 | 4.28 | 543 ms | 84.52% / 115 | 91.48% / 1 |
| Split hybrid | 2 Medium | 96 | 17.15 | 4.92 | 531 ms | 82.55% / 57 | 93.80% / 0 |
| Split hybrid | 3 Medium | 144 | 19.25 | 4.82 | 528 ms | 85.60% / 78 | 91.92% / 0 |
| Cloud pose | 3 Small | 72 | 1.46 | 1.88 | 1,017 ms | 48.70% / 78 | 59.55% / 12 |
| Cloud pose | 3 Medium | 144 | 1.11 | 0.91 | 1,113 ms | 8.72% / 107 | 17.12% / 33 |

Two Small is the least expensive option tested. Stationary workers accounted for 128 of its 153 person switches. Three Medium came closest to the original eight Small run on person IDF1. The repeated four Small result shows how service throughput and local load can vary. Tile size changes with session count.

Both cloud pose runs kept the ten-frame window. On three Medium jobs each update included only 12 cameras and 398 of 720 scoring ticks had no recent track update. All 36 cameras returned results, but only 24 contributed before the fusion deadline. The Small and Medium rankings come from individual runs. They do not establish a throughput advantage for a GPU size.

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
- The [causal tracker](src/labtrack/) fuses synchronized observations using geometry, motion and fine-tuned OSNet descriptors for people. It retains driver evidence. The client rotates OSNet work across up to four cameras per update, prioritizing up to four high-confidence people per view. Adjust `--reid-batch` and `--reid-per-view` to match local compute. In the default hybrid mode, local pose fitting runs on displayed cameras independently of association. Use `--poses forklifts` or `--poses off` to save CPU and skip the RF-Pose backbone download.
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
