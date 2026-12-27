# Warehouse digital twin

![Warehouse digital twin flanked by six synchronized fisheye views with worker and forklift keypoints](assets/warehouse.gif)

Follow people and forklifts across overhead fisheyes as the video arrives. The demo streams the [two-minute warehouse shift](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) at playback speed or takes calibrated **RTSP / RTSPS** feeds. [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) runs RF-DETR. The local client fuses observations, matches people with OSNet and updates [Rerun](https://rerun.io/) during inference.

The GIF shows the original Camera Lab visualization of the simulated warehouse. The live client uses Rerun. An operator can inspect the whole floor, six annotated camera panes and the same track ID in overlapping views.

[Tracking benchmarks](#tracking-benchmarks) · [Camera setup](src/labinputs/) · [Single-stage keypoints](#single-stage-cloud-keypoints) · [Local pose models](src/pose/) · [Detector weights](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v2.0.0) · [Tracking data](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v3.0.0)

## Tracking benchmarks

We replayed saved [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) observations from the same two-minute simulated shift across 36 fisheye cameras. **RF-DETR Keypoint 768** detects people and forklifts in one pass. The client uses [warehouse OSNet x1.0](assets/README.md) for people and position and motion for forklifts. Projection, Re-ID and tracking run on CPU.

Each row uses a separate cloud recording. The tracker receives the detections and event-based OSNet embeddings available at each recorded update, in order. FPS measures matched cloud results per camera. The Views column shows how many cameras contributed per scheduled update on average. Repeated layouts show how delivery varies.

| Cloud jobs | Fusion target | FPS | Views | People IDF1 / switches | Forklifts IDF1 / switches |
|---|---|---:|---:|---:|---:|
| 8 Small | 3 Hz fixed | 5.98 | 35.7 | 95.40% / 4 | 99.25% / 0 |
| 8 Small | 6 Hz async | 5.93 | 34.4 | 95.14% / 5 | 99.46% / 0 |
| 8 Small | 6 Hz async | 5.16 | 27.4 | 87.98% / 29 | 87.89% / 6 |
| 8 Small | 6 Hz fixed | 5.09 | 28.7 | 94.65% / 3 | 97.69% / 0 |
| 8 Small | 6 Hz fixed | 4.02 | 20.6 | 80.25% / 22 | 89.22% / 1 |
| 4 Medium | 6 Hz async | 3.89 | 21.8 | 93.15% / 10 | 98.74% / 0 |
| 8 Medium | 6 Hz async | 5.84 | 32.2 | 89.20% / 18 | 99.17% / 0 |
| 8 Medium | 6 Hz async | 5.57 | 26.8 | 64.18% / 73 | 49.88% / 12 |

Start with [3 Hz fixed windows](#run-with-a-hosted-keypoint-model) for broad coverage or [6 Hz async fusion](#asynchronous-fusion-at-6-hz) for more frequent updates. Check the number of contributing views when choosing a rate. A fast tracker can still miss a worker if their cameras reply late.

The benchmark used four pre-encoded streams with 384 px camera tiles. The four-job run processed a whole two-row grid per job. The standard four-session CLI layout uses a different grid. The CLI encodes video as it runs.

### Local contact CNN

This separate CPU replay uses Camera Lab's [contact CNN](assets/README.md), its original calibration and the same 6 Hz OSNet features at both tracker rates. Only the rate of incoming contact observations changes.

| Tracker rate | People IDF1 / switches | Forklifts IDF1 / switches |
|---|---:|---:|
| 6 Hz | 91.19% / 19 | 96.69% / 0 |
| 30 Hz | 90.40% / 48 | 96.73% / 0 |

[Results (CSV)](src/labbenchmark/shift03.csv) · [Scoring code](src/labbenchmark/score.py) · [Score your own run](#score-your-run)

Both tables report **source-time replay** on Shift 03. The scorer samples the latest available track state at 720 timestamps, holds it for at most half a second and matches within one meter. Ground truth enters only during scoring. These scores include inferred tracks and exclude wall-clock latency. They describe a single development shift in one warehouse. Fresh live runs can select different Re-ID crops and receive different camera results.

## Single-stage cloud keypoints

[**v5.0.0**](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v5.0.0) · [Try one frame on CPU](training/) · [SHA-256](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/SHA256SUMS)

A single RF-DETR Keypoint model detects people and forklifts and predicts their landmarks in Roboflow Cloud Streaming. Locally, the CPU projects ankle midpoints and forklift floor anchors onto the warehouse floor, fuses tracks and runs OSNet for people. Forklifts use position and motion. No local detector, contact CNN or pose model runs in this mode.

| Model input | Logged epochs | ONNX with Python example | PyTorch |
|---|---:|---|---|
| 576 × 576 | 18 | [Download ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-onnx.zip) | [Download checkpoint](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-torch.zip) |
| 768 × 768 | 40 | [Download ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-onnx.zip) | [Download checkpoint](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-torch.zip) |

### Run with a hosted keypoint model

Complete the [preparation steps](#run-the-recorded-warehouse-live) below. Stop before the Nano deployment command. The publisher check uses local recordings and opens no cloud jobs. It tests decoding, resizing, QR timestamps and H.264 encoding. It exits with an error if any publisher falls below 28.5 FPS.

```bash
uv run --frozen warehouse --publisher-check --cloud-pose --sessions 8 --seconds 10
```

Set `ROBOFLOW_API_KEY` and `POSE_MODEL_ID` for a compatible **hosted** keypoint model your workspace can access. The benchmark deployments are private. The downloadable files support local inference. The `--deploy` flag provisions Nano boxes only.

The following command starts eight **metered** previews. Remove `--no-viewer` to watch in Rerun.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --compact-pose --sessions 8 --gpu small --inference-cap 6 \
  --live-backend cpu --reid-policy events --reid-batch 2 --reid-per-view 2 \
  --forklift-anchor-weight 0.75 --forecast-hz 15 \
  --seconds 120 --pose-window 10 --pose-wait-ms 800 --no-viewer
```

Each ten-frame window selects the latest available observation per camera. The tracker waits up to 800 ms for replies. The optional 15 Hz forecast is a separate display feed. The benchmark scores the tracker output.

### Worker tracking

[Worker stabilization](src/labtrack/) is on by default for live tracking. The tracker blends each floor contact with a short motion prediction. It accepts lower-confidence evidence when observations persist for at least 450 ms. Smoothing stops after a half-second gap and skips forklifts and linked drivers. Use `--no-stabilize-people` to disable it.

OSNet weights and the Re-ID policy are independent of this setting. With `--reid-policy events`, the client prioritizes ambiguous matches, new people, reacquisition and periodic refreshes. Track positions can affect which crops it selects.

### Asynchronous fusion at 6 Hz

When one camera replies late, the global tracker can use its newest unused observation on the next update. Enable this for the single-stage keypoint model with the following command. Set `POSE_MODEL_ID` to your hosted model ID and `ROBOFLOW_API_KEY` in the environment. This starts eight metered Small previews. For a local publisher check first, replace `--forecast-hz 15` with `--publisher-check` and use `--seconds 10`.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --compact-pose --sessions 8 --gpu small --inference-cap 6 --seconds 120 \
  --live-backend cpu --reid-policy events --reid-batch 2 --reid-per-view 2 \
  --forklift-anchor-weight 0.75 --pose-window 5 --pose-wait-ms 800 \
  --async-fusion --fusion-max-age-ms 333 --forecast-hz 15 --no-viewer
```

The client releases five-frame windows on a fixed timer. It needs at least one fresh camera to advance. The age limit applies to source timestamps relative to the last frame of the window, separately from the network wait. Each camera frame contributes at most once. For a late contact with a clear match, the tracker projects its position forward using the confirmed track’s velocity. To compare with fixed windows, omit both `--async-fusion` and `--fusion-max-age-ms`. Leave `--pose-grace-ms` unset in asynchronous mode.

`run/live.jsonl` lists late cameras, original frame numbers and `bridged_ids`. These last IDs are temporary estimates during short gaps. They are flagged as inferred, expire at the age limit and never feed back into association, Re-ID or the separate display forecast. Inspect `async_stats` in `run/live-stats.json` for accepted, late, superseded, expired and duplicate camera observations.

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

### Two-stage cloud keypoints for people and forklifts

[Download both ONNX models](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-onnx.zip) · [PyTorch checkpoints](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-torch.zip) · [Run on one image](training/#two-stage-fisheye-keypoints) · [Live benchmark data](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/live-fisheye-pose.zip)

Use `--cloud-pose` with a hosted two-stage model accessible to your Roboflow workspace. The original hosted deployment is private. The public weights run locally using the example above. The Nano `--deploy` command only provisions the box model.

```bash
# Set POSE_MODEL_ID to your own two-stage model ID and export ROBOFLOW_API_KEY first.
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --gpu small --sessions 8 --seconds 120 --no-viewer
```

RF-DETR Small detects people and forklifts. RF-Pose Small predicts their joints in the same workflow. Each job receives four or five views. The client restores keypoints to native camera coordinates, projects the forklift floor anchor and person ankle midpoint to the floor, and applies Camera Lab tracking with local OSNet. This mode disables local contact and pose inference. The tracker still combines contact evidence with its height prior.

### Use a separate forklift keypoint model

Set `POSE_MODEL_ID` to your hosted person model and `FORKLIFT_MODEL_ID` to a different hosted keypoint model. The following **metered** command runs both models on each individual tile in the same Cloud Streaming job. The client keeps people from the first model and forklifts from the second. Each pair shares one source timestamp. Both models still process the entire tile, so this costs additional inference time. Omit `--pose-diameter` in this mode.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --forklift-model-id "${FORKLIFT_MODEL_ID:?Set FORKLIFT_MODEL_ID}" \
  --live-backend cpu --reid-policy events --gpu small --sessions 8 \
  --seconds 120 --pose-window 10 --pose-wait-ms 800 --no-viewer
```

### Increase the tracker rate or allocate more jobs

- `--forklift-anchor-weight 0.75` gives the predicted floor landmark 75% weight and the height-corrected box center 25%. The CLI default is 0.27.
- `--pose-window 2` targets 15 updates per second on 30 FPS feeds. An empty interval gets no update. This does not speed up inference. Check the contributing views and delays before reducing the wait.
- Experimental layouts for 36 feeds use `--sessions 18` for two tiles per job or `--sessions 36` for one. Each requires `--cloud-pose`. Four publishers still send all cameras. These settings request many more paid jobs and require available capacity. Start with a free local check such as `uv run --frozen warehouse --publisher-check --cloud-pose --sessions 18 --seconds 10`.

### Compare 15 Hz layouts

The temporary WHIP endpoint returned HTTP 409 on the third job for a single source. For 18 and 36 jobs, the client instead publishes four local H.264 grids to a loopback-only RTSP server. The Roboflow connector forwards these grids, and each job selects one or two cameras. No router port forwarding is required.

Install [MediaMTX](https://mediamtx.org/docs/kickoff/install) and the [Roboflow connector](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/install-a-connector). Put both executables on PATH. Keep the connector’s bundled FFmpeg alongside it. The benchmark used MediaMTX 1.19.2 and rfv-connector 0.11.0 on macOS. The default eight-job run needs neither binary.

```bash
export PATH="$HOME/.rfv-connector:$PATH"
command -v mediamtx
command -v rfv-connector
```

The command starts its own connector with thumbnails, LAN discovery and the browser UI disabled. It saves its identity in `run/connector/`. Leave that directory in place between runs. After the previews stop, the registrations can remain offline. Remove the benchmark connector from Roboflow Streams when you no longer need it. By default these two layouts request previews with a 460-second warmup limit. An unwatched preview can expire after ten minutes including startup. Our 18-job preview reached 17 ready workers before expiry.

The command below opts into **metered deployments** with `--bounded-stream`. This uses the deployment API with recovery disabled and cancels each job on exit. It allows up to 1,350 seconds for startup and 120 seconds for the live test. Each failed subscription may be replaced up to four times before the clock starts. A separate process stops known jobs if the parent exits or stalls. If the machine loses connectivity or a job creation response is lost, check Roboflow Streams for remaining jobs. The time limit is enforced on the client. At standard rates either layout costs 3.6 credits/hour while all jobs run. Budget for startup, replacements and teardown in addition to the 0.12 credits for the measurement itself.

Use the same hosted 768 keypoint model for both runs. Run one configuration at a time and preserve the outputs before switching. Use `--sessions 36 --gpu small` for one feed per job or replace those flags with `--sessions 18 --gpu medium` for two.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --sessions 36 --gpu small --bounded-stream --seconds 120 --no-viewer --live-backend cpu \
  --forklift-anchor-weight 0.75 --reid-policy events --reid-batch 2 --reid-per-view 2 \
  --pose-window 2 --pose-wait-ms 500 --inference-cap 15
```

By default Roboflow chooses compute placement. If a location runs out of capacity, you can pass `--stream-cells "$CELL_A" "$CELL_A" "$CELL_B" "$CELL_B"` with two processing locations allowed for these sources. This assigns two of the four publishers to each location. The 36-job split is 20 + 16. The 18-job split is 10 + 8. Confirm capacity before drawing conclusions about throughput.

Use `--inference-cap 15` to limit cloud processing to at most 15 FPS per job. The default is 30. The source video still runs at 30 FPS. These settings give each pair of source frames 500 ms after its window closes to receive results. Re-ID uses at most two views and two people per view on each update. When CPU processing falls behind, the 15 Hz mode skips rendering first. If three or more additional windows are due, it drops stale windows and keeps the latest two due windows. A camera can still miss a deadline even when its average frame rate looks good.

Inspect `run/live-stats.json`. Each stream records matched results, response gaps and queue evictions. `fused_camera_fps` counts the observations used by the tracker per camera. `updates_per_second` measures the shared tracker rate. `skipped_windows` counts intervals dropped to catch up. The median and p95 update delays measure time from the newest contributing source frame through association. Rendering happens separately.

### Optional per-camera tracking and motion prediction

Use `--cloud-tracker` to run [ByteTrack](https://github.com/roboflow/inference/tree/main/workflows/roboflow_workflows/core_steps/trackers/bytetrack) in Cloud Streaming. Small previews use WHIP by default. For the RTSP pilot below, install the connector tools above. Start with two views on one Medium job. The following example starts a **metered preview**.

```bash
uv run --frozen warehouse --cloud-pose --model-id "${POSE_MODEL_ID:?Set POSE_MODEL_ID}" \
  --cameras F35 F19 --sessions 1 --gpu medium --start 50 --seconds 25 \
  --cloud-tracker --tracker-connector --live-backend cpu --reid-policy events --forklift-anchor-weight 0.75 \
  --pose-window 10 --pose-wait-ms 800 --forecast-hz 15 --no-viewer
```

Each camera gets a fixed crop, a keypoint model step and a separate tracker. The workflow returns raw poses and tracked poses. The client matches them by detection ID within one view and frame. This preserves unconfirmed detections at the cost of larger responses. Keep this experimental option off for packed fisheye inputs and dual models. Static branches can cost more than one batched model step.

Add `--compact-pose` to return box corners, scores, classes and joint coordinates once per detection. This works with or without `--cloud-tracker` on a single cloud keypoint model with separate tiles. The batched detector uses one set of output columns. With ByteTrack, each camera returns its own columns plus tracked rectangles and IDs. A unique rectangle match within one camera frame attaches a local ID. Duplicate rectangles keep their raw pose without an ID. The Workflow rounds corners to integers. Use the full response for subpixel boxes or exact detection-ID joins. Do not use the compact outputs if downstream code needs joint confidences.

In `run/live.jsonl`, `camera_tracks` links a camera-local ID to a confirmed global ID when available. Local matches can break ties for up to half a second. Geometry still gates every association. The CPU host projects contacts, merges overlapping observations and runs OSNet for people. Tracker IDs are only meaningful within their camera and tracker session.

Use `--forecast-hz 15` independently with the standard eight-job configuration to write `run/forecast.jsonl`. The display feed fits velocity to up to 650 ms of past floor positions, projects for up to one second and expires tracks at 1.5 seconds. Each position records its source frame, age, inferred status and prediction flag. A turn or stop during a gap can make a forecast wrong. These estimates never feed association, the original track log or the measured Rerun view. The output rate is independent of the observation rate. Late ticks are skipped.

## What runs where?

- The publisher puts a clock in the unused corner of each grid. A separate workflow step decodes it. A WebSocket per job returns predictions and their source index. The client matches the exact original images in a bounded buffer. It drops late results and skips frames under load to stay near live time. When a cloud group misses the fusion deadline in either hybrid mode, the client can still use a recent local contact within two frames. The log flags these cameras as `local_only`.
- The default `split_hybrid` uses local contact CNN measurements for people and combines cloud RF-DETR and local contacts for forklifts. The cloud model runs both classes. Use `--detector rfdetr` for cloud boxes alone or `--detector hybrid` to merge both classes. The [projection](src/labinputs/detector.py) undistorts individual points and applies the floor homography. For boxes it corrects the center using class height priors from Shift 02.
- The [causal tracker](src/labtrack/) fuses synchronized observations using geometry, motion and fine-tuned OSNet descriptors for people. It retains driver evidence. By default the client rotates OSNet work across up to four cameras per update, prioritizing up to four high-confidence people per view. Adjust `--reid-batch` and `--reid-per-view` to match local compute. In the default hybrid mode, local pose fitting runs on displayed cameras independently of association. Use `--poses forklifts` or `--poses off` to save CPU and skip the RF-Pose backbone download.
- Inspect `live.jsonl` as results arrive. Each row includes the source frames used, elapsed wall time and current tracks. At shutdown `live-stats.json` reports per-session matched FPS and latency, camera counts, association rate and viewer refresh count. `tracks.json` and `tracking-rig.json` are the matching trajectory and calibration for scoring.

## Score your run

After a complete two-minute Shift 03 run starting at frame zero, score the saved tracks locally. The [benchmark guide](src/labbenchmark/) covers the scoring rules and archived data. The archive provides reference labels and camera mounts.

```bash
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip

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
