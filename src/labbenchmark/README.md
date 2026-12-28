# Camera Lab tracking benchmark

[Publisher settings, session layouts and troubleshooting](operations.md) · [Quickstart](../../README.md#run-the-recorded-warehouse-live)

## Live Cloud Streaming

### Early release

The [latest results](../../README.md#live-results) use a 6 Hz CPU tracker, stabilized people tracking, event-based OSNet, a 333 ms source-age limit and a 0.75 forklift anchor weight. All eight Small jobs processed 384 px tiles with RF-DETR Keypoint 768. Each received 30 FPS input in the pre-encoded runs, capped at 6 FPS for inference. Live CPU encoding and the `high` and `linked` pre-encoded runs used a 1.9 Mbps H.264 limit per publisher. Earlier tests used 850 kbps.

| Live run | People IDF1 / switches | Forklift IDF1 / switches | Updates / 720 | Matched FPS per camera | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live CPU encoding | 85.92% / 23 | 75.28% / 4 | 720 | 5.30 | 815 / 855 ms |
| Live CPU encoding, repeat | 92.02% / 13 | 87.94% / 4 | 719 | 5.33 | 836 / 908 ms |
| Live CPU encoding, competing workload | 82.20% / 69 | 84.76% / 11 | 612 | 5.13 | 759 / 1,235 ms |
| Pre-encoded grids, identity recovery | 95.06% / 7 | 98.74% / 1 | 720 | 5.79 | 825 / 870 ms |
| Pre-encoded grids, edge filter | 91.81% / 8 | 98.99% / 0 | 720 | 5.50 | 823 / 859 ms |
| Early release | 90.65% / 11 | 99.46% / 0 | 720 | 5.99 | 703 / 1,113 ms |
| Fixed 3 s wait | 75.00% / 31 | 96.57% / 0 | 661 | 5.47 | 3,066 / 3,144 ms |
| Early release, live encoding under CPU load | 67.53% / 41 | 72.00% / 3 | 528 | 3.76 | 2,935 / 3,823 ms |

We streamed the same two-minute Shift 03 at playback speed. The live CPU runs read 36 original MP4s, resized and tiled the frames, stamped their source index and encoded four H.264 streams during playback. The pre-encoded runs sent prepared grids. In both cases detection, Re-ID and tracking ran live. The last three rows show earlier 850 kbps tests with a 3 s wait limit.

IDF1 compares tracks with ground truth at video time. Latency measures time from the newest contributing source frame to tracker output. We tuned and evaluated on this simulated shift.

| Run | Maximum wait | Host CPU, mean | Grid frames sent / 14,400 | Views per window | Rerun updates | Median wait after last used reply |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| live | 750 ms | 54.3% | 14,378 | 27.29 | 717 | 132 ms |
| repeat | 750 ms | 76.3% | 13,752 | 27.25 | 710 | 105 ms |
| loaded | 750 ms | 81.0% | 9,414 | 24.91 | 495 | 131 ms |
| linked | 750 ms | 73.4% | 14,400 | 33.29 | 716 | 144 ms |
| high | 750 ms | 60.5% | 14,400 | 30.19 | 720 | 114 ms |
| early | 3 s | 71.0% | 14,400 | 35.15 | 712 | 173 ms |
| fixed | 3 s | 57.1% | 14,400 | 30.39 | 647 | 2,472 ms |
| stress | 3 s | 99.5% | 3,620 | 18.07 | 350 | 1,211 ms |

All 36 cameras contributed in every run. Rerun logging can skip a render while tracking continues. The `live`, `repeat` and `loaded` rows used the same settings as `linked`, with local CPU decoding, tiling and encoding during playback. The `loaded` run passed preflight before a competing workload started. The earlier `stress` test used a lower bitrate under CPU saturation.

| Live encoding | FPS per grid | Camera images skipped / 129,600 | Reply p95 | CPU tracker work p95 | Source to Rerun log p95 | People IDF1 at wall time | Forklift IDF1 at wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| live | 29.95 | 198 | 2,756 ms | 36 ms | 883 ms | 60.18% | 37.42% |
| repeat | 28.65 | 5,878 | 1,681 ms | 84 ms | 975 ms | 64.11% | 46.31% |
| loaded | 19.61 | 44,882 | 786 ms | 250 ms | 1,125 ms | 64.53% | 53.17% |

Skipped camera images count the frames lost before publication, weighted by the number of cameras in each grid. The scorer covers the entire shift, holding the latest track state for up to 0.5 seconds before counting a missing tick. Reply latency covers publication through return of a tagged prediction. The wall-clock comparison uses the latest available positions at each evaluation tick, with no forecasting. The Rerun timing ends at logging and excludes screen rendering.

On the `early` trace, checking the same replies against the fixed timer gave identical camera selections for all 720 updates. The other live runs received different replies.

The edge filter requires stronger person evidence far from the sensor axis, where a small keypoint error can move the floor contact substantially. The `linked` run also preserves a confirmed driver's association with a tracked forklift for up to 16 seconds, suppressing the unseen driver after 6 seconds. A returning pedestrian can reclaim a confirmed ID for up to 3 seconds if the observed contact agrees with the predicted motion. No future frames are used.

| Run | Early windows | Missed windows | Late views | Expired views | Fused FPS per camera | Observation age p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| live | 51 | 0 | 368 | 2,637 | 4.55 | 869 / 952 ms |
| repeat | 22 | 1 | 701 | 2,190 | 4.54 | 901 / 999 ms |
| loaded | 387 | 108 | 88 | 961 | 4.15 | 763 / 1,242 ms |
| linked | 295 | 0 | 143 | 494 | 5.55 | 865 / 966 ms |
| high | 81 | 0 | 509 | 1,467 | 5.03 | 889 / 960 ms |

Observation age includes every contributing camera frame. The headline update latency uses the newest one. Both end when the CPU tracker emits the update, before the viewer draws it. We tuned on this simulated shift, so the results measure this workload. An eight-Medium attempt at an 8 FPS inference cap timed out during warmup with six jobs ready. It produced no shift data.

#### Did identity recovery help?

We replayed each run's saved detections, source timestamps and cached appearance features through both versions of the tracker in order. The edge filter stayed on. These are controlled replays, separate from the live tests above.

| Detection inputs | People IDF1 / switches without recovery | With recovery |
| --- | ---: | ---: |
| `linked` | 95.05% / 7 | 95.06% / 7 |
| `high` | 91.81% / 8 | 94.63% / 3 |

The larger gain on `high` came from reconnecting people after coverage gaps. On `linked`, reply latency fell to 776 ms at p95 from 1,639 ms on `high`. Even the earlier tracker crossed 95% on those detections.

All 720 `linked` updates arrived within 960 ms of the newest contributing frame. Logging to Rerun took 909 ms end to end at p95, with a maximum of 1,037 ms. The viewer shows a delayed scene. If we instead compare the last emitted positions to where people and forklifts are **at that wall-clock instant**, IDF1 is 67.63% and 53.25%, respectively. We used no present-time forecast.

#### Reproduce the live scores

To re-score the [release benchmark](../../assets/shift03-release.zip) locally, use the same public labels as the fixed-wait comparison. Each folder includes the emitted tracks, timing summary, configuration, calibration centers and original score.

```bash
mkdir -p run
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip
unzip -oq assets/shift03-release.zip -d run/release-results
for profile in live repeat loaded high linked early fixed stress; do
  dir="run/release-results/$profile"
  uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --live "$dir"
done
```

### Fixed wait comparison

| Wait | People IDF1 / switches | Forklift IDF1 / switches | Updates / 720 | Matched FPS per camera | Views per window | Delay p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 s | 91.36% / 10 | 95.73% / 1 | 689 / 720 | 5.632 | 30.18 | 900 / 977 |
| 2 s | 89.61% / 10 | 91.40% / 1 | 720 / 720 | 5.683 | 32.46 | 2089 / 2146 |
| 3 s | 95.24% / 4 | 99.56% / 0 | 720 / 720 | 5.625 | 33.05 | 3078 / 3115 |
| 10 s | 89.97% / 13 | 99.17% / 0 | 720 / 720 | 5.653 | 32.54 | 10080 / 10118 |

Each row is a separate live run of the same two-minute Shift 03 at 30 FPS, with inference capped at 6 FPS per job. All cameras contributed. IDF1 compares tracks to the scene at the **video timestamp**. Delay measures the age of the newest observation when the client emitted the update. A buffered twin shows the past.

The 10 s run used a lower upload bitrate after [four interrupted attempts](#how-far-apart-do-results-arrive). In the three-second run, rescoring without short gap estimates gave 94.50% people IDF1.

**Does waiting longer help?** On the [same replies from the 10 s run](#same-replies-different-waits), a three-second deadline missed 21 updates. Five seconds restored every update. Ten seconds recovered more views and reduced ID switches, at the cost of a more delayed display. The separate live runs above include different delivery conditions.

Each fixed-wait run replayed the same 36 Shift 03 videos, starting at frame zero. Four pre-encoded H.264 publishers sent 384 px tiles. Eight Small jobs ran RF-DETR Keypoint 768. Only the source videos were encoded in advance. The CLI encodes during playback, so CPU usage and delivery can differ. All runs used identical camera calibration, a 6 Hz tracker, a 333 ms maximum observation age, event-based OSNet on CPU, worker stabilization and a forklift anchor weight of 0.75.

### Video time and wall time

The fixed-wait table scores each update at its source time. The first two score columns below compare the latest available output to the scene **at the time of display**. The evaluator samples at 6 Hz and uses a one-meter matching radius. It treats an output older than half a second since emission as missing. Wall time ends at 120 seconds. Source-time scoring includes the final drain. The separate forecast was off.

| Wait | People now / switches | Forklifts now / switches | People at video time, excluding gap estimates / switches | Expired views | Host CPU | Other traffic down / up (Mbps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 s | 54.29% / 38 | 41.99% / 1 | 90.36% / 10 | 1913 | 68.0% | 0.05 / 0.03 |
| 2 s | 44.14% / 48 | 22.29% / 1 | 89.28% / 10 | 824 | 58.4% | 0.15 / 0.28 |
| 3 s | 43.98% / 39 | 14.99% / 0 | 94.50% / 4 | 88 | 39.8% | 1.30 / 0.34 |
| 10 s | 33.05% / 37 | 1.56% / 0 | 88.78% / 13 | 22 | 48.8% | 0.09 / 0.54 |

The third score column excludes temporary estimates across short gaps. Expired views arrived outside the tracker's source-age allowance. Host CPU is the mean across the whole machine. Other traffic estimates exclude the benchmark process tree. All runs started after a quiet preflight check. Host load varied during playback.

### How far apart do results arrive?

The completed 10 s run had **1,742 source frames** with a reply from at least two jobs. For those frames, the first and last replies arrived within **2.12 s** of each other at p95. The largest observed gap was **10.85 s**. **37 gaps exceeded five seconds.**

No single source frame appeared in all eight jobs. At 6 Hz the tracker can group five consecutive source frames. All eight jobs contributed to 435 of 720 such windows. In those complete windows, the gap between the first reply and the last job's first reply was 1.35 s at p95 and 10.96 s at most.

The longest observed delay from a scheduled source frame to its reply was 11.83 s. That includes the publisher, network, processing and local receipt. The workflow itself reported a p95 of 0.48 s. That measures a different interval. Only received replies have measurable delays. Dropped frames and results arriving after shutdown are absent. These times describe the completed run.

**Five seconds is not a reliable upper bound.** Four attempts at the original bitrate stopped after all jobs fell more than ten seconds behind. The largest same-frame gaps were 11.17, 6.38, 7.16 and 34.01 seconds. In the fourth attempt, three jobs returned frame 2356 at 81.219, 102.910 and 115.230 seconds after the start. The archive includes their timing records under `interrupted-*/arrival-times.json`. The accuracy tables only include complete shifts.

The fourth attempt and the completed 10 s run used a lightweight timestamp marker during warmup and shutdown. For the completed run we also reduced the H.264 bitrate cap per publisher from 1.9 Mbps to 850 kbps, raised CRF from 21 to 28 and increased the keyframe interval from 120 to 300 frames. The inputs, tile resolution, frame rate and model stayed the same. Compression can affect detections, and delivery varied. Use the paired replay below to isolate the wait on the same cloud outputs.

### Same replies, different waits

We saved matched cloud replies and their arrival times. Replaying the original scheduling decisions reproduced all emitted track IDs, positions and scores. We then used fixed deadlines, allowing only replies received by each deadline. This removes local scheduling jitter, so a replay may differ from its live run at the same wait. Compare rows with the same **live wait** to isolate the effect of buffering. These are offline diagnostics. They cannot restore replies missing from the recording.

| Live wait | Replay wait | People IDF1 / switches | Forklift IDF1 / switches | Updates | Views per window | Expired views |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8 s | 0.8 s | 90.06% / 11 | 95.52% / 1 | 699 | 30.26 | 1923 |
| 0.8 s | 2 s | 93.66% / 7 | 91.13% / 2 | 718 | 32.66 | 351 |
| 0.8 s | 3 s | 93.66% / 7 | 91.13% / 2 | 718 | 33.08 | 64 |
| 2 s | 0.8 s | 83.91% / 19 | 75.44% / 3 | 719 | 30.08 | 2345 |
| 2 s | 2 s | 89.61% / 10 | 91.40% / 1 | 720 | 32.45 | 828 |
| 2 s | 3 s | 90.78% / 9 | 91.62% / 1 | 720 | 32.97 | 429 |
| 3 s | 0.8 s | 88.58% / 19 | 99.42% / 0 | 719 | 30.96 | 1393 |
| 3 s | 2 s | 92.64% / 7 | 99.56% / 0 | 720 | 32.81 | 240 |
| 3 s | 3 s | 95.24% / 4 | 99.56% / 0 | 720 | 33.05 | 88 |
| 10 s | 3 s | 65.61% / 37 | 69.68% / 4 | 699 | 30.77 | 1511 |
| 10 s | 5 s | 83.54% / 21 | 91.73% / 1 | 720 | 31.75 | 687 |
| 10 s | 10 s | 89.97% / 13 | 99.17% / 0 | 720 | 32.54 | 22 |

### Verify the buffer benchmark

The [archive](../../assets/shift03-buffers.zip) includes numeric tracks, camera centers, per-camera coverage, timing, frame indices, input hashes, scores and paired replay metrics. Each row of `arrival-times.json` contains the camera group, zero-based frame index, local receipt time in seconds since streaming began and workflow latency in milliseconds when available. The shorter runs logged matched replies only and retained four seconds of source frames. The 10 s trace logs readable tags before the client checks its frame cache. Use it to measure late arrivals.

From the repository root, re-score the saved live tracks locally with the public reference labels.

```bash
mkdir -p run
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip
unzip -oq assets/shift03-buffers.zip -d run/buffer-results
for ms in 800 2000 3000 10000; do
  dir="run/buffer-results/wait-$ms"
  uv run --frozen python -m labbenchmark.score run/labbenchmark.zip \
    --live "$dir" --json "$dir/rescored.json"
  diff "$dir/score.json" "$dir/rescored.json"
done
```

## Earlier 3 Hz and 6 Hz runs

| Fusion | People IDF1 / switches | Forklifts IDF1 / switches | Updates / scheduled | FPS per camera | Views per window | Delay p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| 3 Hz fixed | 85.33% / 47 | 90.78% / 7 | 342 / 360 | 5.33 | 29.3 | 894 / 975 ms |
| 6 Hz async | 93.17% / 9 | 96.39% / 1 | 720 / 720 | 5.88 | 34.2 | 872 / 901 ms |

[Per-camera delivery](live.csv) · [Earlier scoring inputs](../../assets/shift03-live.zip)

The earlier comparison used the continuous Shift 03 recording, the same calibration and four identical pre-encoded H.264 streams for both runs. Each stream carried two rows of 384 px camera tiles. One Small job processed each row of four or five cameras. Only the video was pre-encoded. The standard CLI encodes as it reads. Its publisher layout and local CPU demand can differ.

We started each run after a 25-second check for at least 70% idle CPU and low network activity. The 768 px model processed both classes in the cloud. The CPU client projected floor contacts, associated detections and ran warehouse OSNet x1.0 on selected person crops. The event policy allowed two views and two crops per view per update. Both runs used worker stabilization and a forklift floor anchor weight of 0.75. Rerun recorded the live output headlessly.

### What was available at the time?

The earlier 3 Hz and 6 Hz runs both used an 800 ms wait. This table compares the most recently **emitted** track state with the scene at that instant. A worker can move while a response travels back from the cloud. That movement counts against wall-clock accuracy even when the source-frame match was correct.

| Fusion | Wall-clock people IDF1 / switches | Wall-clock forklifts IDF1 / switches | Mean client CPU cores | OSNet embeddings |
|---|---:|---:|---:|---:|
| 3 Hz fixed | 49.02% / 51 | 35.42% / 5 | 0.42 | 1,082 |
| 6 Hz async | 58.40% / 34 | 46.24% / 1 | 0.58 | 1,727 |

Both scores sample the full shift at 6 Hz with a one-meter matching radius and a maximum hold of half a second. Source-time scoring includes the final response drain. The wall clock ends at 120 seconds. Both include inferred tracks and exclude the separate display forecast. Each configuration ran once on a single development shift.

### Display forecast

We also logged a separate [15 Hz forecast](../labtrack/forecast.py) as the videos played. It estimates velocity from recent observations and projects motion up to one second ahead. It never feeds positions back into tracking or Re-ID. We scored the most recent forecast available at each wall-clock tick, allowing at most 200 ms since emission. Forecasts can overshoot when someone turns or stops.

| Fusion | Forecast people IDF1 / switches | Forecast forklifts IDF1 / switches |
|---|---:|---:|
| 3 Hz fixed | 81.66% / 51 | 80.90% / 6 |
| 6 Hz async | 90.13% / 14 | 91.55% / 1 |

### Delivery gaps

The 3 Hz run had 18 empty windows, including a stretch of 14 near the end of the shift. The longest gap between consecutive outputs was 5.02 seconds. Host upload traffic spiked around the same time. The 6 Hz run had no empty windows. Neither client skipped windows to catch up. Average host CPU utilization during playback was 25.8% and 22.0%, respectively. The CPU figures in the table measure the client process alone.

### Verify the live results

[Per-camera counts and observation age](live.csv) cover all views. The [tracking archive](../../assets/shift03-live.zip) contains source-frame indices, emission times, predicted positions, IDs, inferred track flags, camera centers, input checksums and aggregate metrics. No private model ID or API key is required to score the saved outputs. From the repository root, use the Shift 03 reference labels from the public benchmark release.

```bash
mkdir -p run/live-results
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip
uv run --frozen python -m zipfile -e assets/shift03-live.zip run/live-results
for name in fixed3 async6; do
  uv run --frozen python -m labbenchmark.score run/labbenchmark.zip \
    --live "run/live-results/$name" --json "run/live-results/$name/rescored.json"
  diff "run/live-results/$name/score.json" "run/live-results/$name/rescored.json"
done
```

The scorer reports source-time results. For the wall clock, at each label timestamp take the last row with `wall_seconds` at or before that time. If no row was emitted in the preceding half second, use an empty prediction. Apply the same registration and matching rules. Apply a 200 ms cutoff for the separate `forecast.json` stream. Each folder includes all three sets of metrics in `metrics.json`.

## Saved observation replays

We replayed saved [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) observations from the same two-minute simulated shift across 36 fisheye cameras. **RF-DETR Keypoint 768** detects people and forklifts in one pass. The client uses [warehouse OSNet x1.0](../../assets/README.md) for people and position and motion for forklifts. Projection, Re-ID and tracking run on CPU.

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

The benchmark used four pre-encoded streams with 384 px camera tiles. The four-job run processed a whole two-row grid per job. The standard four-session CLI layout uses a different grid. The CLI encodes video as it runs.

### Local contact CNN

This separate CPU replay uses Camera Lab's [contact CNN](../../assets/README.md), its original calibration and the same 6 Hz OSNet features at both tracker rates. Only the rate of incoming contact observations changes.

| Tracker rate | People IDF1 / switches | Forklifts IDF1 / switches |
|---|---:|---:|
| 6 Hz | 91.19% / 19 | 96.69% / 0 |
| 30 Hz | 90.40% / 48 | 96.73% / 0 |

[Results (CSV)](shift03.csv) · [Scoring code](score.py) · [Score your own run](../../README.md#score-your-run)

Both tables report **source-time replay** on Shift 03. The scorer samples the latest available track state at 720 timestamps, holds it for at most half a second and matches within one meter. Ground truth enters only during scoring. These scores include inferred tracks and exclude wall-clock latency. They describe a single development shift in one warehouse. Fresh live runs can select different Re-ID crops and receive different camera results.

## Reproduce the v5 live comparison

Three complete runs used the same simulated Shift 03 videos. Each run streamed the videos in real time, fused observations as they arrived and saved the resulting tracks. The commands below only score those saved outputs. They need no GPU, API key or cloud credits.

From the repository root, after `uv sync --frozen`, run

```bash
mkdir -p run/v5
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/live-keypoints.zip -o run/v5/live-keypoints.zip
unzip -qo run/v5/live-keypoints.zip -d run/v5
for name in control8 single8 higher8; do
  uv run --frozen python -m labbenchmark.score run/v5/live-keypoints.zip \
    --live "run/v5/$name" --json "run/v5/$name/rescored.json"
done
uv run --frozen python -m labbenchmark.keypoints run/v5/live-keypoints.zip
```

`control8` is the two-stage Small detector and Small pose model. `single8` and `higher8` are the single-stage 576 and 768 models. Compare each `rescored.json` with its `score.json`. You can also use `--live run` on your own complete run of this shift. An interrupted recording is ineligible.

- **Identity** uses the full timeline, including periods with no cloud response. See [live scoring](#score-an-existing-live-recording) below. These are causal tracker outputs. Reference labels enter only during scoring.
- **Pose** uses the intersection of camera IDs and exact source frame numbers on the 6 Hz reference grid. Each comparison includes empty predictions on returned frames. It excludes frames that any compared run missed. The scorer matches instances one to one. A pose needs at least half its landmarks within 10% of the longer box side. The floor contact score independently matches the ankle midpoint or forklift floor anchor using the same tolerance. These are project-specific F1 scores.
- **Timing** in `results.csv` distinguishes sent FPS, matched FPS and global updates per second. Median delay uses the newest contributing source frame. CPU use covers the local client process during streaming, including encoding, tracking and recording. The viewer stayed closed.

The archive contains JSON tracks, camera calibration, per-camera counts, video hashes, CPU measurements, pose arrays and training histories. Its public model names replace workspace IDs. For the offline Camera Lab replay below use the separate v3 archive.

### Keypoint accuracy on shared frames

The [three-model comparison](../../README.md#cloud-keypoint-models) uses the 228 labeled camera frames from 31 cameras returned by all three pipelines. The two-stage model led on full poses. The 768 model located the ankle midpoint and forklift anchor more accurately. The two-stage detector trained for 19 epochs and its pose head for 30. The single-stage models trained for 18 epochs at 576 px and 40 at 768 px.

#### NVIDIA L4 inference

[Per-frame timings](l4.json) · [Benchmark script](../../training/measure.py)

We timed the released ONNX graphs on one NVIDIA L4 using ONNX Runtime GPU 1.23.2, CUDA 12.8 and FP32 with TF32 disabled. We decoded the original 1024 px frames and resized them to each detector's input resolution before timing. Each detector processed one camera image at a time. The two-stage detector used a 0.25 confidence threshold. RF-Pose processed 256 × 240 crops in batches of up to 16, averaging 13.7 crops per frame.

| Model or stage | Median per frame | p95 per frame |
| --- | ---: | ---: |
| RF-DETR Keypoint 576 | 38.4 ms | 39.8 ms |
| RF-DETR Keypoint 768 | 84.6 ms | 87.0 ms |
| RF-DETR Small | 72.7 ms | 73.8 ms |
| RF-Pose Small, all batches | 25.6 ms | 53.2 ms |
| RF-DETR Small + RF-Pose Small | 98.0 ms | 126.0 ms |

For each frame we added detector time and all pose calls before calculating percentiles. Median two-stage time rose from 85.3 ms for 1–4 crops to 119.3 ms for 17 or more. The single-stage models predict boxes and keypoints in one pass.

The timer wraps synchronized graph execution with device-bound inputs and outputs. It includes runtime dispatch, internal copies and any CPU operations within the graph. A separate profile of one frame showed CUDA execution for the detectors and some CPU operations in the pose head. We excluded decoding, normalization, crop preparation, external transfers, postprocessing, tracking and the network. The first 25 frames were warmups. Each new input shape also had three untimed calls. We rotated model order across frames.

To repeat the test, use a separate Python 3.12 environment on a CUDA host. Run these commands from the repository root. The script verifies the model archives and video checksums and downloads missing inputs. It uses no hosted inference API.

```bash
uv venv --python 3.12 run/l4-env
uv pip install --python run/l4-env/bin/python --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python run/l4-env/bin/python onnxruntime-gpu==1.23.2 numpy==2.2.6 scipy==1.15.3 opencv-python-headless==4.12.0.88 requests
run/l4-env/bin/python training/measure.py --device cuda --root run/l4 --output run/l4/timing.json
```

#### Full-shift tracking and workflow latency

These archived runs used 384 px camera tiles, eight Small jobs and a 3 Hz CPU tracker. Each produced 360 updates. The [current 6 Hz tracking benchmark](../../README.md#live-results) uses different tracking settings.

| Pipeline | People IDF1 / switches | Forklift IDF1 / switches | Matched FPS per camera | Cloud workflow | Source to tracker p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small + RF-Pose Small | 78.61% / 17 | **98.59% / 0** | 3.69 | 335 ms | 878 ms |
| RF-DETR Keypoint 576 | 90.01% / 15 | 91.48% / 2 | 6.29 | 241 ms | 884 ms |
| RF-DETR Keypoint 768 | **94.56% / 3** | 91.08% / 1 | 6.53 | 227 ms | 889 ms |

Cloud workflow time uses the service's `latencyMs` on matched replies. Each job reports its median as `cloud_ms`. We take the median across jobs, giving each job equal weight. This measures a workflow pass over multiple camera tiles. The archive has no separate timer for the GPU model call. Source-to-tracker latency includes the client's wait for camera results.

After extracting the archive above, reproduce the workflow column from the repository root.

```bash
uv run --frozen python - <<'PYTHON'
import json
from pathlib import Path
from statistics import median

for name in ("control8", "single8", "higher8"):
    stats = json.loads(Path("run/v5", name, "live-stats.json").read_text())
    times = [job["cloud_ms"] for job in stats["streams"].values()]
    print(name, round(median(times)), "ms")
PYTHON
```

#### Single-stage comparison

Comparing only the single-stage models expands the shared sample to 1,314 frames across all 36 cameras. Compare F1 scores within the same sample. Both input size and training duration changed.

| RF-DETR Keypoint | Person pose | Person contact | Forklift pose | Forklift contact |
|---|---:|---:|---:|---:|
| 576 | 25.40% | 52.24% | 32.61% | 64.57% |
| 768 | 43.45% | 66.03% | 55.03% | 73.43% |

## Compare detectors at 3 Hz

Each method gets the same 12,960 images across 36 fisheyes, starting at frame 0 with a step of 10. All use the fixed site's Shift 02 video calibration aligned to the new reconstruction, the same on-disk float16 OSNet descriptors for each crop and the same tracker settings. `cnn` predicts centers and contact points. `rfdetr` uses local RF-DETR Nano boxes. `cloud_rf` replays Cloud Streaming boxes from the same fine-tune. Both RF branches estimate contacts from box centers. Hybrids keep local contact predictions, boost confidence on matches and add unmatched RF detections.

The two split methods keep the CNN's person detections unchanged. `split` takes forklift boxes from Cloud Streaming. `split_hybrid` merges the cloud and CNN forklift detections. The split by class gave the strongest offline and live results here. The choice was made after seeing this shift, so it needs testing on a fresh shift.

**Offline** can inspect the entire shift to join track fragments, smooth trajectories and bridge occlusions. **Live** replays the same observations in time order and makes decisions from evidence available at that timestamp. This measures identity accuracy under fixed cadence. It excludes network latency, stream drops and inference throughput.

| Detector | Offline people | Offline forklifts | Live people | Live forklifts |
| --- | ---: | ---: | ---: | ---: |
| `cnn` | 93.03% / 5 | 98.63% / 0 | 88.33% / 25 | 90.02% / 1 |
| `rfdetr` | 76.30% / 62 | 100.00% / 0 | 68.14% / 131 | 89.60% / 2 |
| `hybrid` | 81.78% / 36 | 91.45% / 0 | 75.88% / 71 | 91.95% / 0 |
| `cloud_rf` | 80.77% / 48 | 100.00% / 0 | 71.16% / 115 | 89.60% / 2 |
| `cloud_hybrid` | 80.37% / 31 | 98.70% / 0 | 76.09% / 61 | 92.36% / 0 |
| `split` | 93.20% / 5 | 100.00% / 0 | 87.94% / 26 | 89.60% / 2 |
| `split_hybrid` | 93.11% / 5 | 98.70% / 0 | 88.83% / 24 | 92.36% / 0 |

Each cell gives IDF1 / ID switches. All methods use the same [scorer](../benchmark/score.py) and the same reference actors. The frozen results include the original `v2-*` trajectories for comparison.

## Can we use fewer cameras?

We varied the cameras supplied to the live `split_hybrid` tracker. For each run, all views were calibrated first. A second experiment kept the local CNN on every camera and restricted which cameras contributed cloud predictions.

| Camera inputs | People | Forklifts |
| --- | ---: | ---: |
| All 36 local and cloud | 88.83% / 24 | 92.36% / 0 |
| 30 local and cloud | 88.11% / 20 | 92.36% / 0 |
| 28 local and cloud | 88.01% / 20 | 92.36% / 0 |
| 24 local and cloud | 83.29% / 27 | 82.38% / 2 |
| 36 local, 8 cloud | 88.83% / 24 | 93.32% / 0 |
| 36 local, 1 cloud | 88.77% / 24 | 93.17% / 0 |

These are exploratory layouts selected on this same shift. The single cloud view F25 happened to cover a difficult truck handoff. A different route could move that handoff to another camera. The archive's `manifest.json` lists the selected camera indices. This experiment replays saved detections. It does not measure Cloud Streaming capacity, billing or latency.

## What changed?

| Experiment | Detector Hz | Score Hz | People | Forklifts |
| --- | ---: | ---: | ---: | ---: |
| Early association with tuned contacts | 30 | 6 | 76.75% / 100 | 98.64% / 0 |
| Camera Lab without appearance | 30 | 6 | 94.76% / 5 | 98.64% / 0 |
| Camera Lab with previous OSNet | 30 | 6 | 95.66% / 3 | 98.64% / 0 |
| Camera Lab with fine-tuned OSNet | 30 | 6 | 95.66% / 3 | 98.64% / 0 |
| Same inputs with new calibration alone | 30 | 6 | 84.41% / 122 | 97.89% / 0 |
| Every fifth frame from the archive | 6 | 6 | 95.67% / 3 | 98.66% / 0 |
| Every tenth frame from the archive | 3 | 3 | 92.25% / 12 | 98.49% / 0 |
| Every tenth frame without appearance | 3 | 3 | 89.84% / 17 | 98.49% / 0 |
| Every tenth frame with new calibration alone | 3 | 3 | 84.91% / 82 | 97.76% / 0 |
| Earlier public tracker | 3 | 3 | 48.39% / 413 | 82.75% / 5 |
| Current offline CNN with new calibration alone | 3 | 3 | 87.14% / 46 | 98.03% / 0 |
| Current offline CNN without appearance | 3 | 3 | 89.53% / 14 | 98.63% / 0 |
| Current offline CNN | 3 | 3 | 93.03% / 5 | 98.63% / 0 |
| Current live CNN without appearance | 3 | 3 | 86.38% / 61 | 90.02% / 1 |
| Current live CNN | 3 | 3 | 88.33% / 25 | 90.02% / 1 |

The first nine experiments reuse Camera Lab observations. “New calibration alone” in this archived table refers to the original long-line fit. See the [updated calibration comparison](../solver/README.md#calibration-results) for the current preset. That original ablation uses the public demo’s independently fitted Shift 03 cameras without the earlier Shift 02 lens and mount estimates. The 3 Hz subset keeps the original motion estimates, which used a full-clip background. The freshly extracted 3 Hz runs above use an evolving background initialized from the first frame. This is why subsampling the archive and rebuilding inputs at 3 Hz can give different results. The ablations overlap, so their gains cannot be added.

The earlier tracker discarded person observations near detected forklifts, but the scorer still counted all six drivers. It matched just one of their 2,160 positions. Its 413 identity switches involved mobile workers (262) and stationary workers (151). The scores JSON includes these counts under `person.groups`. For diagnostics the scorer uses reference driver IDs 143–148. Other people count as stationary if their trajectory spans less than one meter.

The original detector and vehicle tracker process 30 frames per second. The revised person tracker and OSNet run at 6 Hz. Tracking groups projected contacts, admits workers who stay at one station and links fragments by position, velocity and appearance. Sustained evidence of a person moving with a truck allows inferred driver positions through occlusions of up to six seconds. Forklifts use geometry and motion. IDF1 includes inferred positions. Interpolated 30 fps playback adds no evaluation samples.

## Reproduce from the repository root

The commands below fetch public files and run locally without an API key. Run the first block before any other block.

```bash
mkdir -p run
release=https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0
curl -fL "$release/labbenchmark.zip" -o run/labbenchmark.zip
uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --json run/scores.json
```

**Replay the original offline tracker** with 30 Hz observations. This fetches the checksum-verified `camera-lab-30hz.zip` on first use. It contains image detections, motion scores, embeddings and estimated calibration. Tracking starts empty.

```bash
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method reference
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method reference --no-appearance
```

**Rerun both trackers at 3 Hz** from cached observations. Replace `all` with `cnn`, `rfdetr`, `hybrid`, `cloud_rf`, `cloud_hybrid`, `split` or `split_hybrid` for one configuration. Use `--tracker live` or `--tracker offline` for one tracker. Add `--no-appearance` to disable OSNet matching.

```bash
curl -fL "$release/camera-lab-3hz.zip" -o run/camera-lab-3hz.zip
unzip -q run/camera-lab-3hz.zip -d run/observations
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method all --reuse --cache run/observations --json run/retracked.json
```

**Replay the 28-camera layout or restrict cloud predictions to eight cameras.** These flags filter observations after detection.

```bash
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method split_hybrid --tracker live --reuse --cache run/observations --exclude 11 12 14 17 18 21 23 26
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method split_hybrid --tracker live --reuse --cache run/observations --cloud-only 1 2 4 16 25 27 28 31
```

**Fit 27 views into three nine-camera groups.** This additional layout keeps the six featured views. The replay reached 87.96% people IDF1 with 22 switches and 92.36% forklift IDF1 with zero switches. Replacing F35 with F08 gave 88.57% people IDF1 with 17 switches and unchanged forklift metrics. Both layouts were selected on this shift and can be recomputed from the 3 Hz observations.

```bash
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method split_hybrid --tracker live --reuse --cache run/observations --exclude 8 11 12 14 17 18 21 23 26
```

**Regenerate 3 Hz inputs** with the [demo prerequisites](../../README.md). This path decodes the public MP4s and runs the contact CNN and OSNet on CPU. It reads frozen local and cloud RF-DETR predictions from the benchmark bundle. It can take tens of minutes. Reuse the resulting `run/lab-3hz` cache with `--reuse`. Floating-point and codec differences can slightly change the tracks.

```bash
uv run --frozen python src/demo.py --prepare-only
uv run --frozen python -m labbenchmark.run run/labbenchmark.zip --method all --json run/regenerated.json
```

## Score an existing live recording

For a completed 120-second live Shift 03 run starting at zero, score the saved `tracks.json`, `tracking-rig.json` and `live-stats.json` locally. This command does not open another stream.

```bash
uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --live run --json run/live-scores.json
```

At each of 720 reference ticks, the scorer reads the most recent update whose source frame is at or before that tick. It holds the last state for at most 15 source frames (0.5 seconds). A new empty update clears all previous tracks. Ticks before the first update or after that hold expires count as missed detections. The JSON includes held and missing tick counts under `live.coverage`.

This measures accuracy on a 6 Hz source timeline, including gaps in received observations. Wall-clock display delay is reported separately by the capture process. The fixed-cadence 3 Hz comparison above scores detections only on those 3 Hz ticks.

## Scoring

The [scorer](score.py) converts estimated floor coordinates to meters using a fixed similarity from static camera mounts. The tracker sees only video-derived calibration and observations. The 6 Hz reference includes 48 people, including six drivers, and six forklifts, even through complete occlusion. The pallet jack is excluded. Ground truth and benchmark predictions are stored separately from tracker inputs.

- At each timestamp, a one-to-one assignment matches same-class tracks strictly within one meter. A switch is a change of matched ID for one actor, including reacquisition after a gap.
- For IDF1, count in-gate overlaps for every ground-truth and predicted ID pair, then choose one global assignment across the entire shift. Divide twice the assigned count by the total number of reference and predicted positions.
- To score a complete public demo output, run `uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --run run`. Short previews and missing or reordered timestamps are rejected.

Training, calibration and evaluation use different shifts at the same simulated warehouse. These scores describe that site's camera rig and activity. They do not establish accuracy at a new warehouse.
