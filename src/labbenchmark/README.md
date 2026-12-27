# Camera Lab tracking benchmark

See the [current tracker results](../../README.md#tracking-benchmarks) and [Shift 03 CSV](shift03.csv) for source-time replays on saved observations. IDF1 in the CSV is a fraction. Each row covers the entire shift. The cloud rows reuse the recorded detection and appearance inputs. The two local rows use the same OSNet features at 6 Hz. The release archives below contain separate recordings and frozen trajectories. Use the [live scorer](#score-an-existing-live-recording) to evaluate your own run.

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

The two single-stage runs returned predictions on 1,314 identical labeled camera frames across all 36 cameras. These frame-level F1 scores use the matching rule above. Identity scores in the [main table](../../#live-results-on-36-cameras) use the entire shift.

| RF-DETR Keypoint | Person pose | Person contact | Forklift pose | Forklift contact |
|---|---:|---:|---:|---:|
| 576 | 25.40% | 52.24% | 32.61% | 64.57% |
| 768 | 43.45% | 66.03% | 55.03% | 73.43% |

The three-way overlap drops to 228 frames from 31 cameras. The archive also reports the larger pairwise comparisons. Compare models within the same intersection. The 768 run changed training duration and model input size together, so this comparison cannot isolate the effect of resolution.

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
