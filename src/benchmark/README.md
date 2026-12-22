# Compare RF-DETR with the contact CNN

This page preserves the v2 sampled tutorial. See the [Camera Lab benchmark](../labbenchmark/) for the current pipeline, including the causal tracker and measured live runs.

Both detectors process the same two-minute shift from the [public fisheye videos](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360). The comparison uses all 36 cameras. At 3 Hz, each camera contributes frames 0, 10, 20, …, 3590. At 1 Hz, it contributes frames 0, 30, 60, …, 3570. Each run starts with an empty tracker and continues across the full 120 seconds.

## Results at 3 Hz

| Method | Class | Raw F1 | Kept F1 | Floor error | IDF1 | Switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cnn | person | 79.99% | 52.79% | 0.262 m | 48.39% | 413 |
| cnn | forklift | 77.71% | 53.30% | 0.259 m | 82.75% | 5 |
| rfdetr | person | 72.58% | 52.68% | 0.325 m | 43.69% | 513 |
| rfdetr | forklift | 66.93% | 54.96% | 0.304 m | 73.21% | 18 |
| hybrid | person | — | 53.14% | 0.267 m | 50.33% | 388 |
| hybrid | forklift | — | 53.12% | 0.262 m | 75.07% | 5 |
| cloud_rf | person | 72.39% | 52.60% | 0.327 m | 43.27% | 495 |
| cloud_rf | forklift | 67.16% | 55.22% | 0.304 m | 80.18% | 20 |
| cloud_hybrid | person | — | 53.18% | 0.266 m | 49.61% | 402 |
| cloud_hybrid | forklift | — | 53.21% | 0.262 m | 75.42% | 5 |

<details>
<summary>Results at 1 Hz</summary>

| Method | Class | Raw F1 | Kept F1 | Floor error | IDF1 | Switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cnn | person | 80.06% | 52.73% | 0.260 m | 48.81% | 227 |
| cnn | forklift | 77.59% | 53.21% | 0.258 m | 67.88% | 16 |
| rfdetr | person | 72.57% | 52.69% | 0.327 m | 45.62% | 314 |
| rfdetr | forklift | 66.89% | 54.90% | 0.304 m | 61.04% | 15 |
| hybrid | person | — | 53.13% | 0.264 m | 51.19% | 225 |
| hybrid | forklift | — | 53.00% | 0.265 m | 66.07% | 7 |
| cloud_rf | person | 72.40% | 52.62% | 0.329 m | 45.69% | 316 |
| cloud_rf | forklift | 67.02% | 55.11% | 0.300 m | 65.15% | 15 |
| cloud_hybrid | person | — | 53.20% | 0.264 m | 53.05% | 271 |
| cloud_hybrid | forklift | — | 53.05% | 0.265 m | 66.43% | 7 |
| cnn_center | person | — | 52.73% | 0.323 m | 36.93% | 380 |
| cnn_center | forklift | — | 53.21% | 0.320 m | 69.62% | 19 |

</details>

## Reproduce the scores

From the repository root, run the following commands. Scoring uses frozen detections and tracks, so it requires no API key, paid requests, videos or GPUs.

```bash
mkdir -p run
release=https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0
curl -fL "$release/benchmark.zip" -o run/benchmark.zip
uv run --frozen python src/benchmark/score.py run/benchmark.zip --json run/scores.json

# Repeat at one sample per second per camera
curl -fL "$release/benchmark-1hz.zip" -o run/benchmark-1hz.zip
uv run --frozen python src/benchmark/score.py run/benchmark-1hz.zip --json run/scores-1hz.json
```

The bundles contain the inputs to the scorer. They let you audit the accuracy calculations without rerunning inference. The [demo](../../README.md) runs detection and tracking.

## What changes

- **cnn** uses the custom network’s predicted center and floor contact.
- **rfdetr** uses the fine-tuned RF-DETR Nano boxes. [The projector](../rf.py) removes fisheye distortion at each box center and maps that ray to the floor. Since the center is above the ground, it scales the camera-to-point displacement by 0.88 for people and 0.84 for forklifts. These are median estimates from Shift 02. Different camera heights and object sizes can require different values.
- **hybrid** keeps the CNN contact when the two models agree, raises its confidence and admits additional RF-DETR detections.
- **cloud_rf** and **cloud_hybrid** use the same RF-DETR checkpoint via Roboflow Cloud Streaming in place of local RF-DETR inference. Both cloud runs pass through the same downstream code and confidence cutoffs as their local counterparts.
- **cnn_center** is a 1 Hz diagnostic. It preserves CNN detections, scores and embeddings, replacing only the contact estimates with the RF-DETR projection rule. This tests the value of learning contacts independently of detector quality.

Local RF-DETR predictions came from the PyTorch checkpoint on Apple Silicon. The public CPU export can differ slightly in floating-point outputs. The cloud stream also introduces a video encode/decode step. At matching timestamps, each method reuses its own detections from the 1 Hz run. OSNet embeddings were batched by camera.

All methods use the same camera calibration, floor coordinate system, person crop transform, OSNet weights, spatial fusion, motion model and assignment rules in [tracking.py](../tracking.py). Forklifts use motion and geometry. The tracker receives timestamps in seconds and retains unmatched identities for up to 2.1 seconds. Scoring uses only current observations. No identities, labels or reference positions are passed to the tracker.

The models learned from earlier synthetic warehouse activity. RF-DETR training used Shift 02 with six camera views reserved for validation. The threshold search used 720 validation frames with the projection-radius filter applied before cab suppression. For each class, maximize center F1 over cutoffs from 0.10 to 0.94 in steps of 0.02. For the single-camera gate, use the first higher cutoff at least 0.05 above that optimum with 90% precision and at least 20 true positives. The deployed cutoffs were 0.34 and 0.40 for people, 0.62 and 0.68 for forklifts. The CNN kept its existing threshold of 0.47 for both classes. Both image metrics use those frozen settings. Shift 03 is a new sequence at the same site. Camera mounts and workers recur, so this comparison measures transfer across shifts in one synthetic warehouse.

## How to read the metrics

- **Raw F1 and Kept F1** match detections by class and camera before fusion. The CNN predicts points, so each method submits one center per detection. A match must fall within half the visible box diagonal or eight pixels, whichever is larger. Hungarian assignment enforces one-to-one matches. A reference object needs at least 64 visible pixels for people or 220 for forklifts. Raw F1 uses the detector’s centers at the frozen class thresholds, after peak selection for the CNN or same-class IoU suppression above 0.5 for RF-DETR. Kept F1 uses the detections that reach the tracker. The denominator for both includes people inside forklift cabs and objects near the rim. Before tracking, the pipeline suppresses person centers within 45 pixels of a detected forklift and ignores centers beyond radius 419 on the 1024 × 1024 sensor. The CNN also requires its predicted contact to be within this radius. These filters reduce recall.
- **Floor error** is the median Euclidean distance between each matched detection’s projected contact and the reference floor position, before fusion. The JSON also reports the fraction of all reference objects correctly detected and placed within one meter. In-gate recall uses reference centers within radius 419. The outer-ring breakdown starts at a radius of 380 pixels.
- **IDF1** counts every worker and forklift at every sampled time. It uses one global, one-to-one assignment between reference and predicted identities, maximizing the number of observations within one meter. Unmatched predictions and missing observations count against the score.
- **Switches** use a separate one-to-one assignment at each timestamp with the same one-meter limit. A change of predicted ID since the last match counts as a switch, including after a gap. A low switch count can also reflect poor recall. Compare it alongside IDF1.

The scorer reads distances in meters. To align coordinate systems, one fixed similarity transform was fitted from well-supported camera mounts on Shift 02 and applied to all predicted positions after tracking. No test trajectories were used to estimate that transform.

## Archive format

Each ZIP contains a manifest with projection and threshold settings, a reference JSON file and a JSON file per method. The file `camera_counts.json` breaks down raw detections, retained detections and reference counts by class and camera. Each frame has a source frame number and separate `person` and `forklift` records.

| Field | Row format |
| --- | --- |
| `tracks` | identity, floor x, floor y |
| Reference `boxes` | camera index, identity, left, top, right, bottom |
| Raw `centers` for individual detectors | camera index, center u, center v |
| Predicted `hits` | camera index, center u, center v, projected floor x, projected floor y |

Camera coordinates are in raw fisheye pixels. Track IDs are local to each run.
