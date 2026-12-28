# Warehouse digital twin

![Warehouse digital twin flanked by six synchronized fisheye views with worker and forklift keypoints](assets/warehouse.gif)

Track people and forklifts across 36 overhead fisheye cameras. [Roboflow Cloud Streaming](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming) runs RF-DETR Keypoint on the camera views. The local CPU maps detections onto the warehouse floor, matches people with [OSNet](assets/README.md) and tracks forklifts by position and motion.

The GIF shows the simulated warehouse in Camera Lab. The demo uses [Rerun](https://rerun.io/) to show the 3D floor and six annotated camera views side by side.

[Quickstart](#run-the-recorded-warehouse-live) · [Model weights](#cloud-keypoint-models) · [Use your own cameras](#switch-to-cctv-or-unifi-protect) · [Benchmark guide](src/labbenchmark/)

## Tracking benchmarks

<a id="live-results-on-36-cameras"></a>

### Live results

Our best 6 Hz tracking run used RF-DETR Keypoint 768 and eight Small cloud jobs on the [two-minute simulated shift](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360). We pre-encoded the 36 camera views into four grids and streamed them at playback speed. Detection, re-identification and tracking ran live.

| Object | IDF1 | ID switches |
| --- | ---: | ---: |
| People | **95.06%** | 7 |
| Forklifts | **98.74%** | 1 |

We tuned and scored the tracker on this shift, comparing identities at the source video timestamps. The quickstart builds the grids during playback. [Reproduce the published scores](src/labbenchmark/#reproduce-the-live-scores) or [score your own run](#score-your-run).

## Run the recorded warehouse live

Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Blender 5.1](https://www.blender.org/download/). Put Blender on `PATH` or set `BLENDER` to its executable.

```bash
git clone https://github.com/Erol444/warehouse-digital-twin.git
cd warehouse-digital-twin
uv python install 3.11
uv sync --frozen
uv run --frozen warehouse --prepare-only
```

Preparation downloads and verifies the videos from Hugging Face. The [reconstruction pipeline](src/solver/) takes one frame per camera, fits a shared fisheye lens, matches SIFT features, refines camera poses with bundle adjustment and builds the warehouse in Blender using a layout prior. The demo aligns the [fixed camera calibration](src/labinputs/) to that floor. Pass `--fresh-rig` to use the new estimates alone.

### Run with a hosted keypoint model

Run this local check first. It opens no cloud jobs.

```bash
uv run --frozen warehouse --publisher-check --cloud-pose
```

Use a Roboflow workspace with access to a compatible hosted keypoint model for people and forklifts. Set `POSE_MODEL_ID` to its project and version. The benchmark deployment is private. The [downloadable weights](#cloud-keypoint-models) support local testing.

**Cloud previews are metered**, including startup. The command below opens eight Small jobs for the full shift. See [pricing and limits](https://docs.roboflow.com/deployment/roboflow-cloud/cloud-streaming/pricing-and-limits).

```bash
export ROBOFLOW_API_KEY="$(uv run --frozen python -c 'import getpass; print(getpass.getpass("Roboflow API key: "))')"
export POSE_MODEL_ID="your-keypoint-project/1"
uv run --frozen warehouse
```

Rerun opens automatically. Blue skeletons show people, amber landmarks show forklifts and mint arrows show heading. Press Ctrl+C once to stop the jobs. For a headless run add `--no-viewer`. Open the recording later with `uv run --frozen rerun run/live.rrd`. Each new run replaces the previous output.

**Only have an API key?** After preparation, set `ROBOFLOW_API_KEY` and use `uv run --frozen warehouse --deploy`. This installs the [RF-DETR Nano box detector](training/#fine-tune-rf-detr-nano-on-raw-warehouse-fisheye-frames) and starts a metered preview with local contact and pose models. It requires project creation and model upload permissions.

### Asynchronous fusion at 6 Hz

Each publisher embeds a frame index in its grid. The cloud workflow splits the grid into camera views and returns predictions with that index. The CPU projects ankle midpoints and forklift anchors through the calibrated lens onto the floor. The [tracker](src/labtrack/) combines observations from overlapping views and uses OSNet when a person appears, returns or needs an identity check.

<a id="single-stage-cloud-keypoints"></a>
<a id="cloud-keypoints-for-people-and-forklifts"></a>

## Cloud keypoint models

**RF-DETR Small + RF-Pose Small** scored highest on full poses. The detector finds each person or forklift, then RF-Pose estimates landmarks on each crop. **RF-DETR Keypoint 768** detects objects and landmarks in one pass. It was fastest in this test and gave the most accurate floor contacts for tracking.

| Pipeline | Person pose F1 | Forklift pose F1 | Person contact F1 | Forklift contact F1 | Cloud workflow latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| RF-DETR Small + RF-Pose Small | **48.51%** | **69.92%** | 46.54% | 67.75% | 335 ms |
| RF-DETR Keypoint 576 | 26.73% | 27.93% | 51.61% | 62.34% | 241 ms |
| RF-DETR Keypoint 768 | 44.63% | 55.19% | **66.02%** | **72.64%** | **227 ms** |

We scored the same 228 labeled frames from 31 cameras for all three models. For latency, we took the median workflow time for each of eight Small jobs over the full 36-camera shift, then the median across jobs. This includes inference and other cloud steps. Local tracking is timed separately.

**Weights** · [Two-stage](training/#two-stage-fisheye-keypoints) · [576 ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-onnx.zip) · [576 PyTorch](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-576-torch.zip) · [768 ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-onnx.zip) · [768 PyTorch](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/warehouse-fisheye-keypoints-768-torch.zip)

[Try a model on CPU](training/) · [Model checksums](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/SHA256SUMS) · [Full-shift IDF1 and scoring details](src/labbenchmark/#keypoint-accuracy-on-shared-frames) · [Local pose models](src/pose/)

## Switch to CCTV or UniFi Protect

Use raw circular overhead fisheye streams. Copy [site.example.json](src/labinputs/site.example.json) outside the repo and follow [camera setup](src/labinputs/#bring-your-own-fisheyes) to enter intrinsics, camera positions and floor correspondences. Set the RTSP or RTSPS URLs in the environment variables named in your site file.

With `ROBOFLOW_API_KEY` and `POSE_MODEL_ID` set, start a metered preview on your cameras.

```bash
uv run --frozen warehouse --site /path/to/site.json --cloud-pose --live-backend cpu --seconds 120
```

This streams video to Roboflow while keeping camera URLs local. Rerun uses your calibrated floor and saves outputs under `run/site/`. Use only authorized feeds and verify calibration on your own footage.

## Score your run

For the full recorded shift starting at frame zero, compare `run/tracks.json` with the public reference labels. This step runs locally.

```bash
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/labbenchmark.zip -o run/labbenchmark.zip
uv run --frozen python -m labbenchmark.score run/labbenchmark.zip --live run
```

See the [benchmark guide](src/labbenchmark/) for scoring rules and archived runs. Use `uv run --frozen warehouse --help` for CLI options and `uv run --frozen python -m unittest discover -s src -v` for local tests.

## License

The [MIT License](LICENSE) covers the original source code and documentation in this repository. Keep the copyright and permission notices when you redistribute them.

Model weights, datasets, videos, meshes and other assets are outside this grant. See the [model notes](assets/README.md), [RF-Pose and DINOv3 terms](src/pose/README.md#attribution) and [dataset card](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360). Third-party components retain their own licenses.

## Credits

[RF-DETR](https://github.com/roboflow/rf-detr), [RF-Pose and DINOv3](src/pose/README.md#attribution), Roboflow’s reid library, [OSNet](https://huggingface.co/kaiyangzhou/osnet) ([MIT notice](assets/OSNet-MIT.md)), OpenCV, SciPy, Blender, ONNX Runtime and Rerun. The [dataset card](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) describes the changes to NVIDIA PhysicalAI SmartSpaces, CC BY 4.0 attribution, Poly Haven textures and the [Microsoft Rocketbox notice](assets/Rocketbox-MIT.md).
