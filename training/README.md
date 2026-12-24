# Single-stage warehouse keypoints

The [v5 release](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v5.0.0) includes RF-DETR Keypoint Preview at 576 and 768 px. Each model detects both people and forklifts and predicts landmarks in the same pass. The 576 run logged 18 epochs and the 768 run logged 40. Both used 3,600 simulated Shift 02 training frames. Shift 03 was reserved for evaluation. The [benchmark archive](https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/live-keypoints.zip) includes the training recipes and logged metrics in `single8/training.json` and `higher8/training.json`.

After [preparing the demo](../#run-the-recorded-warehouse-live), try an exported model on one image with the locked CPU environment. Set `size=576` to try the other model.

```bash
size=768
file="warehouse-fisheye-keypoints-${size}-onnx.zip"
mkdir -p "run/keypoints-$size"
curl -fL "https://github.com/Erol444/warehouse-digital-twin/releases/download/v5.0.0/$file" -o "run/$file"
unzip -qo "run/$file" -d "run/keypoints-$size"
uv run --frozen python "run/keypoints-$size/predict.py" run/images/F00.png > "run/predictions-$size.json"
```

Inputs are RGB, stretched to a square, normalized and batched one image at a time. Use `object_class_id` to read the class metadata. Forklifts have nine points including a floor anchor at index 0. People have 17 points with ankles at indices 15 and 16. The example returns raw scores and pixel coordinates. Cloud Streaming applies its own scoring and the tracker also filters the fisheye disk.

Both formats include class names, joint order, preprocessing, licenses and checksums. PyTorch checkpoints contain the model state under `model`. The public archives run independently of the private hosted deployments. See the [live instructions](../#single-stage-cloud-keypoints) for workspace requirements.

## Fine-tune RF-DETR Nano on raw warehouse fisheye frames

The [Shift 02 archive](https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/shift02.zip) contains lossless 384 × 384 PNGs and COCO boxes for people and forklifts. Each image includes the entire circular view. The public footage used for the tracking benchmark comes from a separate run, Shift 03.

| Split | Cameras | Images | Person boxes | Forklift boxes |
| --- | ---: | ---: | ---: | ---: |
| Training | 30 | 3,600 | 28,947 | 3,837 |
| Validation | 6 | 720 | 6,546 | 921 |

Validation cameras are F04, F08, F13, F17, F24 and F31. They see the same shift as training from different viewpoints, sometimes with overlapping fields of view. Use a separate shift to evaluate tracking.

## Run locally

From the repository root, create a separate environment for PyTorch. Allow room for the 900 MB archive, extracted data, dependencies and checkpoints. The scripts use CUDA when available, then Apple MPS, then CPU. The reference run used MPS, Python 3.11 and batches of 16. A first run downloads the pretrained Nano weights. No API key or cloud job is needed.

```bash
cd training
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
curl -fL -o shift02.zip https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/shift02.zip
echo "fcbdc1637c91e0a368a98d3922ea5bf1e891600442e37dd57fda9aaeb1c91b77  shift02.zip" | shasum -a 256 -c -
unzip -q shift02.zip
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -u train.py
python -u train.py --refine
python score.py
python thresholds.py outputs/val5.npz
```

For a quick check, run `python -u train.py --smoke` before training. This reads the images and runs one optimizer step without writing a checkpoint. For a new experiment, use a clean output directory and pass the same `--out` to each command.

The first phase starts with COCO person and truck classifier rows, updates the detection layers and keeps the DINOv2 encoder frozen for one epoch. The second phase reads `outputs/epoch1.pth`, resets AdamW, unfreezes the last six encoder blocks and trains for four more epochs. The training loop enables gradients in evaluation mode to use one query group and disable dropout. Flips, quarter turns, brightness and contrast vary across training batches. Results can vary with hardware and kernels.

## Read the results

`score.py` chooses the checkpoint with the highest mean validation center F1 across the two classes. It writes `outputs/best.pth` and `outputs/selection.json`. This score measures detections in single frames. Cross-camera tracking uses a separate evaluation and thresholds.

The released checkpoint came from [epoch 5](validation.json). These are frame-level validation results before the tracker's radial cutoff and suppression.

| Class | Center F1 | IoU ≥ 0.5 F1 |
| --- | ---: | ---: |
| Person | 65.32% | 57.83% |
| Forklift | 78.48% | 76.76% |

The evaluator keeps the higher foreground score per query, sweeps thresholds from 0.05 to 0.95 in steps of 0.10 per class, and uses one-to-one matching within each frame. It accepts center distances up to half the labeled box diagonal with an eight-pixel minimum at the original 1024 × 1024 resolution. It also reports F1 at IoU ≥ 0.5. `outputs/valN.npz` stores predictions under `pred` in filename order. Columns are center x, center y, width, height, confidence and model class index.

If your best epoch differs, pass the matching validation file to [thresholds.py](thresholds.py). This second sweep applies the tracker's radial gate and per-class suppression before selecting its multi-view and single-view confidence cutoffs. See [benchmark methodology](../src/benchmark/) for the association and scoring rules.

Load the selected object detector locally using the same environment.

```python
from pathlib import Path
from rfdetr import RFDETRNano

model = RFDETRNano(num_classes=2, pretrain_weights=str(Path("outputs/best.pth").resolve()))
frame = sorted(Path("shift02/valid").glob("*.png"))[0]
detections = model.predict(str(frame), threshold=0.25)
for cls, score, box in zip(detections.class_id, detections.confidence, detections.xyxy):
    if cls in (0, 1):
        print(("person", "forklift")[cls], round(float(score), 3), box.tolist())
```

To load the published checkpoint directly, download [warehouse-rfdetr-nano.zip](https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/warehouse-rfdetr-nano.zip), verify the [archive SHA-256](../src/deploy.py) and extract it. Pass the absolute path to `weights.pt` instead of `outputs/best.pth` in the snippet above. The bundle includes `class_names.txt` with the same class order. Only load trusted PyTorch checkpoints.

The detector outputs object boxes. The [pose models](../src/pose/) estimate keypoints separately.

## Data recipe

1. For camera number `i`, take frames `30 * t + 5 * (i % 6)` for each second `t` from 0 to 119 of the simulated 30 fps Shift 02 recordings.
2. Downsample each 1024 × 1024 frame with FFmpeg area scaling. Preserve the black corners and fisheye distortion.
3. Read the visible instance bounds for the same time from the simulation pass. Keep people, including visible drivers, with at least 64 visible source pixels. Keep forklifts with at least 220. Retain empty frames.
4. Scale the source bounds by 384/1024 and store COCO top-left x, top-left y, width and height in the split's `_annotations.coco.json`. The archive uses category IDs 1 and 2, mapped to model indices 0 and 1 in person, forklift order. The additional logit in the checkpoint is unused.

## Export or run offline

`python export_onnx.py` exports `outputs/fisheye-rfdetr.onnx`. The script checks the graph and compares all queries scoring at least 0.10 in either runtime on one frame from each validation camera. It checks the labels, box coordinates and confidence against the original PyTorch model. To use the prebuilt model, download [fisheye-rfdetr.onnx](https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/fisheye-rfdetr.onnx) and place it in `outputs/`.

Check the [release](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v2.0.0) copy with `shasum -a 256 outputs/fisheye-rfdetr.onnx`. The published graph has SHA-256 `34b3f37da6d8c546238b7ae4086ba2daf991e5780a1c0f0c960a27722e19d7aa`. An export from your own training run will have a different checksum.

Use `python export_onnx.py --dynamic-batch --output outputs/nano-batched.onnx` to accept a batch of independent frames shaped `[N, 384, 384, 3]`. This also checks the batched outputs against single-image PyTorch predictions. The resulting file is for local ONNX Runtime inference. This option leaves the hosted workflow unchanged.

The default ONNX graph accepts one RGB image as `rgb`, a uint8 array of shape `[1, 384, 384, 3]`. It includes ImageNet normalization and query decoding. Its float32 output `detections` has shape `[1, 300, 6]`, with the same columns as the validation predictions. Apply a confidence cutoff before use.

```python
import cv2
import onnxruntime as ort
from pathlib import Path

session = ort.InferenceSession("outputs/fisheye-rfdetr.onnx", providers=["CPUExecutionProvider"])
frame = sorted(Path("shift02/valid").glob("*.png"))[0]
rgb = cv2.cvtColor(cv2.imread(str(frame)), cv2.COLOR_BGR2RGB)
rows = session.run(["detections"], {"rgb": rgb[None]})[0][0]
print(rows[rows[:, 4] >= 0.25])
```

After the main tutorial downloads the Shift 03 videos to `run/videos`, run the full two-minute detector benchmark from `training/`. These commands run locally and read all available `Fxx.mp4` streams. Use the `.pth` for GPU inference or pass `--model outputs/fisheye-rfdetr.onnx` for ONNX Runtime on CPU.

```bash
python -u predict.py --hz 1 --output outputs/local.json
python -u predict.py --hz 3 --output outputs/local3.json
```

Each JSON entry uses the camera and original frame number, such as `F00-0030`. The files retain queries scoring at least 0.10 before geometric filtering or tracking. The runner decodes full 1024 × 1024 frames and downsamples with OpenCV area interpolation.

## Data and attribution

The training images are reduced, lossless samples of a synthetic Shift 02, with visible object bounds exported from the renderer. The warehouse reworks the NVIDIA PhysicalAI SmartSpaces layout, lighting, materials, camera positions, actors and activities. See the [dataset card and CC BY 4.0 attribution](https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360) and [Rocketbox notice](../assets/Rocketbox-MIT.md). The evaluation shift is separate. [RF-DETR Nano](https://github.com/roboflow/rf-detr) uses the Apache 2.0 license. See the [license text](../assets/pose/Apache-2.0.txt).

## Managed training comparison

The Nano reference used about 14 minutes 39 seconds across both training phases on the local M4 Max, including validation. The hosted experiment uses RF-DETR Large on native 1024×1024 Shift 02 JPEGs with the same box labels mapped back to source coordinates. It keeps the 3,600 training images and divides the held-out pool into 600 validation and 120 test images. Shift 03 remains separate for tracking evaluation.

For a new managed run, create a private object detection project. Import COCO images with the labels `person` and `forklift`, preserve the split and generate a dataset version. Export that version as COCO before requesting [managed training](https://docs.roboflow.com/reference/platform/rest-api/platform-api-openapi). The training request used the following body with the default public checkpoint.

```json
{"modelType": "rfdetr-large", "epochs": 50, "trainingCreditCap": 8}
```

A training cap requires a supported workspace plan. Upload, storage, version generation and streaming have separate charges. Check the completed epoch count before comparing runs. To test the trained model use `demo.py --model-id WORKSPACE/MODEL --detector rfdetr` from the project root. The default tracking combination uses the local CNN for people, so use the detector-only mode to isolate the effect of a new set of box weights.

## Two-stage fisheye keypoints

[ONNX](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-onnx.zip) · [PyTorch](https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-torch.zip) · [Cloud Streaming benchmark](../README.md#cloud-keypoints-for-people-and-forklifts)

After the normal preparation step, run from the repository root. This example runs locally on CPU.

```bash
curl -fL https://github.com/Erol444/warehouse-digital-twin/releases/download/v4.0.0/warehouse-fisheye-pose-onnx.zip -o run/pose-models.zip
echo '89d05c73c43a0bc536ebb3c4559113efe5eb98d8045a6f56bfed30c54786d605  run/pose-models.zip' | shasum -a 256 -c -
unzip -qo run/pose-models.zip -d run/two-stage
uv run --frozen python training/predict_pose.py run/two-stage run/images/F19.png > run/poses-F19.json
```

The output contains boxes, named joints and scores in the original 1024 × 1024 image. The sample implements the crop transform and per-class slot selection. Deployment-specific filtering and rounding can change the results. Use a separate two-stage deployment for live inference.

Training used 4,320 simulated frames from Shift 02, with 3,600 train, 600 validation and 120 test images. Roboflow recorded 19 epochs for RF-DETR Small and 30 for RF-Pose Small. The detector uses 1024 × 1024 RGB. The head takes 256 × 240 RGB crops and a scale input. Slots 0–8 describe a forklift, starting with its floor anchor. Slots 9–25 are the 17 human joints. See the included metadata for exact names. The ONNX archive SHA-256 is checked above. The PyTorch archive SHA-256 is `acb06c8bf6a6a662f06fef11ee4dd4ce43f3c3221149c7c626c001661cf88c89`.

The two-stage RF-Pose head uses Meta DINOv3 and is distributed under the [DINOv3 license](../assets/pose/DINOv3-LICENSE.md). Both archives include that license and the [Apache 2.0 text](../assets/pose/Apache-2.0.txt). The repository's MIT license covers original code and documentation.
