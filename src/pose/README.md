# Keypoints on raw fisheye video

The detector supplies object centers. A separate CPU pass estimates poses for tracked people and forklifts. You can use either detector with these models. The tracker assigns IDs before pose inference, so changing the pose mode leaves association unchanged.

- [Forklift](../../assets/pose/forklift.onnx) takes a 112 × 112 RGB crop and 12 camera geometry features. The network predicts heading, fork height, nine image locations and eight visibility scores. A weighted fit to the [physical dimensions](geometry.py) refines the translation and heading. We trained this model on 39,865 simulated examples with varied truck angles, loads, backgrounds and detector crops from a previous shift.
- [Person](../../assets/pose/person.onnx) includes the tuned final transformer block and warehouse pose head. It predicts 17 COCO joints. The first run downloads the frozen layers from Roboflow's [RF-Pose ViT-S COCO v2 checkpoint](https://storage.googleapis.com/rfpose/rfpose-vits-coco-v2.ckpt) and verifies its [SHA-256](models.py). Allow 260 MB for the checkpoint in `run/pose`. ONNX Runtime reads the tensor ranges directly. For an offline machine, copy the exact checkpoint into that directory as `rfpose-vits-coco-v2.ckpt` before running.

## Try both models without a cloud job

Run the following from the repository root after [installing the prerequisites](../../README.md#run-the-recorded-warehouse-live). The example uses two fixed detection centers from the first frame of F35. For other frames, supply their detector hits.

```bash
uv run --frozen python src/demo.py --prepare-only
uv run --frozen python - <<'PY'
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pose import PoseEstimator

rig = json.loads(Path('run/estimates.json').read_text())
model = PoseEstimator(rig)
frame = cv2.imread('run/images/F35.png')
hits = [
    SimpleNamespace(vehicle=False, pixel=np.array([848.8, 334.2])),
    SimpleNamespace(vehicle=True, pixel=np.array([190.1, 322.6])),
]
for pose in model.predict(frame, rig[35], hits):
    print(pose.xy.shape, round(pose.score, 3))
PY
uv run --frozen python -m unittest -v pose.test_pose
shasum -a 256 -c assets/pose/SHA256SUMS
```

Expect `(17, 2)` and `(9, 2)`. For forklifts alone use `PoseEstimator(rig, people=False)` to skip the backbone download. Reuse the estimator across cameras.

## Interpret the output

The [estimator](./__init__.py) accepts 1024 × 1024 BGR uint8 frames and visible object centers in original image coordinates. It uses an equidistant lens and a local perspective crop aligned to each viewing ray. Camera heights are scaled to a median of 7.5 m for this downward-facing rig. It projects each prediction back through the lens to the original frame.

Each result contains its original `hit`, native pixel coordinates `xy`, an uncalibrated pose `score` and optional landmark `visibility`. The origin is the top-left image edge. The first pixel center is (0.5, 0.5). Use `PERSON_EDGES` and `FORKLIFT_EDGES` from this package to connect landmarks.

The [viewer](../viewer.py) saves an array in `run/keypoints.json`. Each entry contains the source `frame` index and a list of accepted `poses`, each with `camera`, track `id`, `kind`, `xy`, `score` and `visibility`. A forklift's points are ordered as follows.

| Index | Point |
| --- | --- |
| 0 | Floor anchor |
| 1, 2 | Rear left and right wheels |
| 3, 4 | Front right and left wheels |
| 5, 6 | Left and right mast lights |
| 7, 8 | Left and right fork tips |

Visibility corresponds to points 1 through 8. The rigid fit can estimate occluded landmarks. The mint arrow runs from the rear axle to the front axle, so it keeps pointing forward in reverse. The 3D view combines these directions across cameras after floor projection, weighted by pose score. With no pose it falls back to motion.

The estimator accepts forklift centers up to 485 px and person centers up to 415 px from the calibrated principal point in a 1024 × 1024 frame. It skips person centers within 60 px of a truck center and scores below 0.28 for people or 0.18 for forklifts. Skipped poses can still have a track and a fallback dot. The replay estimates each frame independently, without temporal smoothing of the joints. Tracking IDF1 does not measure keypoint accuracy.

## Attribution

The person model uses Roboflow RF-Pose ViT-S and Meta DINOv3. The RF-Pose source declares [Apache 2.0](../../assets/pose/Apache-2.0.txt). The DINOv3 derivative is distributed under the [DINOv3 license](../../assets/pose/DINOv3-LICENSE.md). Keep the license with distributions and acknowledge DINOv3 in research publications. See the [model checksums](../../assets/pose/SHA256SUMS).
