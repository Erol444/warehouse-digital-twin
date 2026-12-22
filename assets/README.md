# Fine-tuned models

The two models in the table and the [keypoint models](../src/pose/) live in Git. The larger [RF-DETR weights](https://github.com/Erol444/warehouse-digital-twin/releases/tag/v2.0.0) ship as release assets. The project trains on earlier synthetic warehouse activity and runs the tutorial on a separate shift at the same site. Workers and camera mounts recur across shifts.

| Model | Input | Output |
| --- | --- | --- |
| [contact.onnx](contact.onnx) | Full circular frame, BGR float32, 1 × 3 × 384 × 384. Normalize with (pixel − 120) / 62. | Person and forklift grids at strides 4 and 8. Each cell gives a logit, two center offsets and two floor-contact offsets. |
| [osnet.onnx](osnet.onnx) | Batch of RGB person crops, N × 3 × 96 × 64. Rotate each crop upright and normalize with ImageNet mean and standard deviation. | 512 appearance features per crop. Apply L2 normalization before comparing with cosine similarity. |

See [contact decoding](../src/labinputs/detector.py) and the [Camera Lab tracker](../src/labtrack/) for input normalization, radial cutoffs and matching. [crop.py](../src/crop.py) shows the person crop transform. The OSNet x1.0 backbone started from [MSMT17 combine-all](https://huggingface.co/kaiyangzhou/osnet) via Roboflow's reid library. We fine-tuned it for the warehouse and then for fisheye views. See the [OSNet license](OSNet-MIT.md).

[RF-DETR Nano](../training/) predicts person and forklift boxes. The default demo uses this model via Cloud Streaming. The same checkpoint is available as a [CPU ONNX export](https://github.com/Erol444/warehouse-digital-twin/releases/download/v2.0.0/fisheye-rfdetr.onnx). The live default combines it with the contact CNN. Use `--detector rfdetr` to disable the contact CNN. Geometry and motion associate forklifts. There is no separate forklift re-ID model in this demo.

[Person](pose/person.onnx) and [forklift](pose/forklift.onnx) pose estimation runs on the CPU. The person graph references external tensor data from a separately downloaded frozen RF-Pose backbone. See the [usage notes and licenses](../src/pose/README.md).

## Verify the files

Run from the repository root on macOS or Linux.

```bash
shasum -a 256 -c assets/models.sha256
shasum -a 256 -c assets/pose/SHA256SUMS
```

The two NPZ files contain the display meshes used for tracked people and forklifts in Rerun.
