"""Export a 384-pixel RGB object detector, and compare it to PyTorch."""

import argparse
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from rfdetr import RFDETRNano

from frames import SIZE, NATIVE_SIZE
from train import normalize


def postprocess(boxes, logits):
    confidence, category = logits[..., :2].sigmoid().max(-1, keepdim=True)
    return torch.cat([boxes * NATIVE_SIZE, confidence, category.float()], -1)


class Detector(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.model.export()

    def forward(self, rgb):
        boxes, logits = self.model(normalize(rgb))
        return postprocess(boxes, logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/best.pth"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/fisheye-rfdetr.onnx")
    )
    parser.add_argument("--data", type=Path, default=Path("shift02"))
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Allow multiple independent frames per forward pass. Validate against single-frame PyTorch predictions.",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = (
        RFDETRNano(
            num_classes=2,
            resolution=SIZE,
            device="cpu",
            pretrain_weights=str(args.checkpoint.resolve()),
        )
        .model.model.eval()
        .cpu()
    )
    images = sorted((args.data / "valid").glob("*.png"))[::120]
    if not images:
        parser.error(
            "Unpack shift02.zip or provide the validation folder under --data."
        )
    frames = []
    expected = []
    with torch.no_grad():
        for path in images:
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)[None]
            frames.append(rgb)
            pred = model(normalize(torch.from_numpy(rgb)))
            expected.append(
                postprocess(pred["pred_boxes"], pred["pred_logits"]).numpy()
            )
        net = Detector(model).eval()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            net,
            (torch.from_numpy(frames[0]),),
            str(args.output),
            dynamo=False,
            input_names=["rgb"],
            output_names=["detections"],
            dynamic_axes=(
                {"rgb": {0: "batch"}, "detections": {0: "batch"}}
                if args.dynamic_batch
                else None
            ),
            opset_version=17,
        )
    onnx.checker.check_model(str(args.output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    sess = ort.InferenceSession(
        str(args.output), options, providers=["CPUExecutionProvider"]
    )
    cases = [
        (path.name, image, ref)
        for path, image, ref in zip(images, frames, expected, strict=True)
    ]
    if args.dynamic_batch:
        if len(frames) < 2:
            parser.error(
                "At least two validation images are required to verify batching."
            )
        cases.append(("batch", np.concatenate(frames), np.concatenate(expected)))
    for name, frame, ref in cases:
        result = sess.run(None, {"rgb": frame})[0]
        if result.shape != ref.shape:
            raise ValueError(
                f"Unexpected output shape {result.shape}, expected {ref.shape}"
            )
        mask = (ref[..., 4] >= 0.10) | (result[..., 4] >= 0.10)
        a, b = ref[mask], result[mask]
        err = np.abs(a - b).max(axis=0, initial=0)
        print(name, len(a), "max box px, confidence and class errors", err)
        np.testing.assert_allclose(a[:, :4], b[:, :4], atol=0.25, rtol=0)
        np.testing.assert_allclose(a[:, 4], b[:, 4], atol=0.001, rtol=0)
        np.testing.assert_array_equal(a[:, 5], b[:, 5])


if __name__ == "__main__":
    main()
