"""Run the two exported warehouse ONNX stages on one raw fisheye image."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort
from scipy.special import expit


def normalize(rgb):
    values = rgb.astype("f") / 255
    values -= np.array([0.485, 0.456, 0.406], "f")
    values /= np.array([0.229, 0.224, 0.225], "f")
    return values.transpose(2, 0, 1)


def crop(rgb, box):
    # Preserve aspect, add 25% context, and align both outer pixel centers.
    center = (box[:2] + box[2:]) / 2
    wh = box[2:] - box[:2]
    dims = np.array([240, 256], "f")
    window = dims * (wh / dims).max() * 1.25
    origin = center - window / 2
    matrix = np.column_stack([np.diag(window / (dims - 1)), origin])
    patch = cv.warpAffine(
        rgb, matrix, (240, 256), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    return normalize(patch), np.sqrt(wh.prod() / window.prod()), origin, window


def predict(root, rgb):
    if rgb.shape != (1024, 1024, 3):
        raise ValueError("Use a native 1024 x 1024 warehouse fisheye image")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4

    def load(stage):
        return ort.InferenceSession(
            str(root / stage / "weights.onnx"),
            options,
            providers=["CPUExecutionProvider"],
        )

    det = load("detector")
    head = load("keypointHead")
    config = json.loads((root / "keypointHead/inference_config.json").read_text())
    stages = {c["id"]: c for c in config["top_down"]["keypoint_classes"]}
    boxes, logits = det.run(["dets", "labels"], {"input": normalize(rgb)[None]})
    scores = expit(logits[0])
    crops = []
    for i, c in zip(*np.where(scores >= 0.25)):
        if c not in stages:
            continue
        cx, cy, w, h = boxes[0, i] * 1024
        box = (
            np.round([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            .clip(0, 1024)
            .astype("f")
        )
        if np.any(box[2:] <= box[:2]):
            continue
        crops.append((stages[c], scores[i, c], box, *crop(rgb, box)))
    output = []
    for start in range(0, len(crops), 16):
        batch = crops[start : start + 16]
        pixels = np.stack([p[3] for p in batch])
        scales = np.array([p[4] for p in batch], "f")
        joints, confidence, presence = head.run(
            ["keypoints", "scores", "presence"], {"pixels": pixels, "s_norm": scales}
        )
        for i, (cls, s, box, _, _, origin, window) in enumerate(batch):
            offset = cls["offset"]
            score = float(s * confidence[i, offset])
            if score < (0.35 if cls["name"] == "forklift" else 0.25):
                continue
            points = []
            for j, key in enumerate(cls["names"], start=offset):
                x, y = origin + joints[i, j] * window
                points.append(
                    dict(
                        name=key, x=float(x), y=float(y), presence=float(presence[i, j])
                    )
                )
            output.append(
                {
                    "class": cls["name"],
                    "confidence": score,
                    "xyxy": box.tolist(),
                    "keypoints": points,
                }
            )
    return sorted(output, key=lambda p: -p["confidence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    img = cv.imread(str(args.image))
    if img is None:
        parser.error("Cannot read image")
    print(
        json.dumps(predict(args.weights, cv.cvtColor(img, cv.COLOR_BGR2RGB)), indent=2)
    )
