"""Read the lossless full-circle COCO training release in camera and frame order."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import cv2
import numpy as np

SIZE = 384
NATIVE_SIZE = 1024
CLASSES = ["person", "forklift"]


def annotations(folder: Path):
    coco = json.loads((folder / "_annotations.coco.json").read_text())
    by_image = defaultdict(list)
    cats = {c["id"]: CLASSES.index(c["name"]) for c in coco["categories"]}
    for a in coco["annotations"]:
        by_image[a["image_id"]].append([*a["bbox"], cats[a["category_id"]]])
    for frame in sorted(coco["images"], key=lambda f: f["file_name"]):
        boxes = np.array(by_image[frame["id"]], dtype=np.float32).reshape(-1, 5)
        yield folder / frame["file_name"], boxes


def read_image(pair):
    path, boxes = pair
    bgr = cv2.imread(str(path))
    if bgr is None or bgr.shape != (SIZE, SIZE, 3):
        raise ValueError(f"Expected a {SIZE}×{SIZE} RGB image at {path}")
    xywh = boxes[:, :4] / SIZE
    xywh[:, :2] += 0.5 * xywh[:, 2:]
    return bgr[..., ::-1], xywh, boxes[:, 4].astype(np.int64)


def data(folder):
    import torch

    cv2.setNumThreads(1)
    records = list(annotations(folder))
    imgs = np.empty((len(records), SIZE, SIZE, 3), np.uint8)
    targets = []
    with ThreadPoolExecutor(4) as pool:
        for i, (rgb, xywh, labels) in enumerate(pool.map(read_image, records)):
            imgs[i] = rgb
            targets.append(
                dict(boxes=torch.from_numpy(xywh), labels=torch.from_numpy(labels))
            )
    return torch.from_numpy(imgs), targets
