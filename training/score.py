"""Choose a checkpoint from raw Shift 02 validation predictions."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from frames import annotations, CLASSES, NATIVE_SIZE, SIZE

CUTS = np.arange(0.05, 1, 0.1)


def costs(gt, predictions):
    # Ground truth uses COCO top-left xywh. Queries use center xywh.
    center = gt[:, :2] + gt[:, 2:4] / 2
    tolerance = np.maximum(8, np.linalg.norm(gt[:, 2:4], axis=1) / 2)
    distance = cdist(center, predictions[:, :2])
    yield distance, distance <= tolerance[:, None]
    lo = np.maximum(
        gt[:, None, :2], predictions[None, :, :2] - predictions[None, :, 2:4] / 2
    )
    hi = np.minimum(
        gt[:, None, :2] + gt[:, None, 2:4],
        predictions[None, :, :2] + predictions[None, :, 2:4] / 2,
    )
    inter = np.prod(np.maximum(hi - lo, 0), axis=2)
    area = gt[:, 2] * gt[:, 3]
    p_area = predictions[:, 2] * predictions[:, 3]
    iou = inter / np.maximum(1, area[:, None] + p_area[None, :] - inter)
    yield 1 - iou, iou >= 0.5


def score(truth, predictions, class_id):
    totals = np.zeros((2, len(CUTS), 3))
    for labels, queries in zip(truth, predictions, strict=True):
        boxes = labels[labels[:, 4] == class_id, :4] * (NATIVE_SIZE / SIZE)
        pred = queries[(queries[:, 5] == class_id) & (queries[:, 4] >= CUTS[0])]
        for m, (cost, valid) in enumerate(costs(boxes, pred)):
            for k, threshold in enumerate(CUTS):
                keep = pred[:, 4] >= threshold
                good = valid[:, keep]
                matches = linear_sum_assignment(np.where(good, cost[:, keep], 1e5))
                totals[m, k] += [good[matches].sum(), len(boxes), keep.sum()]
    result = {}
    for label, counts in zip(("center", "iou50"), totals):
        f1 = 2 * counts[:, 0] / np.maximum(1, counts[:, 1] + counts[:, 2])
        best = f1.argmax()
        result[label] = {
            "f1": float(f1[best]),
            "threshold": round(float(CUTS[best]), 2),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("shift02"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    truth = [a for _, a in annotations(args.data / "valid")]
    results = {}
    for path in sorted(args.out.glob("val[0-9]*.npz")):
        epoch = int(path.stem[3:])
        with np.load(path) as archive:
            queries = archive["pred"]
        values = {name: score(truth, queries, i) for i, name in enumerate(CLASSES)}
        values["macro_center_f1"] = sum(
            v["center"]["f1"] for v in values.values()
        ) / len(CLASSES)
        results[epoch] = values
        print(f"Epoch {epoch}", json.dumps(values))
    if not results:
        parser.error("No validation data. Run train.py first.")
    best = max(results, key=lambda e: results[e]["macro_center_f1"])
    copyfile(args.out / f"epoch{best}.pth", args.out / "best.pth")
    summary = {"best_epoch": best, "validation": results}
    (args.out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Best mean center F1 at epoch {best}. Saved {args.out / 'best.pth'}.")


if __name__ == "__main__":
    main()
