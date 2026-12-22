"""Select class cutoffs exclusively on the 720 held-out Shift02 camera frames."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from frames import CLASSES, NATIVE_SIZE, SIZE, annotations

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scipy.optimize import linear_sum_assignment as hungarian
from scipy.spatial.distance import cdist

from rf import candidates


def inputs(a):
    return [
        dict(
            x=float(x),
            y=float(y),
            width=float(w),
            height=float(h),
            confidence=float(p),
            **{"class": ("person", "forklift")[int(k)]},
        )
        for x, y, w, h, p, k in a
        if p >= 0.1
    ]


def tune(path, folder):
    boxes = [a for _, a in annotations(folder / "valid")]
    pred = np.load(path)["pred"]
    assert len(boxes) == len(pred) == 720
    packed = []
    for gt, arr in zip(boxes, pred):
        detections = list(candidates(inputs(arr), (0.10, 0.10)))
        packed.append((gt, detections))
    options = np.arange(10, 96, 2) / 100
    result = {}
    for f, label in enumerate(CLASSES):
        positive = np.zeros(len(options), int)
        found = np.zeros(len(options), int)
        truth = 0
        for gt, boxes in packed:
            valid = gt[gt[:, 4] == f, :4] * (NATIVE_SIZE / SIZE)
            center = valid[:, :2] + valid[:, 2:4] / 2
            allowed = np.maximum(8, np.linalg.norm(valid[:, 2:4], axis=1) * 0.5)
            truth += len(center)
            points = np.array([(*xy, s) for cl, xy, s in boxes if cl == f]).reshape(
                -1, 3
            )
            if len(points) == 0:
                continue
            d = cdist(center, points[:, :2])
            top = np.searchsorted(-points[:, 2], -options, side="right")
            positive += top
            for n in np.unique(top):
                if n == 0:
                    continue
                costs = np.where(d[:, :n] <= allowed[:, None], d[:, :n], 1e5)
                idx = hungarian(costs)
                found[top == n] += np.sum(costs[idx] < 1e5)
        f1 = 2 * found / (truth + positive)
        precision = found / np.maximum(positive, 1)
        k = int(f1.argmax())
        r = np.flatnonzero(
            (precision >= 0.9) & (options > options[k] + 0.05) & (found >= 20)
        )
        single = float(options[r[0]]) if len(r) else float(max(0.8, options[k] + 0.05))
        result[label] = dict(
            cut=float(options[k]),
            single=single,
            f1=round(float(f1[k]), 5),
            precision=round(float(precision[k]), 5),
            recall=round(float(found[k] / truth), 5),
            curve=[
                [round(float(v), 4) for v in row]
                for row in zip(options, precision, found / truth, f1)
            ],
        )
    print(
        path.name,
        {
            k: {name: v for name, v in r.items() if name != "curve"}
            for k, r in result.items()
        },
    )
    path.with_suffix(".thresholds.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", nargs="+", type=Path)
    p.add_argument("--data", type=Path, default=Path("shift02"))
    args = p.parse_args()
    for path in args.predictions:
        tune(path, args.data)
