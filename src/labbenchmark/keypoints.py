"""Re-score synchronized cloud poses from the public Shift 03 benchmark archive."""

import argparse
import json
from pathlib import Path
from itertools import combinations
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment


def score(frames, reference, predictions, vehicle):
    """Match skeletons and floor contacts independently, one-to-one in each image."""
    count = predicted = poses = contacts = 0
    n = 9 if vehicle else 17
    for key in frames:
        # The first element of each annotation is the longer visible box side.
        labels = reference[key][vehicle]
        observed = predictions[key][vehicle]
        count += len(labels)
        predicted += len(observed)
        if not labels or not observed:
            continue
        tolerances = np.asarray([row[0] for row in labels], dtype=np.float32) * 0.1
        expected = np.asarray([row[1] for row in labels], dtype=np.float32)
        actual = np.asarray(observed, dtype=float)
        if actual.shape[1:] != (n, 2) or expected.shape[1:] != (n, 2):
            raise ValueError(f"Unexpected keypoint shape on {key}")
        distance = np.linalg.norm(actual[:, None] - expected[None, :], axis=3)
        fractions = (distance <= tolerances[None, :, None]).mean(axis=2)
        i, j = linear_sum_assignment(
            fractions + 100 * (fractions >= 0.5), maximize=True
        )
        poses += int(np.count_nonzero(fractions[i, j] >= 0.5))

        def anchor(xy):
            return xy[:, 0] if vehicle else xy[:, 15:17].mean(axis=1)

        errors = np.linalg.norm(
            anchor(actual)[:, None] - anchor(expected)[None, :], axis=2
        )
        valid = errors <= tolerances[None, :]
        i, j = linear_sum_assignment(np.where(valid, errors, 1e7))
        contacts += int(np.count_nonzero(valid[i, j]))
    return {
        "truth": count,
        "pred": predicted,
        "good": poses,
        "contact_correct": contacts,
        "pose_f1": round(2 * poses / (count + predicted), 4)
        if count + predicted
        else None,
        "contact_f1": 2 * contacts / (count + predicted) if count + predicted else None,
    }


def compare(archive, models):
    reference = json.loads(archive.read("poses/reference.json"))
    predictions = {m: json.loads(archive.read(f"poses/{m}.json")) for m in models}
    common = sorted(set.intersection(*(set(p) for p in predictions.values())))
    if not common:
        raise ValueError("No synchronized frames")
    if not set(common).issubset(reference):
        raise ValueError("Missing reference frames")
    print(
        f"{len(common)} shared camera frames · {len({k.split('/')[0] for k in common})} cameras"
    )
    summary = {}
    for model, rows in predictions.items():
        summary[model] = {}
        for vehicle, category in enumerate(("people", "forklifts")):
            result = score(common, reference, rows, vehicle)
            summary[model][category] = result
            print(
                f"{model:10} {category:10} pose F1 {result['pose_f1']:.2%}   contact F1 {result['contact_f1']:.2%}"
            )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    names = ("single8", "control8", "higher8")
    with ZipFile(args.archive) as archive:
        for models in [*combinations(names, 2), names]:
            compare(archive, models)


if __name__ == "__main__":
    main()
