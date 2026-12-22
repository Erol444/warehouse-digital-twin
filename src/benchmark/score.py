"""Score frozen Shift 03 detections and tracks, without rerunning any models."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

LABELS = ("person", "forklift")


def ratio(a, b, digits=4):
    return round(a / b, digits) if b else None


def median(values):
    return round(float(np.median(values)), 4) if values else None


def pairs(cost, valid):
    """Maximize valid matches, then minimize total distance among them."""
    for i, j in zip(*linear_sum_assignment(np.where(valid, cost, 1e7))):
        if valid[i, j]:
            yield i, j


def track_scores(truth, predicted):
    """Compute IDF1 by global assignment and switches by per-tick assignment.

    Each row is [ID, x, y] in meters. Count a switch at a reacquisition if
    the ID changed since the last match, even when samples were missed.
    """
    affinity = Counter()
    last = {}
    errors = []
    ngt = ndet = switches = 0
    ids, tags = set(), set()
    for gt, det in zip(truth, predicted, strict=True):
        if any(len({r[0] for r in frame}) != len(frame) for frame in (gt, det)):
            raise ValueError("A track ID occurs twice at the same timestamp")
        ngt += len(gt)
        ndet += len(det)
        ids.update(r[0] for r in gt)
        tags.update(r[0] for r in det)
        if not gt or not det:
            continue
        d = cdist([r[1:] for r in gt], [r[1:] for r in det])
        valid = d < 1.0
        for i, j in zip(*np.where(valid)):
            affinity[gt[i][0], det[j][0]] += 1
        for i, j in pairs(d, valid):
            ref, tag = gt[i][0], det[j][0]
            if ref in last and last[ref] != tag:
                switches += 1
            last[ref] = tag
            errors.append(d[i, j])
    matches = np.zeros((len(ids), len(tags)), dtype=int)
    ri = {v: i for i, v in enumerate(sorted(ids))}
    ci = {v: i for i, v in enumerate(sorted(tags))}
    for (i, j), count in affinity.items():
        matches[ri[i], ci[j]] = count
    idtp = int(matches[linear_sum_assignment(-matches)].sum())
    tp = len(errors)
    return dict(
        idf1=ratio(2 * idtp, ngt + ndet),
        switches=switches,
        tp=tp,
        fp=ndet - tp,
        fn=ngt - tp,
        precision=ratio(tp, ndet),
        recall=ratio(tp, ngt),
        tracks=len(tags),
        median_error_m=median(errors),
        idtp=idtp,
        idfp=ndet - idtp,
        idfn=ngt - idtp,
    )


def image_scores(truth, predicted, raw=False):
    """Compare full-sensor or retained centers, independent of the tracker."""
    key = "centers" if raw else "hits"
    counts = Counter(
        tp=0, outer_tp=0, placed=0, outer=0, pred=0, truth=0, in_gate=0, in_gate_tp=0
    )
    errors = []
    outer_errors = []
    for gt, det in zip(truth, predicted, strict=True):
        points = {i: xy for i, *xy in gt["tracks"]}
        windows = defaultdict(list)
        hits = defaultdict(list)
        for cam, i, *box in gt["boxes"]:
            windows[cam].append([i, *box])
        for cam, *hit in det[key]:
            hits[cam].append(hit)
        counts.update(pred=len(det[key]), truth=len(gt["boxes"]))
        for cam, rows in windows.items():
            ids = [r[0] for r in rows]
            box = np.asarray(rows)[:, 1:]
            center = (box[:, :2] + box[:, 2:]) / 2
            radius = np.linalg.norm(center - 512, axis=1)
            outer = radius >= 380
            counts["in_gate"] += int((radius <= 419).sum())
            counts["outer"] += int(outer.sum())
            if not hits[cam]:
                continue
            xy = np.asarray(hits[cam])
            d = cdist(center, xy[:, :2])
            limit = np.maximum(8, np.linalg.norm(box[:, :2] - box[:, 2:], axis=1) / 2)
            for i, j in pairs(d, d <= limit[:, None]):
                counts["tp"] += 1
                counts["outer_tp"] += int(outer[i])
                counts["in_gate_tp"] += int(radius[i] <= 419)
                if raw:
                    continue
                error = float(np.linalg.norm(xy[j, 2:] - points[ids[i]]))
                errors.append(error)
                if outer[i]:
                    outer_errors.append(error)
                counts["placed"] += int(error < 1.0)
    tp, total, detected = counts["tp"], counts["truth"], counts["pred"]
    counts = dict(counts)
    counts.update(
        f1=ratio(2 * tp, total + detected, 5),
        precision=ratio(tp, detected, 5),
        recall=ratio(tp, total, 5),
        in_gate_recall=ratio(counts["in_gate_tp"], counts["in_gate"], 5),
        outer_recall=ratio(counts["outer_tp"], counts["outer"], 5),
        correct_within_1m_recall=ratio(counts["placed"], total, 5),
        median_contact_m=median(errors),
        outer_median_contact_m=median(outer_errors),
    )
    if raw:
        return {
            name: counts[name]
            for name in ("tp", "pred", "truth", "f1", "precision", "recall")
        }
    return counts


def evaluate(archive):
    with ZipFile(archive) as data:
        meta = json.loads(data.read("manifest.json"))
        truth = json.loads(data.read("reference.json"))
        frames = list(range(0, 3600, 30 // meta["hz"]))
        if [r["frame"] for r in truth] != frames or meta["cameras"] != 36:
            raise ValueError("Expected all 36 cameras and the entire 120-second shift")
        results = {}
        for name in meta["methods"]:
            pred = json.loads(data.read(name + ".json"))
            if [r["frame"] for r in pred] != frames:
                raise ValueError(f"{name} has missing or misaligned timestamps")
            out = dict(
                hz=meta["hz"], samples=len(frames) * 36, cameras=36, duration=120
            )
            for label in LABELS:
                gt = [r[label] for r in truth]
                det = [r[label] for r in pred]
                out[label] = dict(
                    image=image_scores(gt, det),
                    tracking=track_scores(
                        [r["tracks"] for r in gt], [r["tracks"] for r in det]
                    ),
                )
                if "centers" in det[0]:
                    out[label]["raw"] = image_scores(gt, det, raw=True)
            results[name] = out
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Path to benchmark.zip from the release"
    )
    parser.add_argument(
        "--json", type=Path, help="Write all counts and metrics to a JSON file"
    )
    args = parser.parse_args()
    results = evaluate(args.archive)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"{'Method':<20} {'Class':<10}     Raw F1    Kept F1  Floor err*     IDF1   Switches"
    )
    for method, row in results.items():
        for label in LABELS:
            image, tracks = row[label]["image"], row[label]["tracking"]
            raw = row[label].get("raw")
            raw_f1 = f"{raw['f1']:.2%}" if raw else "—"
            error = image["median_contact_m"]
            value = "n/a" if error is None else f"{error:.3f} m"
            print(
                f"{method:<20} {label:<10}  {raw_f1:>9}  {image['f1']:9.2%}  {value:>10}  {tracks['idf1']:7.2%}   {tracks['switches']:8d}"
            )
    print("* Median Euclidean floor error among matched detections.")


if __name__ == "__main__":
    main()
