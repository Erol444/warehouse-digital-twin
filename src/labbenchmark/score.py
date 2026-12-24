"""Score Camera Lab tracks in the Shift 03 metric frame. No inference or cloud calls."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scipy.spatial.distance import cdist

from benchmark.score import LABELS, pairs, track_scores


def registration(rig, centers):
    """Estimate one similarity transform from fixed mount locations, never moving actors."""
    x = np.asarray([v["C"][:2] for v in rig])
    y = np.asarray(centers)
    keep = np.asarray([v["confidence"] != "prior" for v in rig])
    if x.shape != y.shape or keep.sum() < 3:
        raise ValueError("Expected the full Shift 03 rig in camera order")
    a, b = [z[keep] - z[keep].mean(0) for z in (x, y)]
    u, s, v = np.linalg.svd(a.T @ b)
    rot = (u @ v) * s.sum() / np.sum(a * a)
    shift = np.median((y - x @ rot)[keep], axis=0)
    if np.median(np.linalg.norm(x @ rot + shift - y, axis=1)[keep]) >= 0.1:
        raise ValueError(
            "Camera registration residual exceeds the 10 cm median tolerance"
        )
    mat = np.eye(3)
    mat[:2, :2] = rot.T
    mat[:2, 2] = shift
    return mat


def compact(frames, hz):
    """Camera Lab returns full 30 Hz timelines even when only some ticks are observed."""
    if len(frames) != 3600 or hz not in (3, 6):
        raise ValueError("Expected a full 120 seconds of tracks")
    return [[[r[0], r[1], r[2], r[-1]] for r in row] for row in frames[:: 30 // hz]]


def demo_tick(row):
    return [[r["id"], *r["xy"], r["kind"]] for r in row["tracks"]]


def from_live(rows, stats):
    """Sample only the latest state at or before each 6 Hz source tick, for up to 0.5 s."""
    if (
        stats.get("completed") is False
        or stats.get("source_mode", "recording") != "recording"
        or stats.get("seconds") != 120
        or stats.get("start", 0) != 0
        or stats.get("target_fps", 30) != 30
    ):
        raise ValueError(
            "Live scoring requires a 120-second Shift 03 run from 0 s at 30 source fps"
        )
    if stats.get("updates", len(rows)) != len(rows):
        raise ValueError("The live log and update count disagree")
    last = -1
    for row in rows:
        frame = row["frame"]
        if type(frame) is not int or not last < frame < 3600:
            raise ValueError("Live source frame indices must increase within [0, 3600)")
        last = frame
    sampled = []
    index = -1
    missing = held = 0
    for tick in range(0, 3600, 5):
        while index + 1 < len(rows) and rows[index + 1]["frame"] <= tick:
            index += 1
        if index < 0 or tick - rows[index]["frame"] > 15:
            sampled.append([])
            missing += 1
        else:
            sampled.append(demo_tick(rows[index]))
            held += int(tick != rows[index]["frame"])
    return sampled, dict(
        updates=len(rows),
        ticks=len(sampled),
        held_ticks=held,
        missing_ticks=missing,
        max_hold_seconds=0.5,
    )


def from_demo(rows):
    hz = len(rows) // 120
    if hz not in (3, 6, 30) or [row["frame"] for row in rows] != list(
        range(0, 3600, 30 // hz)
    ):
        raise ValueError(
            "Use a complete 120-second run starting at frame 0 at 3, 6 or 30 Hz"
        )
    return min(6, hz), [demo_tick(row) for row in rows[:: max(1, hz // 6)]]


def person_groups(truth, predicted):
    """Diagnose misses by activity after matching all people in the same assignment."""
    positions = {}
    for tick in truth:
        for actor, x, y in tick:
            positions.setdefault(actor, []).append([x, y])
    roles = {}
    for actor, xy in positions.items():
        fixed = np.linalg.norm(np.ptp(xy, axis=0)) < 1
        roles[actor] = (
            "driver" if 143 <= actor <= 148 else "stationary" if fixed else "mobile"
        )
    last = {}
    groups = {
        label: dict(total=0, matched=0, switches=0)
        for label in sorted(set(roles.values()))
    }
    for gt, det in zip(truth, predicted, strict=True):
        for actor, _, _ in gt:
            groups[roles[actor]]["total"] += 1
        if not gt or not det:
            continue
        distance = cdist([r[1:] for r in gt], [r[1:] for r in det])
        for i, j in pairs(distance, distance < 1):
            actor, track = gt[i][0], det[j][0]
            counts = groups[roles[actor]]
            counts["matched"] += 1
            counts["switches"] += int(actor in last and last[actor] != track)
            last[actor] = track
    return groups


def evaluate(truth, rows, hz, matrix):
    if hz not in (3, 6) or len(rows) != 120 * hz or len(truth) != 720:
        raise ValueError("Expected 120 s of predictions and 6 Hz ground truth")
    truth = truth[:: 6 // hz]
    mat = np.asarray(matrix)
    result = dict(hz=hz)
    for label in LABELS:
        gt = [[r[:3] for r in tick if r[3] == label] for tick in truth]
        pred = []
        for tick in rows:
            ids = [r[0] for r in tick if r[3] == label]
            xy = np.asarray([r[1:3] for r in tick if r[3] == label]).reshape(-1, 2)
            xy = xy @ mat[:2, :2].T + mat[:2, 2]
            if not np.isfinite(xy).all():
                raise ValueError("Non-finite tracker coordinates")
            pred.append([[i, *p] for i, p in zip(ids, xy, strict=True)])
        result[label] = track_scores(gt, pred)
        if label == "person":
            result[label]["groups"] = person_groups(gt, pred)
    return result


def report(results, output):
    print("Method                      Hz     People  IDSW    Forklifts  IDSW")
    for key, val in results.items():
        p, f = val["person"], val["forklift"]
        print(
            f"{key:27} {val['hz']}   {p['idf1']:8.2%} {p['switches']:5}    {f['idf1']:8.2%} {f['switches']:5}"
        )
    if output:
        output.write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--live",
        type=Path,
        help="Score a 120-second live run on the 6 Hz source timeline",
    )
    source.add_argument(
        "--run",
        type=Path,
        help="Score a complete public demo directory instead of the frozen runs",
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    with ZipFile(args.bundle) as archive:
        truth = json.loads(archive.read("truth.json"))
        manifest = json.loads(archive.read("manifest.json"))
        results = {}
        if args.live:
            rig = json.loads((args.live / "tracking-rig.json").read_bytes())
            rows, coverage = from_live(
                json.loads((args.live / "tracks.json").read_bytes()),
                json.loads((args.live / "live-stats.json").read_bytes()),
            )
            results["live"] = evaluate(
                truth, rows, 6, registration(rig, manifest["mounts"])
            )
            results["live"]["coverage"] = coverage
            print(
                f"Live updates {coverage['updates']} · {coverage['held_ticks']} held and {coverage['missing_ticks']} missing ticks out of {coverage['ticks']}"
            )
        elif args.run:
            rig_path = args.run / "tracking-rig.json"
            if not rig_path.is_file():
                rig_path = args.run / "estimates.json"
            rig = json.loads(rig_path.read_bytes())
            hz, rows = from_demo(json.loads((args.run / "tracks.json").read_bytes()))
            matrix = registration(rig, manifest["mounts"])
            results["demo"] = evaluate(truth, rows, hz, matrix)
        else:
            for name, info in manifest["runs"].items():
                rows = json.loads(archive.read(f"tracks/{name}.json"))
                results[name] = evaluate(truth, rows, info["hz"], manifest[info["rig"]])
    report(results, args.json)


if __name__ == "__main__":
    main()
