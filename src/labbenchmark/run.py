"""Rerun Camera Lab tracking on all of Shift 03, without paid inference."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from labtrack import live_replay, track
from .mix import combine
from .score import compact, evaluate, registration, report

BRANCHES = ("cnn", "rfdetr", "hybrid", "cloud_rf", "cloud_hybrid")


SPLIT = {"split": "cloud_rf", "split_hybrid": "cloud_hybrid"}


def sources(archive, methods):
    """Read raw RF-DETR boxes. Never expose reference tracks to the detector."""
    cached = {}
    inputs = {}
    for method in methods:
        if method == "cnn":
            inputs[method] = None
            continue
        source = "cloud" if method.startswith("cloud_") else "local"
        if source not in cached:
            boxes = json.loads(archive.read(f"boxes/{source}.json"))
            expected = {
                f"F{i:02}-{j:04}" for i in range(36) for j in range(0, 3600, 10)
            }
            if set(boxes) != expected:
                raise ValueError(f"Incomplete {source} detector results")
            cached[source] = boxes
        inputs[method] = cached[source]
    return inputs


def process(args, archive):
    results = {}
    appearance = not args.no_appearance
    suffix = "" if appearance else "-noapp"
    if args.method == "reference":
        from labinputs import fetch

        root = fetch(args.run)
        rig = json.loads((args.rig or root / "estimates.json").read_bytes())
        if args.rig:
            suffix += "-custom-rig"
        frames = track(rig, root, appearance=appearance)
        results["reference" + suffix] = compact(frames, 6)
        return results, rig

    methods = (*BRANCHES, *SPLIT) if args.method == "all" else (args.method,)
    required = (
        BRANCHES
        if args.method == "all"
        else ("cnn", SPLIT[args.method])
        if args.method in SPLIT
        else methods
    )
    root = args.cache or args.run / "lab-3hz"
    if args.reuse:
        rigs = [
            json.loads((root / m / "estimates.json").read_bytes()) for m in required
        ]
        rig = rigs[0]
        if any(r != rig for r in rigs):
            raise ValueError("All branches must use the same calibration")
    else:
        from labinputs import aligned_rig
        from labinputs.build import extract

        rig = aligned_rig(json.loads((args.run / "estimates.json").read_bytes()))
        for name in required:
            (root / name / "estimates.json").unlink(missing_ok=True)
        extract(args.run, root, sources(archive, required), rig=rig)
        for name in required:
            (root / name / "estimates.json").write_text(json.dumps(rig))
    active = [c for c in rig if c["cam"] not in args.exclude]
    with TemporaryDirectory() as tmp:
        for name in methods:
            cache = root / name
            if name in SPLIT:
                cache = Path(tmp) / name
                combine(root, SPLIT[name], cache, cloud_only=args.cloud_only)
            if args.tracker in ("offline", "both"):
                frames = track(active, cache, appearance=appearance)
                results[name + suffix] = compact(frames, 3)
            if args.tracker in ("live", "both"):
                frames = live_replay(
                    active, cache, appearance=appearance, past_motion=True
                )
                results[name + "-live" + suffix] = compact(frames, 3)
    return results, rig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument(
        "--rig",
        type=Path,
        help="Evaluate the archived 30 Hz observations with a supplied estimates.json",
    )
    parser.add_argument("--run", type=Path, default=Path("run"))
    parser.add_argument(
        "--method", choices=(*BRANCHES, *SPLIT, "all", "reference"), default="reference"
    )
    parser.add_argument(
        "--tracker",
        choices=("offline", "live", "both"),
        default="both",
        help="Applies to the 3 Hz branches only",
    )
    parser.add_argument(
        "--no-appearance", action="store_true", help="Disable OSNet association"
    )
    parser.add_argument(
        "--cache", type=Path, help="3 Hz detector output directory, default RUN/lab-3hz"
    )
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse already extracted 3 Hz observations"
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--exclude",
        type=int,
        nargs="+",
        default=[],
        help="Camera indices to withhold from the 3 Hz tracker",
    )
    parser.add_argument(
        "--cloud-only",
        type=int,
        nargs="+",
        help="Use RF truck predictions only on these cameras, CNN elsewhere (split branches)",
    )
    args = parser.parse_args()
    if args.rig and args.method != "reference":
        parser.error("--rig requires --method reference")
    if (
        any(i not in range(36) for i in args.exclude + (args.cloud_only or []))
        or len(set(args.exclude)) == 36
    ):
        parser.error("Use camera indices 0 through 35 and retain at least one camera")
    if args.cloud_only and args.method not in SPLIT:
        parser.error("--cloud-only needs --method split or split_hybrid")
    if args.exclude and args.method == "reference":
        parser.error("--exclude is for 3 Hz experiments")
    if args.method == "reference" and (
        args.tracker == "live" or args.cache or args.reuse
    ):
        parser.error(
            "The 30 Hz reference is offline and uses its own archived observations"
        )
    with ZipFile(args.bundle) as archive:
        results, rig = process(args, archive)
        manifest = json.loads(archive.read("manifest.json"))
        truth = json.loads(archive.read("truth.json"))
    if args.method == "reference":
        hz = 6
        matrix = (
            registration(rig, manifest["mounts"]) if args.rig else manifest["original"]
        )
    else:
        hz, matrix = 3, registration(rig, manifest["mounts"])
    report(
        {name: evaluate(truth, rows, hz, matrix) for name, rows in results.items()},
        args.json,
    )


if __name__ == "__main__":
    main()
