"""Run the site calibration profiles, reusing only local feature caches within a site.

Use a private scratch folder. Never pass downloaded caches or untrusted outputs.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from profiles import TRIALS, FOCAL_MODES

HERE = Path(__file__).resolve().parent


def family(profile):
    p = TRIALS[profile]
    return p.features, p.contrast, p.edge, p.clahe


def signature(root):
    h = hashlib.sha256()
    for path in [
        root / "optics.json",
        HERE / "layout.json",
        HERE / "profiles.py",
        HERE / "s03_upright.py",
        *(root / "images" / f"F{i:02d}.png" for i in range(36)),
    ]:
        h.update(path.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("run"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--focal", choices=FOCAL_MODES, nargs="+", default=list(FOCAL_MODES)
    )
    ap.add_argument("--trials", choices=TRIALS, nargs="+", default=list(TRIALS))
    args = ap.parse_args()
    source = args.input.resolve()
    out = args.output.resolve()
    key = signature(source)
    cache = out / "cache"
    cache.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for name in dict.fromkeys(args.trials):
        for mode in dict.fromkeys(args.focal):
            model = "circle" if mode == "circle" else "long"
            groups[model, family(name)].append((model, mode, name))

    def run(trial):
        model, mode, name = trial
        t = time.monotonic()
        folder = out / mode / "results" / name
        (folder / "work").mkdir(parents=True, exist_ok=True)
        (folder / "quality.json").unlink(missing_ok=True)
        (folder / "config.json").write_text(
            json.dumps(dict(focal=mode, **asdict(TRIALS[name])), indent=2)
        )
        for filename in ["optics.json", "images"]:
            path = folder / filename
            if not path.exists():
                path.symlink_to(
                    source / filename, target_is_directory=filename == "images"
                )
            if path.resolve() != (source / filename).resolve():
                raise ValueError(f"Unexpected input {path}. Use a fresh output folder.")
        base = next(k for k in TRIALS if family(k) == family(name))
        env = dict(
            os.environ,
            VECLIB_MAXIMUM_THREADS="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            WAREHOUSE_TRIAL=name,
            WAREHOUSE_FOCAL=mode,
            WAREHOUSE_FEATURE_CACHE=str(cache / f"{key}-{model}-{base}.pkl"),
        )
        for stage, log in [
            ("s03_upright", "match"),
            ("s04_calib", "calib"),
            ("align", "align"),
        ]:
            with (folder / f"{log}.log").open("w") as f:
                subprocess.run(
                    [sys.executable, "-u", str(HERE / (stage + ".py"))],
                    cwd=folder,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        quality = json.loads((folder / "quality.json").read_text())
        print(mode, name, f"{time.monotonic() - t:.1f}s", quality, flush=True)

    with ThreadPoolExecutor(args.jobs) as jobs:
        # One writer per feature configuration. Remaining runs only read caches.
        list(jobs.map(run, (names[0] for names in groups.values())))
        list(jobs.map(run, (name for names in groups.values() for name in names[1:])))


if __name__ == "__main__":
    main()
