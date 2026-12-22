"""Controlled 3 Hz split by class. Preserve all CNN person observations and descriptors."""

import json

import numpy as np


def combine(root, vehicles, dest, *, cloud_only=None):
    for folder in ("hits", "reid", "motion"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    for i in range(36):
        name = f"F{i:02}"
        frames = [[] for _ in range(360)]
        weights = [[] for _ in frames]
        truck_source = vehicles if cloud_only is None or i in cloud_only else "cnn"
        for kind, branch in enumerate(("cnn", truck_source)):
            data = json.loads((root / branch / "hits" / f"{name}.json").read_bytes())
            if data["fps"] != 3 or len(data["frames"]) != 360:
                raise ValueError("Two synchronized 3 Hz caches required")
            motion = iter(np.load(root / branch / "motion" / f"{name}.npy"))
            for j, tick in enumerate(data["frames"]):
                for row in tick:
                    m = next(motion)
                    if row[0] == kind:
                        frames[j].append(row)
                        weights[j].append(m)
        (dest / "hits" / f"{name}.json").write_text(
            json.dumps(dict(fps=3, frames=frames), separators=(",", ":"))
        )
        np.save(
            dest / "motion" / f"{name}.npy",
            np.asarray([w for tick in weights for w in tick], "f"),
        )
        ix = np.flatnonzero([r[0] == 0 for tick in frames for r in tick])
        with np.load(root / "cnn" / "reid" / f"{name}.npz") as f:
            np.savez(dest / "reid" / f"{name}.npz", ix=ix, vec=f["vec"])
