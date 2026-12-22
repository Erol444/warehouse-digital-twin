"""Build Camera Lab observations from videos and optional RF-DETR predictions."""

from copy import copy
import json
from pathlib import Path

import numpy as np

from cloud import read_frames
from rf import merge_hits
from .detector import LabDetector, boxes


def save(root, name, frames, fps):
    observations = []
    motion, indices, vectors = [], [], []
    for j, group in enumerate(frames):
        row = []
        for h in group:
            row.append([int(h.vehicle), h.score, *h.pixel, *h.foot])
            if not h.vehicle and j % max(1, fps // 6) == 0:
                indices.append(len(motion))
                vectors.append(h.descriptor)
            motion.append(h.motion)
        observations.append(row)
    for folder in ("hits", "motion", "reid"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "hits" / f"{name}.json").write_text(
        json.dumps(dict(fps=fps, size=1024, frames=observations), separators=(",", ":"))
    )
    np.save(root / "motion" / f"{name}.npy", np.asarray(motion, "f"))
    with (root / "reid" / f"{name}.tmp").open("wb") as f:
        np.savez(
            f,
            ix=np.asarray(indices, int),
            vec=np.asarray(vectors, "float16").reshape(-1, 512),
        )
    (root / "reid" / f"{name}.tmp").replace(root / "reid" / f"{name}.npz")


def extract(run, cache, sources, *, fps=3, cameras=None, rig=None):
    """Generate one cache per branch. Reuse CNN contacts and OSNet across branches."""
    run, cache = Path(run), Path(cache)
    if not sources or not set(sources) <= {
        "cnn",
        "rfdetr",
        "cloud_rf",
        "hybrid",
        "cloud_hybrid",
    }:
        raise ValueError("Unknown detector branch")
    if fps not in (3, 6, 30):
        raise ValueError("Expected 3, 6 or 30 Hz")
    needs_cnn = bool({"cnn", "hybrid", "cloud_hybrid"} & set(sources))
    detector = LabDetector("cnn" if needs_cnn else "rfdetr", fps=fps)
    if rig is None:
        rig = json.loads((run / "estimates.json").read_text())
    for cam in rig:
        i = int(cam["cam"])
        name = f"F{i:02}"
        if cameras is not None and name not in cameras:
            continue
        branches = {branch: [] for branch in sources}
        stream = read_frames(run, name, list(range(0, 3600, 30 // fps)))
        for j, img in stream:
            key = f"{name}-{j:04}"
            fg = detector.motion(name, img)
            local = detector.local(name, cam, img) if needs_cnn else []
            cached = {}
            unique = {}
            for branch, pred in sources.items():
                rows = local
                if branch != "cnn":
                    if id(pred) not in cached:
                        cached[id(pred)] = boxes(name, cam, pred[key])
                    rows = cached[id(pred)]
                    if branch.endswith("hybrid"):
                        rows = merge_hits([copy(h) for h in local], rows)
                for h in rows:
                    u, v = np.clip(h.pixel / 4, 0, 255).astype(int)
                    h.motion = float(fg[v, u])
                    if not h.vehicle:
                        unique.setdefault(tuple(h.pixel), []).append(h)
                branches[branch].append(rows)
            if j % 5 == 0:
                detector.describe([img], [[g[0] for g in unique.values()]])
                for g in unique.values():
                    for h in g[1:]:
                        h.descriptor = g[0].descriptor
        for branch, rows in branches.items():
            save(cache / branch, name, rows, fps)
        print("Saved observations for", name, flush=True)
