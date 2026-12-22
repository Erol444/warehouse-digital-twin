"""Run Camera Lab's retrospective tracker from per-camera detections and OSNet crops."""

import json
from pathlib import Path

import numpy as np

from labinputs.detector import plane

from . import people, vehicles


def cameras(rig):
    return [dict(cam=i, D=[0.0] * 4) | c for i, c in enumerate(rig)]


def inputs(rig, cache, appearance=True, *, causal=False):
    """Yield detections in native pixel coordinates. Only sample people on OSNet ticks."""
    cache = Path(cache)
    root = cache if (cache / "hits").is_dir() else cache / "tuned"
    shape = None
    for c in cameras(rig):
        i = int(c["cam"])
        name = f"F{i:02d}"
        data = json.loads((root / f"hits/{name}.json").read_bytes())
        hz = int(data["fps"])
        size = len(data["frames"])
        if (
            hz != data["fps"]
            or hz not in (1, 2, 3, 6, 30)
            or not size
            or shape not in (None, (hz, size))
        ):
            raise ValueError(f"Incompatible cadence for {name}: {hz} Hz, {size} frames")
        shape = (hz, size)
        rows = np.asarray(
            [[j, *r] for j, fr in enumerate(data["frames"]) for r in fr], float
        ).reshape(-1, 7)
        if not np.isfinite(rows).all():
            raise ValueError(f"Non-finite detections in {name}")
        stride = 30 // hz
        rows[:, 0] *= stride
        ix = np.flatnonzero((rows[:, 0] % 5 == 0) & (rows[:, 1] == 0))
        vec = None
        if len(ix) and appearance:
            with np.load(cache / f"reid/{name}.npz") as f:
                if not np.array_equal(ix, f["ix"]):
                    raise ValueError(
                        f"Embedding indices differ from detections for {name}"
                    )
                vec = f["vec"].astype("float32")
                if len(vec) != len(ix) or not np.isfinite(vec).all():
                    raise ValueError(f"Invalid descriptors in {name}")
        motion = None if causal else np.load(root / f"motion/{name}.npy")
        if motion is not None and motion.shape != (len(rows),):
            raise ValueError(f"Motion count differs for {name}")
        yield c, rows, motion, ix, vec, stride, size * stride


def vehicle_samples(c, a, m, h):
    ok = (a[:, 2] > 0.44) & ((m > 0.055) | (a[:, 2] > 0.63))
    a = a[ok]
    m = m[ok]
    if not len(a):
        return np.empty((0, 8))
    t, f, s = a[:, :3].T
    x = plane(c, a[:, 5:7]) / h
    v = plane(c, a[:, 3:5]) / h
    cen = np.array(c["C"])[:2] / h
    r = np.linalg.norm(x - cen, axis=1)
    prior = cen + (v - cen) * (0.88 - 0.04 * f[:, None])
    x += 0.73 * (prior - x)
    q = s + 0.13 * np.minimum(m * 5, 1) - 0.07 * r - 0.095 * (m < 0.045)
    z = np.c_[t, f, x, q, np.full(len(x), int(c["cam"])), s, m]
    return z[(r < 3.30) & (q > 0.42)]


def person_samples(cam, a, h):
    floor = plane(cam, a[:, 5:7]) / h
    cen = np.array(cam["C"])[:2] / h
    prior = cen + 0.88 * (plane(cam, a[:, 3:5]) / h - cen)
    xy = 0.74 * floor + 0.26 * prior
    rad = np.linalg.norm(xy - cen, axis=1)
    conf = a[:, 2]
    q = (
        conf
        - 0.09 * rad
        - 0.27 * np.minimum(0.5, np.linalg.norm(floor - prior, axis=1))
    )
    keep = (rad < 3.25) & (q > 0.265)
    return np.c_[a[:, 0] // 5, np.full(len(a), int(cam["cam"])), xy, q, conf, rad][
        keep
    ], keep


def track(rig, cache, appearance=True):
    """Full offline pass. Returns a list of per-frame track rows on a 30 Hz timeline."""
    if not rig:
        raise ValueError("At least one camera required")
    h = np.median([cam["C"][2] for cam in rig])
    legacy = []
    rows = []
    vectors = []
    for c, a, m, ix, vec, stride, size in inputs(rig, cache, appearance):
        legacy.append(vehicle_samples(c, a, m, h))
        if not len(ix):
            continue
        b, keep = person_samples(c, a[ix], h)
        rows.append(b)
        if appearance:
            vectors.append(vec[keep])
    s = np.vstack(legacy)
    s = s[np.argsort(s[:, 0], kind="stable")]
    frames = [[] for _ in range(size)]
    # Retain the legacy person pass so original vehicle IDs are reproducible.
    uid = vehicles.run(s, 0, frames, h, 0, stride)
    vehicles.run(s, 1, frames, h, uid, stride)
    frames = vehicles.handoff(vehicles.join(frames, h), h, stride)
    a = np.vstack(rows) if rows else np.empty((0, 7))
    order = np.argsort(a[:, 0], kind="stable")
    feats = np.vstack(vectors)[order] if vectors else None
    step = max(stride // 5, 1)
    batches, occupied = people.collect((a[order], feats), frames[::5], h, step)
    paths = people.stitch(people.associate(batches, appearance, step), appearance)
    return people.publish(frames, paths, occupied, h, step)
