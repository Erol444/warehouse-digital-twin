"""Calibrated multi-camera person association. XY distances in median mounting heights.
Does not use any renderer assets, reference identities or actor count.
"""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from scipy.optimize import linear_sum_assignment as assign
from scipy.spatial.distance import cdist


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-7)


def fuse(rows, vec, rad=0.128):
    # Seed from the strongest observation. One vote per camera.
    used = np.zeros(len(rows), bool)
    xy = rows[:, 2:4]
    d = cdist(xy, xy)
    pts = []
    sensors = []
    features = []
    for i in np.argsort(-rows[:, 4]):
        if used[i]:
            continue
        inds = np.flatnonzero((d[i] < rad) & ~used)
        used[inds] = True
        if len(inds) == 1:
            pos = xy[i]
            cams = [int(rows[i, 1])]
            if vec is not None:
                features.append(vec[i])
        else:
            ix = list(
                {int(rows[k, 1]): k for k in inds[np.argsort(rows[inds, 4])]}.values()
            )
            b = rows[ix]
            cams = sorted(b[:, 1].astype(int).tolist())
            weights = np.exp(6 * (b[:, 4] - rows[i, 4]))
            pos = weights @ b[:, 2:4] / weights.sum()
            if vec is not None:
                features.append(weights @ vec[ix])
        pts.append(
            [
                *pos,
                rows[i, 4] + min(0.25, 0.14 * (len(cams) - 1)),
                rows[i, 5],
                rows[i, 6],
            ]
        )
        sensors.append(cams)
    return (
        np.asarray(pts).reshape(-1, 5),
        sensors,
        unit(np.asarray(features)) if features else None,
    )


def collect(dataset, vehicles, h, step):
    rows, vec = dataset
    cuts = np.searchsorted(rows[:, 0], np.arange(len(vehicles) + 1))
    result = []
    riders = defaultdict(list)
    support = defaultdict(dict)
    for j, fr in enumerate(vehicles):
        a, b = cuts[j : j + 2]
        pts, views, feats = fuse(rows[a:b], None if vec is None else vec[a:b])
        for r in fr:
            if r[-1] == "forklift":
                riders[r[0]].append((j, np.array(r[1:3]) / h))
        if fr and len(pts):
            fleet = [r for r in fr if r[-1] == "forklift"]
            if fleet:
                d = cdist(np.array([r[1:3] for r in fleet]) / h, pts[:, :2])
                for k, i in zip(*assign(np.where(d < 0.116, d, 10))):
                    if d[k, i] < 0.116 and pts[i, 2] > 0.385:
                        support[fleet[k][0]][j] = i
        result.append([pts, views, feats])
    # Require sustained, co-moving person evidence before following the cab through occlusion.
    occupied = {}
    remove = defaultdict(set)
    for k, path in riders.items():
        good = support[k]
        if len(good) * step < max(15, 0.12 * len(path)):
            continue
        positions = np.stack([p for t, p in path if t in good])
        if np.linalg.norm(np.ptp(positions, axis=0)) < 0.25:
            continue
        ts = np.array(sorted(good))
        occ = []
        for j, p in path:
            if np.min(abs(ts - j)) > 36:
                continue
            pts, cams, _ = result[j]
            v = []
            if j in good:
                i = good[j]
                v = cams[i]
                remove[j].add(i)
            # Cab centre is a stable anchor even with a partially occluded driver.
            for slot in np.flatnonzero(np.linalg.norm(pts[:, :2] - p, axis=1) < 0.176):
                remove[j].add(slot)
            occ.append((j, p, v))
        occupied[k] = occ
    for j, s in remove.items():
        a, b, f = result[j]
        keep = [i for i in range(len(a)) if i not in s]
        result[j] = (a[keep], [b[i] for i in keep], None if f is None else f[keep])
    return result, occupied


def associate(batches, appearance, step):
    active = {}
    history = defaultdict(list)
    uid = 0
    for j, (pts, cams, features) in enumerate(batches):
        active = {i: t for i, t in active.items() if j - t[0] <= 11}
        if not len(pts):
            continue
        keys = list(active)

        def add(k, slot):
            p = pts[slot, :2]
            hist = history[k]
            f = features[slot] if appearance else None
            hist.append((j, p, cams[slot], f, *pts[slot, 2:]))
            first = hist[-min(max(2, round(5 / step)), len(hist))]
            vel = np.clip((p - first[1]) / max(2, j - first[0]), -0.046, 0.046)
            if appearance and k in active:
                f = unit(0.83 * active[k][3] + 0.17 * f)
            active[k] = (j, p, vel, f)

        used = set()
        if keys:
            dt = np.array([j - t[0] for t in active.values()])[:, None]
            x = np.stack([t[1] for t in active.values()])
            v = np.stack([t[2] for t in active.values()])
            pred = x + v * np.minimum(6, dt)
            dist = 0.77 * cdist(pred, pts[:, :2]) + 0.23 * cdist(x, pts[:, :2])
            cost = dist + 0.006 * dt - 0.028 * pts[None, :, 2]
            if appearance:
                sim = np.stack([t[3] for t in active.values()]) @ features.T
                cost += np.clip(0.72 - sim, -0.22, 0.55) * (0.10 + 0.009 * dt)
            cost[dist > 0.088 + 0.024 * dt] = 99
            for k, slot in zip(*assign(cost)):
                if cost[k, slot] < 1:
                    add(keys[k], slot)
                    used.add(slot)
        for i, p in enumerate(pts):
            if i in used or p[2] < 0.53:
                continue
            if any(
                (p[0] - x[0]) ** 2 + (p[1] - x[1]) ** 2 < 0.154**2
                for t, x, _, _ in active.values()
                if j - t < 2
            ):
                continue
            uid += 1
            add(uid, i)
    paths = []
    for hist in history.values():
        n = len(hist)
        span = hist[-1][0] - hist[0][0] + 1
        if n < 2 or n * step < 4 or n * step < 0.24 * span:
            continue
        q = np.mean([r[4] for r in hist])
        multi = np.mean([len(r[2]) > 1 for r in hist])
        if q < 0.54 or (multi < 0.10 and (q < 0.60 or n * step < 8)):
            continue
        paths.append(hist)
    return paths


def stitch(paths, appearance):
    if not paths:
        return []

    def end(seg):
        x = seg[0]
        y = seg[min(len(seg) - 1, 5)]
        return x[0], complex(*x[1]), complex(*(y[1] - x[1])) / (y[0] - x[0])

    a, x, u = map(np.array, zip(*(end(p) for p in paths)))
    b, y, v = map(np.array, zip(*(end(p[::-1]) for p in paths)))
    dt = a[None, :] - b[:, None]
    dist = x[None, :] - y[:, None]
    dev = abs(dist - 0.5 * np.clip(dt, 0, 12) * (u[None, :] + v[:, None]))
    stationary = (
        (abs(dist) < 0.084) & (abs(u)[None, :] < 0.013) & (abs(v)[:, None] < 0.013)
    )
    error = 0.65 * dev + 0.35 * abs(dist)
    ratio = error / (0.12 + 0.029 * np.maximum(dt, 0))
    cost = ratio + 0.006 * dt
    cost[stationary] = abs(dist[stationary]) * 3 + dt[stationary] / 320
    if appearance:
        start = unit(np.stack([np.mean([r[3] for r in p[:12]], axis=0) for p in paths]))
        stop = unit(np.stack([np.mean([r[3] for r in p[-12:]], axis=0) for p in paths]))
        sim = stop @ start.T
        cost += np.clip(0.70 - sim, -0.26, 0.55) * 1.4
    invalid = (dt <= 0) | (dt > 140) | ((dt > 32) & ~stationary) | (cost > 1.06)
    n = len(paths)
    values = np.c_[np.where(invalid, 99, cost), np.full((n, n), 1.07)]
    nxt = {i: j for i, j in zip(*assign(values)) if j < n}
    merged = []
    for i in sorted(set(range(n)) - set(nxt.values())):
        seg = list(paths[i])
        while i in nxt:
            i = nxt[i]
            seg.extend(paths[i])
        merged.append(seg)
    return reconcile(merged, appearance)


def reconcile(paths, appearance):
    """Reconcile brief overlaps where two camera groups picked different floor contacts."""
    paths = sorted(paths, key=lambda p: p[0][0])
    n = len(paths)
    if not n:
        return paths
    cost = np.full((n, n), 99.0)
    splits = {}
    xy = [{r[0]: complex(*r[1]) for r in p} for p in paths]
    if appearance:
        start = unit(np.stack([np.mean([r[3] for r in p[:24]], axis=0) for p in paths]))
        stop = unit(np.stack([np.mean([r[3] for r in p[-24:]], axis=0) for p in paths]))
        sim = stop @ start.T
    for i, p in enumerate(paths):
        for j, q in enumerate(paths):
            a, b = q[0][0], p[-1][0]
            gap = a - b
            if a <= p[0][0] or q[-1][0] <= b or gap < -72 or gap > 68:
                continue
            similarity = sim[i, j] if appearance else 0.65
            if gap <= 0:
                pairs = [
                    (abs(xy[i][t] - xy[j][u]), t, u)
                    for t in xy[i]
                    if t >= a - 2
                    for u in range(t + 1, t + 4)
                    if u in xy[j]
                ]
                if not pairs:
                    continue
                d, t, u = min(pairs)
                if d > 0.18 or (d > 0.105 and similarity < 0.55):
                    continue
                if gap < -24 and similarity < 0.72:
                    continue
                value = d + 0.001 * abs(gap) + 0.18 * (0.74 - similarity)
                splits[i, j] = t
            else:
                d = abs(xy[i][b] - xy[j][a])
                if d > 0.11 + 0.048 * gap or (gap > 18 and similarity < 0.73):
                    continue
                value = (
                    0.21 * d / (0.12 + 0.038 * gap)
                    + 0.003 * gap
                    + 0.39 * (0.77 - similarity)
                )
                splits[i, j] = b
            if value < 0.32:
                cost[i, j] = value
    succ = {i: j for i, j in zip(*assign(np.c_[cost, np.full((n, n), 0.33)])) if j < n}
    result = []
    for i in sorted(set(range(n)) - set(succ.values())):
        path = paths[i]
        while i in succ:
            j = succ[i]
            cut = splits[i, j]
            path = [r for r in path if r[0] <= cut] + [
                r for r in paths[j] if r[0] > cut
            ]
            i = j
        result.append(path)
    return result


def publish(vehicles, paths, occupied, h, step):
    frames = [[r for r in fr if r[-1] == "forklift"] for fr in vehicles]
    uid = max((r[0] for fr in frames for r in fr), default=0)

    def emit(seq, rider=False):
        nonlocal uid
        uid += 1
        t = np.array([r[0] * 5 for r in seq])
        xy = np.stack([r[1] for r in seq])
        sensors = {r[0] * 5: r[2] for r in seq}
        ticks = np.arange(
            t[0],
            min(
                len(frames),
                t[-1] + 5 * step if t[-1] >= len(frames) - 5 * step else t[-1] + 1,
            ),
        )
        pos = np.column_stack([np.interp(ticks, t, p) for p in xy.T])
        pos = blur(pos, 4.8, axis=0, mode="nearest") * h
        slot = np.searchsorted(t, ticks).clip(0, len(t) - 1)
        for j, (x, y), k in zip(ticks, pos, slot):
            if j not in sensors and k > 0 and t[k] - t[k - 1] > 86 and j < t[k]:
                continue
            frames[j].append(
                [
                    uid,
                    round(float(x), 5),
                    round(float(y), 5),
                    0,
                    None,
                    0,
                    sensors.get(j, []),
                    "person",
                ]
            )

    for path in paths:
        if len(path) * step < 10:
            continue
        xy = np.stack([r[1] for r in path])
        mult = np.mean([len(r[2]) > 1 for r in path])
        if mult < 0.09:
            q = np.mean([r[4] for r in path])
            if q < 0.615 or (np.linalg.norm(np.ptp(xy, axis=0)) < 0.10 and q < 0.685):
                continue
        emit(path)
    for path in occupied.values():
        emit(path, True)
    return frames
