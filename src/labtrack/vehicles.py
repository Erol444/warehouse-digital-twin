"""Video-only tracking. Floor geometry in units of median camera height.
Input = fitted cameras + circular image contact estimates + temporal changes.
No renderer dependencies, known actor counts, or reference locations.
"""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def groups(a, radius):
    if not len(a):
        return np.empty((0, 5)), []
    a = a[np.argsort(-a[:, 4])]
    xy = a[:, 2:4]
    d = cdist(xy, xy)
    # Nonmax suppression with consensus around the most reliable contact.
    used = set()
    rows = []
    cams = []
    for i, row in enumerate(a):
        if i in used:
            continue
        group = np.flatnonzero(d[i] < radius).tolist()
        idx = [k for k in group if k not in used]
        used.update(group)
        if len(idx) > 1:
            b = a[idx]
            w = np.exp(6 * (b[:, 4] - row[4]))
            x, y = (b[:, 2:4].T @ w) / w.sum()
            ids = sorted(set(b[:, 5].astype(int).tolist()))
            move = b[:, 7].max()
        else:
            x, y = row[2:4]
            ids = [int(row[5])]
            move = row[7]
        score = row[4] + min(0.2, (len(ids) - 1) * 0.12)
        rows.append((x, y, score, move, len(ids)))
        cams.append(ids)
    return np.array(rows), cams


def run(s, f, frames, h, uid, stride=1):
    a = s[s[:, 1] == f]
    b = np.searchsorted(a[:, 0], np.arange(len(frames) + 1))
    active = {}
    all_tracks = {}
    radius = (0.172, 0.29)[f]
    gate = (0.112, 0.182)[f]
    for j in range(len(frames)):
        pts, views = groups(a[b[j] : b[j + 1]], radius)
        active = {i: k for i, k in active.items() if j - k[0] <= (58, 90)[f]}
        keys = list(active)

        def add(k, slot):
            x = pts[slot, :2]
            hist = all_tracks[k]
            hist.append((j, x, views[slot], *pts[slot, 2:]))
            # Estimate velocity over a longer window, limit extrapolation at stops.
            a0 = hist[max(0, len(hist) - max(2, round(18 / stride)))]
            v = (x - a0[1]) / max(8, j - a0[0])
            v = np.clip(v, -0.014, 0.014)
            active[k] = (j, x, v)

        if not len(pts):
            continue
        used = set()
        if keys:
            delta = np.array([j - u[0] for u in active.values()])
            cur = np.stack([u[1] for u in active.values()])
            pred = (
                cur
                + np.stack([u[2] for u in active.values()])
                * np.minimum(19, delta)[:, None]
            )
            cost = 0.78 * cdist(pred, pts[:, :2]) + 0.22 * cdist(cur, pts[:, :2])
            cost[cost > gate + delta[:, None] * 0.005] = 10
            cost += delta[:, None] * 0.001 - pts[None, :, 2] * 0.035
            for k, slot in zip(*linear_sum_assignment(cost)):
                if cost[k, slot] < 1:
                    add(keys[k], slot)
                    used.add(slot)
        for slot, pt in enumerate(pts):
            if slot in used or pt[2] < (0.635, 0.675)[f]:
                continue
            if any(
                (pt[0] - x[0]) ** 2 + (pt[1] - x[1]) ** 2 < (radius * 1.26) ** 2
                for t, x, v in active.values()
                if j - t < 8
            ):
                continue
            uid += 1
            all_tracks[uid] = []
            add(uid, slot)
    for k, hist in all_tracks.items():
        if len(hist) < 2 or len(hist) * stride < 14:
            continue
        t = np.array([r[0] for r in hist])
        stats = np.array([r[3:] for r in hist])
        xy = np.stack([r[1] for r in hist])
        if len(t) * stride < 0.23 * (t[-1] - t[0] + 1):
            continue
        corroborated = (stats[:, 2] > 1).mean() > 0.13
        moving = (stats[:, 1] > 0.09).mean() > 0.23
        if not (corroborated or moving):
            continue
        if not corroborated and (
            stats[:, 0].mean() < (0.65, 0.70)[f] or len(t) * stride < 28
        ):
            continue
        if (
            not corroborated
            and not moving
            and np.linalg.norm(np.ptp(xy, axis=0)) < 0.04
            and stats[:, 0].mean() < 0.86
        ):
            continue
        ticks = np.arange(t[0], t[-1] + 1)
        loc = np.stack([np.interp(ticks, t, d) for d in xy.T], 1)
        loc = gaussian_filter1d(loc, 4.5, axis=0) * h
        sensors = {r[0]: r[2] for r in hist}
        for j, (x, y) in zip(ticks, loc):
            frames[j].append(
                [
                    k,
                    round(float(x), 5),
                    round(float(y), 5),
                    0,
                    None,
                    0,
                    sensors.get(j, []),
                    ("person", "forklift")[f],
                ]
            )
    return uid


def join(frames, h):
    """Offline trajectory stitching with a one-predecessor, one-successor constraint."""
    out = [[] for _ in frames]
    for typ in ("person", "forklift"):
        truck = typ == "forklift"
        tr = defaultdict(dict)
        for j, fr in enumerate(frames):
            for row in fr:
                if row[-1] == typ:
                    tr[row[0]][j] = row

        # Look for duplicate paths when two sensors disagree about far-edge points.
        def quality(k):
            a = tr[k]
            return sum(1 + min(2, len(v[6])) for v in a.values())

        order = sorted(tr, key=quality, reverse=True)
        pos = {i: {j: complex(r[1], r[2]) / h for j, r in tr[i].items()} for i in order}
        for a, i in enumerate(order):
            if not tr[i]:
                continue
            for k in order[a + 1 :]:
                if not tr[k] or max(tr[k]) < min(tr[i]) or min(tr[k]) > max(tr[i]):
                    continue
                both = tr[i].keys() & tr[k].keys()
                if len(both) < 10:
                    continue
                dist = np.array([abs(pos[i][j] - pos[k][j]) for j in both])
                if np.mean(dist < (0.22 if truck else 0.093)) < 0.75:
                    continue
                if len(both) < 0.52 * len(tr[k]):
                    continue
                for j, r in tr[k].items():
                    if j in tr[i]:
                        tr[i][j][6] = sorted(set(tr[i][j][6] + r[6]))
                    else:
                        tr[i][j] = r
                        pos[i][j] = pos[k][j]
                tr[k].clear()
        keys = [i for i in order if tr[i]]
        if not keys:
            continue
        a = np.array([min(tr[i]) for i in keys])
        b = np.array([max(tr[i]) for i in keys])

        def endpoints(sign):
            x = []
            v = []
            for i in keys:
                ts = sorted(tr[i], reverse=sign < 0)
                start = ts[0]
                end = ts[min(len(ts) - 1, 23)]
                x.append(pos[i][start])
                v.append((pos[i][end] - x[-1]) / (end - start))
            return np.array(x), np.array(v)

        x0, v0 = endpoints(1)
        x1, v1 = endpoints(-1)
        gap = a[None, :] - b[:, None]
        d = x0[None, :] - x1[:, None]
        err = abs(d - np.minimum(gap, 48) * 0.5 * (v0[None, :] + v1[:, None]))
        cost = (0.58 * err + 0.42 * abs(d)) / (
            0.12 + 0.004 * np.maximum(gap, 0)
        ) + 0.0015 * gap
        stationary = (
            (abs(d) < (0.13 if truck else 0.075))
            & (abs(v0[None, :]) < 0.003)
            & (abs(v1[:, None]) < 0.003)
        )
        cost[stationary] = abs(d[stationary]) * 3 + gap[stationary] / 2000
        cost[
            (gap <= 0)
            | ((gap > (245 if truck else 126)) & ~stationary)
            | (gap > 760)
            | (cost > 1.05)
        ] = 100
        nex = {
            keys[i]: keys[j]
            for i, j in zip(*linear_sum_assignment(cost))
            if cost[i, j] < 2
        }
        for k in set(keys) - set(nex.values()):
            u = k
            last = None
            prev = None
            while u is not None:
                for j in sorted(tr[u]):
                    row = tr[u][j]
                    if last is not None and 1 < j - last <= (88 if truck else 55):
                        for n in range(last + 1, j):
                            alpha = (n - last) / (j - last)
                            q = [
                                round(float((1 - alpha) * prev[m] + alpha * row[m]), 5)
                                for m in [1, 2]
                            ]
                            out[n].append([k, *q, 0, None, 0, [], typ])
                    row[0] = k
                    out[j].append(row)
                    prev = row
                    last = j
                u = nex.get(u)
    return out


def handoff(frames, h, stride):
    """Join consistent vehicle track segments across views, allowing brief overlaps."""
    out = [[r for r in fr if r[-1] == "person"] for fr in frames]
    tr = defaultdict(dict)
    for t, fr in enumerate(frames):
        for r in fr:
            if r[-1] == "forklift":
                tr[r[0]][t] = r
    keys = []
    for i, path in tr.items():
        p = np.array([r[1:3] for r in path.values()]) / h
        support = np.mean([len(r[6]) for t, r in path.items() if t % stride == 0])
        extent = np.linalg.norm(np.ptp(p, axis=0))
        if (extent < 0.29 and support < 1.6) or (len(path) < 60 and support < 1.3):
            continue
        keys.append(i)
    cost = np.full((len(keys), len(keys)), 10.0)

    def xy(row):
        return np.array(row[1:3]) / h

    for a, i in enumerate(keys):
        x = tr[i]
        end = max(x)
        for b, k in enumerate(keys):
            y = tr[k]
            begin = min(y)
            dt = begin - end
            if dt < -54 or dt > 180 or min(x) >= begin or max(y) <= end:
                continue
            # Predict across transitions between partial and clear views.
            d = np.linalg.norm(xy(x[end]) - xy(y[begin]))
            if d > 0.47 + abs(dt) * 0.018:
                continue
            cost[a, b] = d + 0.003 * abs(dt)
    nex = {
        keys[i]: keys[j] for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 3
    }
    for i in set(keys) - set(nex.values()):
        rows = {}
        j = i
        while j is not None:
            nxt = tr[j]
            if rows:
                end = max(rows)
                begin = min(nxt)
                left = max(min(rows), min(end, begin) - 8)
                right = min(max(nxt), max(end, begin) + 8)
                while left not in rows:
                    left += 1
                while right not in nxt:
                    right -= 1
                if left < right and right - left <= 90:
                    x = xy(rows[left])
                    y = xy(nxt[right])
                    for t in range(left + 1, right):
                        m = (t - left) / (right - left)
                        row = [
                            i,
                            *np.round((x * (1 - m) + y * m) * h, 5).tolist(),
                            0,
                            None,
                            0,
                            [],
                            "forklift",
                        ]
                        if t in rows:
                            row[6] += rows[t][6]
                        if t in nxt:
                            row[6] += nxt[t][6]
                        row[6] = sorted(set(row[6]))
                        rows[t] = row
                    nxt = {t: r for t, r in nxt.items() if t >= right}
            rows.update(nxt)
            j = nex.get(j)
        for t, r in rows.items():
            r[0] = i
            out[t].append(r)
    return out
