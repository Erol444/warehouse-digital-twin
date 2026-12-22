"""Upright SIFT on 5 rectified views (floor + 4 vertical 'rack/wall face' views): planes parallel to a view are
related by pure scale+shift between cameras, so orientation-free descriptors are far less ambiguous in aisles.
Then incremental known-rotation SfM: robust 2-point camera resection against triangulated points."""

import os
from pathlib import Path

for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "3")
import json
import pickle
import time

import cv2
import numpy as np

from profiles import CFG, initial_focal

cv2.setNumThreads(int(os.environ["OMP_NUM_THREADS"]))
t0 = time.time()
F = initial_focal(json.load(open("optics.json")))
CX = 511.5
N = 36


def views():
    out = []
    S = 1100
    T = 2.4
    u, v = np.meshgrid(np.arange(S), np.arange(S))
    a = (u - (S - 1) / 2) / (S / 2) * T
    b = (v - (S - 1) / 2) / (S / 2) * T
    out.append(np.dstack([a, b, np.ones_like(a)]))
    W, H = 1300, 700
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    a = (u - (W - 1) / 2) / (W / 2) * 1.8
    b = 0.02 + v / H * 1.9
    o = np.ones_like(a)
    out += [
        np.dstack([a, -o, b]),
        np.dstack([-a, o, b]),
        np.dstack([o, a, b]),
        np.dstack([-o, -a, b]),
    ]
    return out


rng = np.random.default_rng(0)


def ransac(a, b, it=800, thr=np.radians(0.3)):
    n = np.cross(a, b)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > np.radians(1.0)
    n = n / np.maximum(ln, 1e-9)[:, None]
    idx = np.flatnonzero(ok)
    if len(idx) < 8:
        return None
    s = rng.choice(idx, (it, 2))
    t = np.cross(n[s[:, 0]], n[s[:, 1]])
    l = np.linalg.norm(t, axis=1)
    t = t[l > 0.05] / l[l > 0.05, None]
    B = np.einsum("ij,ij->i", a, b)
    den = 1 - B * B + 1e-12
    best, bk, bi = None, 0, None
    sc = (np.abs(t @ n[idx].T) < thr).sum(1)
    for q in sc.argsort()[::-1][:25]:
        x = t[q]
        for sg in (1, -1):
            y = sg * x
            ta = a @ y
            tb = b @ y
            inl = (
                ok
                & (np.abs(n @ y) < thr)
                & ((ta - tb * B) / den > 0)
                & ((ta * B - tb) / den > 0)
            )
            if inl.sum() > bk:
                best, bk, bi = y, inl.sum(), inl
    return None if best is None else (best, bi)


sites = np.array(
    list(json.loads(Path(__file__).with_name("layout.json").read_text()).values())
)

cache = (
    Path(os.environ["WAREHOUSE_FEATURE_CACHE"])
    if os.getenv("WAREHOUSE_FEATURE_CACHE")
    else None
)
if cache and cache.exists():
    # Only load locally generated scratch files.
    with cache.open("rb") as f:
        Pp, Rr, candidates = pickle.load(f)
else:
    V = views()
    maps = []
    for G in V:
        r = np.hypot(G[..., 0], G[..., 1])
        k = F * np.arctan2(r, G[..., 2]) / np.maximum(r, 1e-9)
        maps.append(
            (
                (CX + G[..., 0] * k).astype(np.float32),
                (CX + G[..., 1] * k).astype(np.float32),
            )
        )
    sift = cv2.SIFT_create(
        CFG.features, contrastThreshold=CFG.contrast, edgeThreshold=CFG.edge
    )
    Pp, Rr, De, Vi = [], [], [], []
    for i in range(N):
        im = cv2.imread(f"images/F{i:02d}.png", 0)
        if CFG.clahe:
            im = cv2.createCLAHE(CFG.clahe, (8, 8)).apply(im)
        ps = []
        rs = []
        ds = []
        vs = []
        for q, (mx, my) in enumerate(maps):
            o = cv2.remap(im, mx, my, cv2.INTER_LINEAR)
            kp = list(sift.detect(o, None))
            seen = {}
            for a in kp:
                a.angle = 0.0
                seen[(round(a.pt[0], 1), round(a.pt[1], 1), a.octave)] = a
            kp, d = sift.compute(o, list(seen.values()))
            pt = np.array([a.pt for a in kp], np.float32)
            p = np.c_[
                cv2.remap(mx, pt[:, :1], pt[:, 1:], cv2.INTER_LINEAR),
                cv2.remap(my, pt[:, :1], pt[:, 1:], cv2.INTER_LINEAR),
            ].astype(float)
            d = d / (d.sum(1, keepdims=True) + 1e-9)
            ps.append(p)
            ds.append(np.sqrt(d).astype(np.float32))
            vs.append(np.full(len(p), q))
        p = np.vstack(ps)
        dd = p - CX
        r = np.hypot(*dd.T)
        th = r / F
        Pp.append(p)
        Rr.append(np.c_[dd * (np.sin(th) / np.maximum(r, 1e-6))[:, None], np.cos(th)])
        De.append(ds)
        Vi.append(np.concatenate(vs))
    print("feats", round(time.time() - t0, 1), len(Pp[0]), flush=True)
    candidates = {}
    for i in range(N):
        off_i = np.r_[0, np.cumsum([len(d) for d in De[i]])]
        for j in range(i + 1, N):
            if np.linalg.norm(sites[i] - sites[j]) > 29:
                continue
            off_j = np.r_[0, np.cumsum([len(d) for d in De[j]])]
            mm = []
            for q in range(5):
                s = De[i][q] @ De[j][q].T
                n1 = s.argmax(1)
                r = np.arange(len(s))
                m1 = s[r, n1].copy()
                back = s.argmax(0)
                r = r[back[n1] == r]
                s = s[r]
                s[np.arange(len(r)), n1[r]] = -1
                m2 = s.max(1)
                mm.append((np.c_[r + off_i[q], n1[r] + off_j[q]], 1 - m1[r], 1 - m2))
            candidates[i, j] = mm
        print("matched", i, flush=True)
    if cache:
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            pickle.dump((Pp, Rr, candidates), f)
        tmp.replace(cache)

pairs = {}
for (i, j), mm in candidates.items():
    m = np.vstack([ids[a < CFG.ratio**2 * b] for ids, a, b in mm])
    z = ransac(Rr[i][m[:, 0]], Rr[j][m[:, 1]], thr=np.radians(CFG.angle_deg))
    if z:
        pairs[i, j] = dict(raw=m, m=m[z[1]], t=z[0], n=len(m), k=int(z[1].sum()))
pickle.dump(dict(p=Pp, r=Rr, pairs=pairs, F=F, CX=CX), open("work/match2.pkl", "wb"))
for i in range(N):
    l = sorted(
        [
            (q["k"], q["n"], a + b - i, q["t"] * (1 if a == i else -1))
            for (a, b), q in pairs.items()
            if i in (a, b)
        ],
        key=lambda z: -z[0],
    )[:7]
    print(
        f"F{i:02d}",
        " ".join(
            f"{c}:{k}/{n}({t[0]:+.2f},{t[1]:+.2f},{t[2]:+.2f})" for k, n, c, t in l
        ),
    )
print(round(time.time() - t0, 1), time.ctime())
