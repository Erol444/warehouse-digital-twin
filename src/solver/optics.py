"""Estimate a common equidistant focal length via straight Manhattan edges, solely from pixels."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.optimize import minimize_scalar

cv.setNumThreads(1)
data = Path("images")
out = Path(".")


def gradients(p):
    im = cv.imread(str(p), 0).astype("f")
    # Compute a flat sensor mask from the silhouette of the lens
    h, w = im.shape
    yy, xx = np.indices(im.shape, dtype="f")
    x = xx - (w - 1) / 2
    y = yy - (h - 1) / 2
    r = np.hypot(x, y)
    gx = cv.Scharr(im, -1, 1, 0)
    gy = cv.Scharr(im, -1, 0, 1)
    a, b = np.where((r > w * 0.12) & (r < w * 0.476) & (np.hypot(gx, gy) > 425))
    take = np.linspace(0, len(a) - 1, 8000).astype(int)
    idx = a[take], b[take]
    rad = r[idx]
    c = x[idx] / rad
    s = y[idx] / rad
    return np.array([rad, c, s, gx[idx] * c + gy[idx] * s, -gx[idx] * s + gy[idx] * c])


paths = sorted(data.glob("F??.png"))
vals = np.concatenate([gradients(p) for p in paths], axis=1)


def loss(f):
    r, c, s, gr, gt = vals
    t = r / f
    gr = gr * np.cos(t) ** 2
    gt = gt * t / np.tan(t)
    a = c * gr - s * gt
    b = s * gr + c * gt
    return -float(np.mean(1 / (1 + (14 * a * b / (a * a + b * b + 1e-9)) ** 2)))


res = minimize_scalar(
    loss, bounds=(310, 400), method="bounded", options={"xatol": 0.01}
)
f = float(res.x)
cal = dict(
    lens="equidistant",
    K=[[f, 0, 512], [0, f, 512], [0, 0, 1]],
    D=[0, 0, 0, 0],
    count=len(paths),
    samples=vals.shape[1],
    score=-res.fun,
    principle="Joint Manhattan gradient concentration. Up to 8k strong edges per view. Centered pixel-edge origin. Zero added polynomial distortion. All images share the prior of an axis-aligned downward equidistant sensor.",
)
(out / "optics.json").write_text(json.dumps(cal, indent=2))
print(cal)
# Also fit across longer baselines: find candidate straight structures on a
# virtual tangent plane and score their cross-track variance under trial f.
from scipy.optimize import least_squares

initial = f
f = (
    1024 / np.pi
)  # full circle spans 180 degrees; initialize before optimizing line drift
size = 1300
scale = 140
Y, X = (np.indices((size, size), dtype="f") - (size - 1) / 2) / scale
r = np.hypot(X, Y)
q = np.arctan(r) * f / r
pieces = []
lsd = cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
for p in paths:
    im = cv.imread(str(p), 0)
    rect = cv.remap(im, 511.5 + X * q, 511.5 + Y * q, cv.INTER_LINEAR)
    edges = lsd.detect(rect)[0]
    for u, v, x, y in edges.reshape(-1, 4):
        k = int(abs(v - y) > abs(u - x))
        dx = abs(x - u)
        dy = abs(y - v)
        if max(dx, dy) < 68 or min(dx, dy) > 0.085 * max(dx, dy):
            continue
        l, t = (np.array([[u, v], [x, y]]) - (size - 1) / 2) / scale
        a, b = (l, t) if k else (l[::-1], t[::-1])
        ar = np.linalg.norm(a)
        br = np.linalg.norm(b)
        pieces.append([a[0] / ar, np.arctan(ar) * f, b[0] / br, np.arctan(br) * f])
a, b, c, d = np.array(pieces).T


def resid(v):
    return (a * np.tan(b / v) - c * np.tan(d / v)) * scale


fit = least_squares(resid, [f], bounds=(310, 395), loss="cauchy", f_scale=1.1)
f_final = float(fit.x[0])
cal.update(
    edge_focal_px=initial,
    long_lines=len(a),
    K=[[f_final, 0, 512], [0, f_final, 512], [0, 0, 1]],
    long_line_focal_px=f_final,
    median_line_offset_px=float(np.median(abs(resid(f_final)))),
    principle="Measure edge concentration for diagnostics. Initialize at a 180-degree lens, then minimize robust cross-track drift of long rectified segments, common centered equidistant lens with downward axis-aligned mounts. Pixel-edge coordinates.",
)
(out / "optics.json").write_text(json.dumps(cal, indent=2))
print(cal)
