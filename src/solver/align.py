"""Register the solved points to the measured plan and write an RGB point cloud."""

import json
import pickle
from pathlib import Path

from profiles import NAME, FOCAL

import cv2
import numpy as np

layout = json.loads(Path(__file__).with_name("layout.json").read_text())
cams = json.loads(Path("estimates.json").read_text())
# Internal scratch produced in this run. Never download pickle files.
with open("work/calib.pkl", "rb") as f:
    d = pickle.load(f)
err, cam, point = d["e"], d["ci"], d["pi"]
good = err < 1.5
observations = np.bincount(cam[good], minlength=len(cams))
use = observations > 40
C = d["C"]
ref = np.array(list(layout.values()))
assert use.sum() >= 29 and np.median(err) < 1, "Insufficient support for this layout"
# A common scale, translation parallel to floor and yaw. Keep the fitted floor at z=0.
a, b = [v[use, :2] - v[use, :2].mean(0) for v in (C, ref)]
u, s, v = np.linalg.svd(a.T @ b)
T = np.eye(3)
T[:2, :2] = u @ v
assert np.linalg.det(T) > 0
scale = s.sum() / np.sum(a * a)
shift = np.r_[np.median((ref - C @ T * scale)[use, :2], axis=0), 0.0]
P = d["X"] @ T * scale + shift
C = C @ T * scale + shift
for i, c in enumerate(cams):
    R = d["R"][i] @ T
    if i in (10, 16, 27) or not use[i] or np.linalg.norm(C[i] - ref[i]) > 1.2:
        C[i] = ref[i]
        R = np.diag([1.0, -1.0, -1.0])
        c.update(
            basis="architectural landmark prior; no reliable bundle solution",
            confidence="prior",
        )
    H = np.linalg.inv(np.column_stack((R[:, :2], -R @ C[i])))
    c.update(
        C=C[i].tolist(),
        R=R.tolist(),
        H=(H / H[2, 2]).tolist(),
        inliers=int(observations[i]),
    )
rgb = np.zeros_like(P)
for i in range(len(cams)):
    hit = (cam == i) & good
    x, y = np.clip(np.rint(d["uv"][hit] + 511.5).astype(int), 0, 1023).T
    rgb[point[hit]] = cv2.imread(f"images/F{i:02}.png")[y, x, ::-1]
valid = (
    (np.bincount(point[good], minlength=len(P)) >= 2)
    & (P[:, 2] > -0.3)
    & (P[:, 2] < 10)
    & (abs(P[:, :2]).max(1) < 62)
)
np.savez_compressed(
    "sparse.npz", xyz=P[valid].astype("f"), colors=rgb[valid].astype("uint8")
)
Path("estimates.json").write_text(json.dumps(cams, indent=1, allow_nan=False))
report = dict(
    trial=NAME,
    focal_mode=FOCAL,
    focal_px=cams[0]["K"][0][0],
    median_pixels=float(np.median(err)),
    observations=len(err),
    landmarks=int(valid.sum()),
    prior_only=[i for i, c in enumerate(cams) if c["confidence"] == "prior"],
)
print(report)
Path("quality.json").write_text(json.dumps(report, indent=2))
