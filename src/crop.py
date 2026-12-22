"""Radial normalization of raw fisheye contacts. xy in 1024 pixel-edge units."""

import cv2 as cv
import numpy as np

H, W = 96, 64


def crops(frames, ts, xy):
    assert (
        frames.ndim == 4 and frames.shape[1] == frames.shape[2] and frames.shape[3] == 3
    )
    xy = np.asarray(xy, dtype=np.float32).reshape(-1, 2)
    disp = xy - 512.0
    radius = np.linalg.norm(disp, axis=1)
    nx, ny = (disp / np.maximum(radius[:, None], 1.0e-4)).T
    nx[radius < 1] = 0
    ny[radius < 1] = -1
    h = np.interp(
        radius,
        [0, 80, 160, 240, 300, 350, 400, 450, 510],
        [48, 57, 66, 65, 60, 49, 36, 24, 17],
    )
    width = np.interp(
        radius,
        [0, 80, 160, 240, 300, 350, 400, 450, 510],
        [47, 44, 42, 39, 35, 30, 23, 15, 12],
    )
    f = frames.shape[1] / 1024
    a = -ny * width / W * f
    b = -nx * h / H * f
    c = nx * width / W * f
    d = -ny * h / H * f
    u = xy[:, 0] * f - 0.5 - (W - 1) / 2 * a - (H - 1) / 2 * b
    v = xy[:, 1] * f - 0.5 - (W - 1) / 2 * c - (H - 1) / 2 * d
    mat = np.stack([a, b, u, c, d, v], axis=1).reshape(-1, 2, 3).astype("f")
    out = np.empty((len(ts), H, W, 3), np.uint8)
    for j, t in enumerate(ts):
        cv.warpAffine(
            frames[t],
            mat[j],
            (W, H),
            dst=out[j],
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )
    return out
