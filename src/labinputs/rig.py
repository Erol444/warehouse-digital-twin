"""Register the reference calibration to a newly solved warehouse coordinate frame."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np


def aligned_rig(public_rig):
    """Fit a scale, yaw and translation using only corresponding camera centers."""
    source = json.loads(Path(__file__).with_name("shift02.json").read_text())
    public = {int(c["cam"]): c for c in public_rig}
    if len(public_rig) != len(source) or set(public) != set(range(len(source))):
        raise ValueError("Reference calibration requires this warehouse's 36 cameras")
    used = [i for i in public if public[i].get("confidence") != "prior"]
    if len(used) < 3:
        raise ValueError("Need three solved cameras to register this rig")
    a, b = [
        np.array([rig[i]["C"][:2] for i in used], float) for rig in (source, public)
    ]
    x, y = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    rotation = np.eye(3)
    rotation[:2, :2] = (u @ vt).T
    scale = s.sum() / np.sum(x * x)
    linear = scale * rotation[:2, :2]
    translation = b.mean(0) - linear @ a.mean(0)
    errors = np.linalg.norm(x @ linear.T - y, axis=1)
    if np.linalg.det(rotation) < 0 or scale <= 0 or np.max(errors) > scale * 0.25:
        raise ValueError("Camera centers do not match this warehouse")
    transform = np.eye(3)
    transform[:2, :2] = linear
    transform[:2, 2] = translation
    for c in source:
        c["C"] = (scale * rotation @ c["C"] + np.r_[translation, 0]).tolist()
        c["R"] = (np.array(c["R"]) @ rotation.T).tolist()
        c["H"] = (transform @ c["H"]).tolist()
        c["basis"] = "Shift 02 calibration in the current warehouse frame"
    return [source[int(c["cam"])] for c in public_rig]


def normalize_fisheye(image, cam, *, diameter=None):
    """Center and scale a calibrated circular fisheye before RF or CNN inference.

    Supply OpenCV pixel-center K and a circle diameter in source pixels.
    D and H operate on rays, so only K changes when resampling the image.
    """
    h, w = image.shape[:2]
    diameter = min(h, w) if diameter is None else float(diameter)
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("Expected a positive lens circle diameter")
    scale = 1024 / diameter
    k = np.asarray(cam["K"], float).copy()
    affine = np.c_[np.eye(2) * scale, 511.5 - scale * k[:2, 2]]
    k[:2, :2] *= scale
    k[:2, 2] = 512
    return cv.warpAffine(image, affine, (1024, 1024)), dict(cam, K=k.tolist())
