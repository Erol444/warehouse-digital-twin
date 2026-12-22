"""Repeatable per-run calibration controls."""

import math
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    features: int = 2600
    contrast: float = 0.012
    edge: int = 14
    clahe: float = 2.0
    ratio: float = 0.85
    angle_deg: float = 0.3
    agreement_deg: float = 5
    seed_support: int = 30
    pair_support: int = 60
    loss_scale: float = 1
    rotation_weight: float = 300
    gate_scale: float = 1


TRIALS = {
    "00-stock": Params(),
    "01-ratio78": Params(ratio=0.78),
    "02-ratio90": Params(ratio=0.90),
    "03-ransac18": Params(angle_deg=0.18),
    "04-ransac50": Params(angle_deg=0.50),
    "05-rotation-loose": Params(rotation_weight=80),
    "06-rotation-tight": Params(rotation_weight=1200),
    "07-rotation-fixed": Params(rotation_weight=10000),
    "08-loss-small": Params(loss_scale=0.5),
    "09-loss-large": Params(loss_scale=2),
    "10-high-support": Params(seed_support=45, pair_support=100),
    "11-low-support": Params(seed_support=20, pair_support=40),
    "12-strict": Params(
        ratio=0.8,
        angle_deg=0.2,
        agreement_deg=3,
        gate_scale=0.75,
        loss_scale=0.6,
        rotation_weight=1200,
    ),
    "13-recall": Params(
        ratio=0.91, angle_deg=0.35, loss_scale=0.5, rotation_weight=1200
    ),
    "14-precision": Params(
        ratio=0.84, angle_deg=0.2, loss_scale=0.5, rotation_weight=10000
    ),
    "15-fast": Params(features=1500, contrast=0.025, edge=10),
    "16-fast-reg": Params(
        features=1500,
        contrast=0.025,
        edge=10,
        ratio=0.88,
        rotation_weight=1200,
        loss_scale=0.5,
    ),
    "17-dense": Params(features=3800, contrast=0.008, edge=18),
    "18-dense-strict": Params(
        features=3800,
        contrast=0.008,
        edge=18,
        ratio=0.81,
        rotation_weight=1200,
        loss_scale=0.5,
    ),
    "19-dense-recall": Params(
        features=3800,
        contrast=0.008,
        edge=18,
        ratio=0.9,
        rotation_weight=10000,
        loss_scale=0.6,
    ),
    "20-native": Params(clahe=0.0),
    "21-native-reg": Params(
        clahe=0.0, ratio=0.88, rotation_weight=1200, loss_scale=0.6
    ),
    "22-native-strict": Params(
        clahe=0.0, ratio=0.81, rotation_weight=10000, loss_scale=0.6
    ),
}
DEFAULT_TRIAL = "13-recall"
DEFAULT_FOCAL = "circle"
FOCAL_MODES = ("long", "circle", "joint")
FOCAL = os.environ.get("WAREHOUSE_FOCAL", DEFAULT_FOCAL)
if FOCAL not in FOCAL_MODES:
    raise ValueError(f"Unknown focal method {FOCAL!r}")
JOINT = FOCAL == "joint"
NAME = os.environ.get("WAREHOUSE_TRIAL", DEFAULT_TRIAL)
CFG = TRIALS[NAME]


def initial_focal(camera):
    # A nominal circular 180-degree field spans the image width.
    return 1024 / math.pi if FOCAL == "circle" else camera["K"][0][0]
