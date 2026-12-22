"""Estimate people and forklift landmarks from native fisheye detections."""

from dataclasses import dataclass
from typing import Protocol

import cv2 as cv
import numpy as np

from . import geometry
from .models import model

PERSON_RADIUS_PX = 415
FORKLIFT_RADIUS_PX = 485

PERSON_EDGES = (
    (0, 5),
    (0, 6),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 12),
    (5, 11),
    (6, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)
FORKLIFT_EDGES = (
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 1),
    (4, 5),
    (5, 6),
    (6, 3),
    (4, 7),
    (3, 8),
)
GRID = np.stack(np.meshgrid(np.arange(112) + 0.5, np.arange(112) + 0.5), axis=-1) - 56


class Detection(Protocol):
    pixel: np.ndarray
    vehicle: bool


@dataclass
class Pose:
    hit: Detection
    xy: np.ndarray
    score: float
    visibility: np.ndarray | None = None


def _project(ray, f, center):
    """Local right, up, back axes to the original equidistant image."""
    x, y, z = ray[..., 0], -ray[..., 1], -ray[..., 2]
    radius = np.hypot(x, y)
    k = f * np.arctan2(radius, z) / np.maximum(radius, 1.0e-8)
    return center + np.stack([k * x, k * y], axis=-1)


def _crop(img, offset, f, center, height, vehicle):
    """Upright perspective view centred on the detection ray."""
    radius = np.linalg.norm(offset)
    dx, dy = offset / radius if radius > 1.0e-6 else (0.0, -1.0)
    s, ct = np.sin(radius / f), np.cos(radius / f)
    R = np.array([[-dy, -dx, 0], [-ct * dx, ct * dy, -s], [s * dx, -s * dy, -ct]])
    dist = (height - (1.23 if vehicle else 0.91)) / ct
    extent = (
        np.full(2, 3.0 + 0.35 * s)
        if vehicle
        else np.array([0.72 + 0.08 * ct, 0.76 * ct + 1.76 * s])
    )
    size = 112 * dist / ((1.35 if vehicle else 1.34) * extent)
    K = np.array([[size[0], 0, 56], [0, size[1], 56], [0, 0, 1.0]])
    P = K @ R @ np.c_[np.eye(3), [0, 0, -height]]
    ray = R[2] + (GRID / size) @ R[:2]
    lookup = (_project(ray, f, center) - 0.5).astype("f")
    tile = cv.remap(img, lookup, None, cv.INTER_LINEAR)
    return tile[:, :, ::-1], P, f * extent / dist


def _unproject(P, pts, f, center):
    uv = np.concatenate([pts, np.ones((*pts.shape[:2], 1))], axis=2)
    return _project(uv @ np.linalg.inv(P[:, :, :3]).transpose(0, 2, 1), f, center)


class PoseEstimator:
    """Reuse one instance across cameras. Pass the complete rig to set scale."""

    def __init__(self, rig, *, people=True, median_height_m=7.5):
        self.scale = median_height_m / np.median([c["C"][2] for c in rig])
        self.forklift = model("forklift")
        self.person = model("person") if people else None

    def _humans(self, rgb, wh):
        size = np.c_[
            np.log(wh[:, 0] / 25.0), np.log(wh[:, 1] / 50.0), wh[:, 1] / wh[:, 0] < 1.38
        ].astype("f")
        cells = rgb.reshape(-1, 7, 16, 7, 16, 3)
        color = (
            np.concatenate([cells.mean((2, 4)), cells.max((2, 4))], axis=3).reshape(
                -1, 294
            )
            / 127.5
            - 1
        )
        points, score = self.person.run(None, dict(rgb=rgb, size=size, color=color))
        return points, score, [None] * len(rgb)

    def _trucks(self, rgb, P):
        geo, right = geometry.features(P)
        raw = self.forklift.run(None, dict(rgb=rgb / 100.0 - 1.15, geometry=geo))[0]
        pose, vis, error = geometry.solve(P, raw, right)
        score = np.clip(np.linalg.norm(raw[:, :2], axis=1), 0.1, 1) * np.exp(
            -np.maximum(0, error - 1.5) * 0.4
        )
        return geometry.project(P, geometry.points(pose)), score, vis

    def predict(self, img, cam, hits):
        """Full 1024×1024 BGR frame and hits in native pixel-edge coordinates."""
        if img.shape != (1024, 1024, 3) or img.dtype != np.uint8:
            raise ValueError("Expected a 1024x1024 uint8 BGR frame.")
        K = np.asarray(cam["K"])
        center = K[:2, 2]
        f = K[0, 0]
        height = self.scale * cam["C"][2]
        groups = [[], []]
        hits = list(hits)
        for hit in hits:
            offset = hit.pixel - center
            limit = FORKLIFT_RADIUS_PX if hit.vehicle else PERSON_RADIUS_PX
            if not np.isfinite(offset).all() or np.linalg.norm(offset) > limit:
                continue
            if not hit.vehicle and (
                self.person is None
                or any(
                    other.vehicle and np.linalg.norm(other.pixel - hit.pixel) < 60
                    for other in hits
                )
            ):
                continue
            groups[int(hit.vehicle)].append(
                (hit, *_crop(img, offset, f, center, height, hit.vehicle))
            )

        result = []
        for vehicle, group in enumerate(groups):
            if not group:
                continue
            matched, tiles, P, wh = zip(*group)
            rgb = np.asarray(tiles, dtype="f")
            P = np.asarray(P)
            pts, score, visibility = (
                self._trucks(rgb, P) if vehicle else self._humans(rgb, np.asarray(wh))
            )
            pixels = _unproject(P, pts, f, center)
            for hit, xy, s, vis in zip(matched, pixels, score, visibility):
                if s >= (0.18 if vehicle else 0.28) and np.isfinite(xy).all():
                    result.append(Pose(hit, xy, float(s), vis))
        return result
