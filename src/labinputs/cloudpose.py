"""Cloud RF-DETR keypoints or RF-DETR + RF-Pose, with coordinates in original fisheye pixels."""

import numpy as np

from tracking import Hit
from .detector import LIMIT, plane


def pose_workflow(spec):
    """Keep one result per camera. Stitching boxes would discard the skeletons."""
    step = next(s for s in spec["steps"] if s["name"] == "detect")
    step.update(
        type="roboflow_core/roboflow_keypoint_detection_model@v2",
        images=step.pop("image"),
        confidence=0.25,
        keypoint_confidence=0.0,
        disable_active_learning=True,
        iou_threshold=0.7,
    )
    if spec["steps"][-1]["name"] == "combine":
        spec["steps"].pop()
        spec["outputs"][-1]["selector"] = "$steps.detect.predictions"
    return spec


def decode_pose(p, left, top, scale):
    """Convert a full-publisher pose into native coordinates on its camera disk."""
    vehicle = p["class"] == "forklift"
    if p["class"] not in ("person", "forklift"):
        return None
    if p["confidence"] < (0.35 if vehicle else 0.25):
        return None
    points = {int(q["class_id"]): q for q in p["keypoints"]}
    size = 9 if vehicle else 17
    if set(points) != set(range(size)):
        raise ValueError("Unexpected keypoint schema for " + p["class"])
    xy = np.array(
        [
            ((points[j]["x"] - left) * scale, (points[j]["y"] - top) * scale)
            for j in range(size)
        ]
    )
    uv = np.array([(p["x"] - left) * scale, (p["y"] - top) * scale])
    if not np.isfinite(xy).all() or not np.isfinite(uv).all():
        return None
    foot = xy[0] if vehicle else xy[15:17].mean(0)
    if np.linalg.norm(foot - 512) >= LIMIT or np.linalg.norm(uv - 512) >= LIMIT:
        return None
    return vehicle, uv, foot, float(p["confidence"]), xy


def split_poses(out, grid, names, row_index, side, *, rows=None):
    """The service reports both boxes and joints in full publisher coordinates."""
    rows = grid if rows is None else rows
    tiles = out if isinstance(out, list) else [out]
    expected = len(names) if row_index is not None else grid * rows
    if len(tiles) != expected:
        raise ValueError("Expected one keypoint response per camera tile")
    height = (2 if row_index is not None else rows) * side
    groups = {name: [] for name in names}
    scale = 1024 / side
    for i, (name, tile) in enumerate(zip(names, tiles)):
        image = tile["image"]
        if (image["width"], image["height"]) != (grid * side, height):
            raise ValueError("Unexpected publisher size in keypoint response")
        top = (row_index if row_index is not None else i // grid) * side
        left = i % grid * side
        for p in tile["predictions"]:
            observation = decode_pose(p, left, top, scale)
            if observation is not None:
                groups[name].append(observation)
    return groups


def observations(name, cam, predictions, fg):
    if not predictions:
        return []
    origin = np.asarray(cam["C"])[:2]
    feet = plane(cam, [p[2] for p in predictions])
    hits = []
    for (vehicle, uv, anchor, confidence, joints), xy in zip(predictions, feet):
        # Ankle joints are slightly above the floor. The vehicle anchor is at z=0.
        if not vehicle:
            xy = origin + 0.98 * (xy - origin)
        if not np.isfinite(xy).all():
            continue
        score = float(np.interp(confidence, [0.25, 0.55, 1], [0.47, 0.84, 1]))
        hit = Hit(name, vehicle, uv, xy, score, True)
        hit.foot = anchor
        hit.cloud_joints = joints
        u, v = np.clip(uv / 4, 0, 255).astype(int)
        hit.motion = float(fg[v, u])
        hits.append(hit)
    return hits
