"""Cloud RF-DETR keypoints or RF-DETR + RF-Pose, with coordinates in original fisheye pixels."""

import numpy as np

from tracking import Hit
from .detector import LIMIT, plane


def pose_workflow(spec, forklift_model_id=None):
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
    if forklift_model_id:
        spec["steps"].append(dict(step, name="lift", model_id=forklift_model_id))
        spec["outputs"].append(
            dict(
                type="JsonField",
                name="forklift_predictions",
                selector="$steps.lift.predictions",
            )
        )
    return spec


def combine_classes(people, lifts):
    """Join two outputs from a single timestamp before restoring per-camera pixels."""

    def tiles(value):
        return value if isinstance(value, list) else [value]

    combined = []
    for person_tile, lift_tile in zip(tiles(people), tiles(lifts), strict=True):
        if any(
            person_tile["image"][k] != lift_tile["image"][k]
            for k in ("width", "height")
        ):
            raise ValueError("Keypoint model outputs use different image sizes")
        items = [p for p in person_tile["predictions"] if p["class"] == "person"]
        items.extend(p for p in lift_tile["predictions"] if p["class"] == "forklift")
        combined.append(dict(image=person_tile["image"], predictions=items))
    return combined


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
    result = vehicle, uv, foot, float(p["confidence"]), xy
    if p.get("tracker_id") is not None:
        return (*result, int(p["tracker_id"]))
    return result


def split_poses(
    out, grid, names, row_index, side, *, rows=None, column=None, sliced=True
):
    """The service reports both boxes and joints in full publisher coordinates."""
    rows = grid if rows is None else rows
    tiles = out if isinstance(out, list) else [out]
    expected = len(names) if row_index is not None or not sliced else grid * rows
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
        if column is not None:
            left = column * side
            top = (row_index + i) * side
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
    for pose, xy in zip(predictions, feet):
        vehicle, uv, anchor, confidence, joints = pose[:5]
        # Ankle joints are slightly above the floor. The vehicle anchor is at z=0.
        if not vehicle:
            xy = origin + 0.98 * (xy - origin)
        if not np.isfinite(xy).all():
            continue
        score = float(np.interp(confidence, [0.25, 0.55, 1], [0.47, 0.84, 1]))
        hit = Hit(name, vehicle, uv, xy, score, True)
        hit.local_id = pose[5] if len(pose) > 5 else None
        hit.foot = anchor
        hit.cloud_joints = joints
        u, v = np.clip(uv / 4, 0, 255).astype(int)
        hit.motion = float(fg[v, u])
        hits.append(hit)
    return hits


def tracked_workflow(spec, grid, count, row, column, side):
    """Use separate static crops and tracker instances for each physical view."""
    from copy import deepcopy

    out = deepcopy(spec)
    detector = next(s for s in out["steps"] if s["name"] == "detect")
    out["steps"] = [s for s in out["steps"] if s["name"] in ("stamp", "clock")]
    out["outputs"] = [s for s in out["outputs"] if s["name"] == "clock"]
    for i in range(count):
        y, x = divmod(i, grid)
        if row is not None:
            y, x = (row, i) if column is None else (row + i, column)
        image = "$inputs.image"
        if grid > 1 or row is not None:
            out["steps"].append(
                dict(
                    type="roboflow_core/absolute_static_crop@v1",
                    name=f"view_{i}",
                    images=image,
                    width=side,
                    height=side,
                    x_center=x * side + side // 2,
                    y_center=y * side + side // 2,
                )
            )
            image = f"$steps.view_{i}.crops"
        out["steps"].extend(
            [
                dict(detector, name=f"pose_{i}", images=image),
                dict(
                    type="roboflow_core/trackers_bytetrack@v1",
                    name=f"track_{i}",
                    image=image,
                    detections=f"$steps.pose_{i}.predictions",
                    minimum_consecutive_frames=1,
                    track_activation_threshold=0.35,
                    high_conf_det_threshold=0.35,
                    lost_track_buffer=12,
                ),
            ]
        )
        out["outputs"].append(
            dict(
                type="JsonField",
                name=f"camera_{i}",
                selector=f"$steps.track_{i}.tracked_detections",
            )
        )
        out["outputs"].append(
            dict(
                type="JsonField",
                name=f"raw_{i}",
                selector=f"$steps.pose_{i}.predictions",
            )
        )
    return out


def tracked_tiles(outputs, count):
    """Keep all poses. Only join tracker IDs on the exact detection in this camera."""
    tiles = []
    for i in range(count):
        raw, tracked = outputs[f"raw_{i}"], outputs[f"camera_{i}"]
        ids = {}
        for p in tracked["predictions"]:
            tid = p["tracker_id"]
            if tid is not None and int(tid) >= 0:
                ids[p["detection_id"]] = int(tid)
        poses = [
            dict(p, tracker_id=ids.get(p["detection_id"])) for p in raw["predictions"]
        ]
        tiles.append(dict(image=raw["image"], predictions=poses))
    return tiles


POSE_FIELDS = ("class_name", "confidence", "top_left", "bottom_right", "keypoints_xy")
TRACK_FIELDS = ("tracker_id", "track_top_left", "track_bottom_right")


def compact_workflow(spec, count, *, tracked=True):
    """Request one copy of every raw pose, even before tracker confirmation."""
    spec["outputs"] = [s for s in spec["outputs"] if s["name"] == "clock"]
    fields = POSE_FIELDS + TRACK_FIELDS if tracked else POSE_FIELDS
    # The slicer batches the model. Property Definition then yields one array per tile.
    for i in range(count if tracked else 1):
        for field in fields:
            source = "$steps.detect.predictions"
            name = field
            if tracked:
                name = f"{field}_{i}"
                source = (
                    f"$steps.track_{i}.tracked_detections"
                    if field in TRACK_FIELDS
                    else f"$steps.pose_{i}.predictions"
                )
            spec["steps"].append(
                dict(
                    type="roboflow_core/property_definition@v1",
                    name=name,
                    data=source,
                    operations=[
                        dict(
                            type="DetectionsPropertyExtract",
                            property_name=field.removeprefix("track_"),
                        )
                    ],
                )
            )
            spec["outputs"].append(
                dict(type="JsonField", name=name, selector=f"$steps.{name}.output")
            )
    return spec


def compact_tiles(outputs, count, grid, row, column, side, rows, *, tracked=True):
    """Restore crop-local arrays to publisher coordinates, skipping ambiguous ID joins."""
    from collections import Counter

    if not tracked:
        sliced = row is not None or grid > 1
        expected = count if row is not None else grid * rows
        arrays = {k: outputs[k] if sliced else [outputs[k]] for k in POSE_FIELDS}
        if any(len(a) != expected for a in arrays.values()):
            raise ValueError("Expected one compact pose output per camera tile")
        outputs = {f"{k}_{i}": a[i] for k, a in arrays.items() for i in range(count)}
        outputs.update({f"{k}_{i}": [] for k in TRACK_FIELDS for i in range(count)})
    tiles = []
    image = dict(width=grid * side, height=(2 if row is not None else rows) * side)
    for i in range(count):
        y, x = divmod(i, grid)
        if row is not None:
            y, x = (row, i) if column is None else (row + i, column)
        left, top = x * side, y * side

        def rectangles(prefix):
            return [
                (*a, *b)
                for a, b in zip(
                    outputs[f"{prefix}top_left_{i}"],
                    outputs[f"{prefix}bottom_right_{i}"],
                    strict=True,
                )
            ]

        boxes = rectangles("")
        tracked = rectangles("track_")
        raw_count, track_count = Counter(boxes), Counter(tracked)
        ids = {
            box: int(tid)
            for box, tid in zip(tracked, outputs[f"tracker_id_{i}"], strict=True)
            if raw_count[box] == track_count[box] == 1
            and tid is not None
            and int(tid) >= 0
        }
        poses = []
        for box, label, score, points in zip(
            boxes,
            outputs[f"class_name_{i}"],
            outputs[f"confidence_{i}"],
            outputs[f"keypoints_xy_{i}"],
            strict=True,
        ):
            x1, y1, x2, y2 = box
            poses.append(
                {
                    "class": label,
                    "confidence": score,
                    "x": left + (x1 + x2) / 2,
                    "y": top + (y1 + y2) / 2,
                    "tracker_id": ids.get(box),
                    "keypoints": [
                        dict(class_id=j, x=left + u, y=top + v)
                        for j, (u, v) in enumerate(points)
                    ],
                }
            )
        tiles.append(dict(image=image, predictions=poses))
    return tiles
