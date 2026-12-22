"""Project RF-DETR boxes into the warehouse using a class-specific height prior."""

import numpy as np

# Operating points selected on Shift 02 validation cameras only.
THRESHOLDS = (0.34, 0.62)
SINGLE = (0.40, 0.68)
SCALES = (0.88, 0.84)
ONNX_SHA256 = "34b3f37da6d8c546238b7ae4086ba2daf991e5780a1c0f0c960a27722e19d7aa"


def candidates(predictions, thresholds, *, radius=419):
    """Classwise IoU suppression on the raw image, before floor projection."""
    selected = [[], []]
    for p in sorted(predictions, key=lambda x: -float(x["confidence"])):
        label = p["class"].strip().lower()
        if label not in ("person", "forklift"):
            continue
        f = int(label == "forklift")
        score = float(p["confidence"])
        if score < thresholds[f]:
            continue
        uv = np.array([p["x"], p["y"]], dtype=float)
        wh = np.array([p["width"], p["height"]], dtype=float)
        if np.linalg.norm(uv - 512) > radius or np.any(wh <= 0):
            continue
        lo, hi = uv - wh / 2, uv + wh / 2
        area = wh[0] * wh[1]
        for a, b, size in selected[f]:
            overlap = np.maximum(np.minimum(hi, b) - np.maximum(lo, a), 0)
            intersection = overlap[0] * overlap[1]
            if intersection > 0.5 * (area + size - intersection):
                break
        else:
            selected[f].append((lo, hi, area))
            yield f, uv, score


def box_hits(name, cam, predictions, thresholds=THRESHOLDS, single=SINGLE):
    """Estimate positions from RF-DETR boxes without running the contact CNN.

    The box center projects above the floor. The scale factors are the median
    fractions of the camera-to-floor displacement fitted on Shift 02, rounded
    to two decimal places. Refit for other camera heights or object sizes.
    """
    from tracking import Hit, floor

    origin = np.asarray(cam["C"])[:2]
    rows = []
    for f, uv, score in candidates(predictions, thresholds):
        xy = origin + SCALES[f] * (floor(cam, uv) - origin)
        # Match the contact detector's multi-view and single-view gates.
        # Use held-out cameras to select the two breakpoints for each class.
        calibrated = float(
            np.interp(score, (thresholds[f], single[f], 1), (0.47, 0.80, 1))
        )
        rows.append(Hit(name, bool(f), uv, xy, calibrated, True))
    return rows


def merge_hits(local, remote):
    """Keep matched local contact points and admit additional RF detections.

    Pass both sets of detections before person-near-cab suppression.
    """
    rows = list(local)
    matched = set()
    for detection in remote:
        dist, idx = min(
            (
                (np.linalg.norm(h.pixel - detection.pixel), idx)
                for idx, h in enumerate(local)
                if h.vehicle == detection.vehicle and idx not in matched
            ),
            default=(float("inf"), -1),
        )
        radius = 45 if detection.vehicle else 24
        if dist < radius:
            hit = local[idx]
            hit.score = 1 - (1 - hit.score) * (1 - detection.score)
            hit.cloud = True
            matched.add(idx)
        elif all(
            h.vehicle != detection.vehicle
            or np.linalg.norm(h.pixel - detection.pixel) > radius
            for h in rows
        ):
            rows.append(detection)
    return rows


class LocalRFDETR:
    """CPU inference with the same two-class checkpoint as Cloud Streaming."""

    def __init__(self, run):
        import onnxruntime as ort
        from deploy import release_file

        path = release_file(
            run,
            "fisheye-rfdetr.onnx",
            ONNX_SHA256,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, img):
        import cv2 as cv

        small = cv.resize(img, (384, 384), interpolation=cv.INTER_AREA)
        rows = self.session.run(
            ["detections"], {"rgb": cv.cvtColor(small, cv.COLOR_BGR2RGB)[None]}
        )[0][0]
        return [
            {
                "class": ("person", "forklift")[int(label)],
                "confidence": float(score),
                "x": float(x),
                "y": float(y),
                "width": float(w),
                "height": float(h),
            }
            for x, y, w, h, score, label in rows
            if score >= 0.10
        ]
