"""Camera Lab contact, appearance and motion extraction in native pixel-edge units."""

import cv2 as cv
import numpy as np
from scipy.special import expit

from crop import crops
from rf import THRESHOLDS, SINGLE, SCALES, candidates, merge_hits
from tracking import Hit, Detector

LIMIT = 0.49 * 1024


def plane(cam, pixels):
    """Undo distortion and map observations to the reconstructed floor."""
    k = np.asarray(cam["K"], float)
    offset = 512.0 - k[:2, 2]
    rays = cv.fisheye.undistortPoints(
        (np.asarray(pixels, float) - offset).reshape(-1, 1, 2),
        k,
        np.asarray(cam["D"], float),
    ).reshape(-1, 2)
    xyz = np.c_[rays, np.ones(len(rays))] @ np.asarray(cam["H"]).T
    return xyz[:, :2] / xyz[:, 2:]


def project(cam, xy):
    """Reproject floor priors to fisheye pixels in the tracker's convention."""
    k = np.asarray(cam["K"], float)
    rays = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(cam["H"]).T
    normalized = rays[:, :2] / rays[:, 2:]
    uv = cv.fisheye.distortPoints(
        normalized.reshape(-1, 1, 2), k, np.asarray(cam["D"], float)
    )
    return uv.reshape(-1, 2) + 512.0 - k[:2, 2]


def contacts(name, cam, heads):
    raw = []
    for f, (head, stride) in enumerate(zip(heads, (4, 8))):
        y = head[0]
        scores = expit(y[..., 0] - 4)
        top = cv.dilate(scores, np.ones((3, 3), np.uint8))
        jj, ii = np.where((scores == top) & (scores > 0.285))
        a = y[jj, ii, 1:]
        uv = (np.c_[ii, jj] + 0.5 + a[:, :2]) * (stride * 1024 / 384)
        feet = uv + 32 * a[:, 2:4]
        keep = np.linalg.norm(feet - 512, axis=1) < LIMIT
        for s, u, p in zip(
            scores[jj, ii][keep].astype(float).round(3),
            uv[keep].round(2),
            feet[keep].round(2),
        ):
            raw.append((f, s, u, p))
    if not raw:
        return []
    result = []
    for (f, s, u, p), xy in zip(raw, plane(cam, [r[3] for r in raw])):
        h = Hit(name, bool(f), u, xy, float(s))
        h.foot = p
        result.append(h)
    return result


def boxes(name, cam, predictions):
    selected = list(candidates(predictions, THRESHOLDS, radius=LIMIT))
    if not selected:
        return []
    origin = np.asarray(cam["C"])[:2]
    raw = plane(cam, [p[1] for p in selected])
    xy = origin + np.array([SCALES[p[0]] for p in selected])[:, None] * (raw - origin)
    result = []
    for (f, u, s), point, foot in zip(selected, xy, project(cam, xy)):
        score = float(np.interp(s, (THRESHOLDS[f], SINGLE[f], 1), (0.47, 0.8, 1)))
        h = Hit(name, bool(f), u, point, score, True)
        h.foot = foot
        result.append(h)
    return result


def gray(img):
    return cv.cvtColor(
        cv.resize(img, (256, 256), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )


def change(frame, reference):
    return cv.boxFilter((cv.absdiff(frame, reference) > 15).astype("f"), -1, (11, 11))


class LabDetector:
    """Stateful per-camera backgrounds. Use one instance per ordered replay."""

    def __init__(self, mode="rfdetr", *, fps=30):
        models = Detector("hybrid" if mode == "split_hybrid" else mode)
        self.mode = mode
        self.contact = models.contact
        self.reid = models.reid
        self.background = {}
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.alpha = 1.0 - np.exp(-1.0 / (fps * 20.0))

    def local(self, name, cam, img):
        small = cv.resize(img, (384, 384), interpolation=cv.INTER_AREA).astype("f")
        heads = self.contact.run(
            None, {"frame": ((small - 120) / 62).transpose(2, 0, 1)[None]}
        )
        return contacts(name, cam, heads)

    def motion(self, name, img):
        current = gray(img)
        if name not in self.background:
            self.background[name] = current.astype("f")
        bg = self.background[name]
        fg = change(current, cv.convertScaleAbs(bg))
        cv.accumulateWeighted(current, bg, self.alpha)
        return fg

    def describe(self, images, groups):
        """Batch all person observations without suppressing seats near forklifts."""
        bgr = []
        matched = []
        for image, group in zip(images, groups, strict=True):
            people = [h for h in group if not h.vehicle]
            if not people:
                continue
            small = cv.resize(image, (512, 512), interpolation=cv.INTER_AREA)
            bgr.append(
                crops(
                    small[None], np.zeros(len(people), int), [h.pixel for h in people]
                )
            )
            matched.extend(people)
        if not matched:
            return
        batch = np.concatenate(bgr)
        for i in range(0, len(batch), 192):
            rgb = batch[i : i + 192, ..., ::-1].astype("f") / 255
            norm = (rgb - np.array([0.485, 0.456, 0.406], "f")) / np.array(
                [0.229, 0.224, 0.225], "f"
            )
            features = self.reid.run(None, {"crop": norm.transpose(0, 3, 1, 2)})[0]
            features /= np.maximum(
                1e-6, np.linalg.norm(features, axis=1, keepdims=True)
            )
            for h, v in zip(matched[i : i + 192], features, strict=True):
                h.descriptor = v

    def detect_batch(self, batch, *, describe=True):
        groups = []
        images = []
        for name, cam, img, predictions in batch:
            if img.shape != (1024, 1024, 3) or img.dtype != np.uint8:
                raise ValueError("Expected 1024×1024 uint8 BGR camera images")
            fg = self.motion(name, img)
            hits = [] if self.contact is None else self.local(name, cam, img)
            if self.mode != "cnn":
                remote = boxes(name, cam, predictions)
                if self.mode == "split_hybrid":
                    hits = [h for h in hits if not h.vehicle] + merge_hits(
                        [h for h in hits if h.vehicle], [h for h in remote if h.vehicle]
                    )
                else:
                    hits = remote if self.mode == "rfdetr" else merge_hits(hits, remote)
            for h in hits:
                u, v = np.clip(h.pixel / 4, 0, 255).astype(int)
                h.motion = float(fg[v, u])
            groups.append(hits)
            images.append(img)
        if describe:
            self.describe(images, groups)
        return groups

    def detect(self, name, cam, img, predictions, *, describe=True):
        return self.detect_batch([(name, cam, img, predictions)], describe=describe)[0]
