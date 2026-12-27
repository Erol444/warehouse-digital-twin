"""Project and fuse raw fisheye detections, then assign world tracks."""

from dataclasses import dataclass, field
from pathlib import Path

import cv2 as cv
import numpy as np
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from crop import crops
from rf import box_hits, merge_hits

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def unit(v):
    return v / max(np.linalg.norm(v), 1e-6)


def floor(cam, xy):
    """Inverse equidistant distortion followed by a floor homography."""
    delta = np.asarray(xy) - np.asarray(cam["K"])[:2, 2]
    r = np.linalg.norm(delta)
    ray = np.r_[unit(delta) * np.tan(r / cam["K"][0][0]), 1.0]
    p = np.asarray(cam["H"]) @ ray
    return p[:2] / p[2]


@dataclass
class Hit:
    camera: str
    vehicle: bool
    pixel: np.ndarray
    xy: np.ndarray
    score: float
    cloud: bool = False
    descriptor: np.ndarray | None = None
    identity: int = 0
    local_id: int | None = None


class Detector:
    def __init__(self, mode="rfdetr"):
        if mode not in ("cnn", "rfdetr", "hybrid"):
            raise ValueError(f"Unknown detector mode {mode}")
        self.mode = mode
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2

        def session(name):
            return ort.InferenceSession(
                str(ASSETS / name), opt, providers=["CPUExecutionProvider"]
            )

        self.contact = session("contact.onnx") if mode != "rfdetr" else None
        self.reid = session("osnet.onnx")

    def contacts(self, name, cam, img):
        small = cv.resize(img, (384, 384), interpolation=cv.INTER_AREA).astype("f")
        heads = self.contact.run(
            None, {"frame": ((small - 120) / 62).transpose(2, 0, 1)[None]}
        )
        hits = []
        for vehicle, (layer, stride) in enumerate(zip(heads, (4, 8))):
            layer = layer[0]
            prob = expit(layer[:, :, 0] - 4)
            peak = cv.dilate(prob, np.ones((3, 3), np.uint8))
            for y, x in zip(*np.where((prob == peak) & (prob > 0.285))):
                offsets = layer[y, x, 1:]
                ctr = (np.array([x + 0.5, y + 0.5]) + offsets[:2]) * stride * 1024 / 384
                foot = ctr + 32 * offsets[2:]
                if max(np.linalg.norm(foot - 512), np.linalg.norm(ctr - 512)) > 419:
                    continue
                confidence = float(prob[y, x])
                if confidence >= 0.47:
                    hits.append(
                        Hit(name, bool(vehicle), ctr, floor(cam, foot), confidence)
                    )
        return hits

    def detect(self, name, cam, img, predictions):
        hits = self.contacts(name, cam, img) if self.contact is not None else []
        if self.mode != "cnn":
            remote = box_hits(name, cam, predictions)
            hits = remote if self.mode == "rfdetr" else merge_hits(hits, remote)
        return self.describe(img, hits)

    def describe(self, img, hits):
        detections = [
            h
            for h in hits
            if not h.vehicle
            and all(np.linalg.norm(t.pixel - h.pixel) > 45 for t in hits if t.vehicle)
        ]
        if detections:
            batch = crops(
                img[None], np.zeros(len(detections), int), [h.pixel for h in detections]
            )
            rgb = batch[:, :, :, ::-1].astype("f") / 255
            rgb = (rgb - np.array([0.485, 0.456, 0.406], "f")) / np.array(
                [0.229, 0.224, 0.225], "f"
            )
            features = self.reid.run(None, {"crop": rgb.transpose(0, 3, 1, 2)})[0]
            for h, feature in zip(detections, features):
                h.descriptor = unit(feature)
        return detections + [h for h in hits if h.vehicle]


@dataclass
class Group:
    hits: list

    @property
    def vehicle(self):
        return self.hits[0].vehicle

    @property
    def xy(self):
        return np.average(
            [h.xy for h in self.hits],
            axis=0,
            weights=[
                h.score / (1 + np.linalg.norm(h.pixel - 512) ** 2 / 90000)
                for h in self.hits
            ],
        )

    @property
    def descriptor(self):
        return None if self.vehicle else unit(sum(h.descriptor for h in self.hits))


def fuse(hits):
    groups = []
    for hit in sorted(hits, key=lambda h: -h.score):
        options = [
            g
            for g in groups
            if g.vehicle == hit.vehicle
            and all(h.camera != hit.camera for h in g.hits)
            and np.linalg.norm(g.hits[0].xy - hit.xy) < (1.8 if hit.vehicle else 1.25)
        ]
        best = min(options, key=lambda g: np.linalg.norm(g.xy - hit.xy), default=None)
        if best and np.linalg.norm(best.xy - hit.xy) < (1.45 if hit.vehicle else 0.95):
            best.hits.append(hit)
        else:
            groups.append(Group([hit]))
    return [
        g for g in groups if len(g.hits) >= 2 or max(h.score for h in g.hits) > 0.80
    ]


@dataclass
class Track:
    identity: int
    vehicle: bool
    xy: np.ndarray
    descriptor: np.ndarray | None
    time: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    trail: list = field(default_factory=list)

    def cost(self, g, t):
        if self.vehicle != g.vehicle:
            return 1e5
        dt = t - self.time
        dist = np.linalg.norm(g.xy - self.xy - self.velocity * dt)
        if dist > (1.4 + 3 * dt if self.vehicle else 0.85 + 1.9 * dt):
            return 1e5
        appearance = (
            0 if self.vehicle else 1.1 * (1 - float(self.descriptor @ g.descriptor))
        )
        return dist + appearance

    def apply(self, g, t):
        if t > self.time:
            dt = t - self.time
            self.velocity = 0.6 * self.velocity + 0.4 * (g.xy - self.xy) / dt
            self.xy = 0.78 * g.xy + 0.22 * (self.xy + dt * self.velocity)
            if not self.vehicle:
                self.descriptor = unit(0.8 * self.descriptor + 0.2 * g.descriptor)
        for h in g.hits:
            h.identity = self.identity
        self.time = t
        self.trail = [(u, p) for u, p in self.trail if u > t - 4] + [
            (t, self.xy.copy())
        ]


class Tracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1

    def update(self, hits, t):
        groups = fuse(hits)
        self.tracks = [tr for tr in self.tracks if t - tr.time < 2.1]
        if self.tracks and groups:
            cost = np.array([[tr.cost(g, t) for g in groups] for tr in self.tracks])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e4:
                    self.tracks[r].apply(groups[c], t)
        for g in groups:
            if g.hits[0].identity:
                continue
            tr = Track(self.next_id, g.vehicle, g.xy, g.descriptor, t)
            tr.apply(g, t)
            self.next_id += 1
            self.tracks.append(tr)
        return [tr for tr in self.tracks if tr.time == t]
