"""Offline tests. The recorded-frame tests run once the demo data is present."""

import json
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from . import _crop, _unproject, geometry, models, PoseEstimator


class PoseTests(unittest.TestCase):
    def test_weights(self):
        for item in (models.MODELS / "SHA256SUMS").read_text().splitlines():
            expected, filename = item.split()
            self.assertEqual(models.digest(models.ROOT / filename), expected)

    def test_tangent_round_trip(self):
        center = np.array([512.0, 512.0])
        f = 1024 / np.pi
        frame = np.zeros((1024, 1024, 3), np.uint8)
        for v in [False, True]:
            for offset in map(np.array, [[0, 0], [300, 215], [-385, 150], [0, -170]]):
                _, P, _ = _crop(frame, offset, f, center, 7.5, v)
                point = _unproject(P[None], np.array([[[56.0, 56.0]]]), f, center)
                np.testing.assert_allclose(point[0, 0], center + offset, atol=1e-6)
                self.assertTrue(np.isfinite(geometry.features(P[None])[0]).all())

    def test_pose_radii(self):
        # Test the radius cutoffs independently of learned confidence scores.
        estimator = PoseEstimator.__new__(PoseEstimator)
        estimator.scale = 1.0
        estimator.person = True
        estimator._humans = lambda rgb, wh: (
            np.full((len(rgb), 17, 2), 56.0),
            np.ones(len(rgb)),
            [None] * len(rgb),
        )
        estimator._trucks = lambda rgb, P: (
            np.full((len(rgb), 9, 2), 56.0),
            np.ones(len(rgb)),
            [None] * len(rgb),
        )
        center = np.array([509.0, 514.0])
        f = 1024 / np.pi
        cam = {"K": [[f, 0, center[0]], [0, f, center[1]], [0, 0, 1]], "C": [0, 0, 7.5]}
        img = np.zeros((1024, 1024, 3), np.uint8)
        for vehicle, limit in [(False, 415), (True, 485)]:
            hits = [
                SimpleNamespace(vehicle=vehicle, pixel=center + [r, 0.0])
                for r in [limit, limit + 0.01, np.nan]
            ]
            poses = estimator.predict(img, cam, hits)
            self.assertEqual(len(poses), 1)
            self.assertIs(poses[0].hit, hits[0])
            np.testing.assert_allclose(poses[0].xy[0], hits[0].pixel, atol=1e-6)

    def test_vehicle_batch(self):
        m = PoseEstimator([{"C": [0, 0, 7.5]}], people=False)
        for n in [1, 3]:
            r = m.forklift.run(
                None,
                {
                    "rgb": np.zeros((n, 112, 112, 3), "f"),
                    "geometry": np.zeros((n, 12), "f"),
                },
            )[0]
            self.assertEqual(r.shape, (n, 29))
            self.assertTrue(np.isfinite(r).all())

    def test_replay(self):
        data = models.ROOT / "run"
        if (
            not (data / "images" / "F35.png").is_file()
            or not (data / "estimates.json").is_file()
        ):
            self.skipTest("Run demo.py --prepare-only first.")
        img = cv2.imread(str(data / "images" / "F35.png"))
        rig = json.loads((data / "estimates.json").read_text())
        cache = models.CACHE / models.BASE
        people = cache.is_file() and models.digest(cache) == models.SHA256
        model = PoseEstimator(rig, people=people)
        hits = [
            SimpleNamespace(vehicle=v, pixel=np.array(x))
            for v, x in [
                (False, [848.8, 334.2]),
                (True, [190.1, 322.6]),
                (True, [920.2, 531.7]),
            ]
        ]
        poses = model.predict(img, rig[35], hits)
        self.assertEqual(len(poses), 2 + int(people))
        # Sanity check against original PyTorch outputs with tolerance for calibration differences.
        for p, reference in zip(poses[-2:], [[203.815, 336.959], [907.53, 530.031]]):
            self.assertEqual(p.xy.shape, (9, 2))
            self.assertEqual(p.visibility.shape, (8,))
            np.testing.assert_allclose(p.xy[0], reference, atol=3)
        if people:
            self.assertEqual(poses[0].xy.shape, (17, 2))
            np.testing.assert_allclose(poses[0].xy[0], [858.8, 327.489], atol=3)
