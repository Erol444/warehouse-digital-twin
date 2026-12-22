"""Regression tests for native fisheye contacts, appearance and rig registration."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from labinputs import LabDetector, aligned_rig, fetch, normalize_fisheye
from labinputs.detector import contacts, plane, project
from labinputs.build import extract


class LabTests(unittest.TestCase):
    def setUp(self):
        self.rig = json.loads(Path(__file__).with_name("shift02.json").read_text())
        self.cam = self.rig[0]
        self.img = np.zeros((1024, 1024, 3), np.uint8)
        self.predictions = [
            dict(x=952, y=510, width=42, height=54, confidence=0.8, **{"class": kind})
            for kind in ("person", "forklift")
        ]

    def test_undistortion_roundtrip(self):
        for principal in (511.5, 512):
            k = np.array(self.cam["K"])
            k[:2, 2] = principal
            c = dict(self.cam, K=k, D=[0.005, -0.001, 0.0, 0.0])
            uv = [[512, 512], [122, 299], [666, 150], [1000, 512]]
            np.testing.assert_allclose(project(c, plane(c, uv)), uv, atol=1e-8)

    def test_extended_radius_and_driver(self):
        detector = LabDetector()
        sample = ("F00", self.cam, self.img, self.predictions)
        batch = detector.detect_batch([sample, ("F01", *sample[1:])])
        for hits in batch:
            self.assertEqual([h.vehicle for h in hits], [False, True])
            self.assertIsNone(hits[1].descriptor)
            self.assertAlmostEqual(np.linalg.norm(hits[0].descriptor), 1, places=5)
            for h in hits:
                np.testing.assert_allclose(plane(self.cam, [h.foot])[0], h.xy)
                self.assertEqual(h.motion, 0)
        single = detector.detect(*sample)
        np.testing.assert_allclose(
            single[0].descriptor, batch[0][0].descriptor, atol=1e-5
        )

    def test_split_hybrid_keeps_local_people_and_accepts_cloud_vehicles(self):
        from tracking import Hit

        d = LabDetector("split_hybrid")
        hit = Hit("F00", False, np.array([512.0, 512.0]), np.array([0.0, 0.0]), 0.8)
        with patch.object(d, "local", return_value=[hit]):
            people, vehicle = d.detect(
                "F00", self.cam, self.img, self.predictions, describe=False
            )
        self.assertIs(people, hit)
        self.assertFalse(people.cloud)
        self.assertTrue(vehicle.cloud and vehicle.vehicle)

    def test_motion_uses_only_past_of_each_camera(self):
        detector = LabDetector()
        self.assertEqual(detector.motion("F00", self.img).max(), 0)
        white = np.full_like(self.img, 255)
        self.assertEqual(detector.motion("F01", white).max(), 0)
        self.assertEqual(detector.motion("F00", white).min(), 1)
        self.assertEqual(detector.motion("F01", white).max(), 0)

    def test_cnn_offset_and_low_confidence_peak(self):
        heads = [np.zeros((1, n, n, 5), np.float32) for n in (96, 48)]
        heads[0][0, 48, 48] = [3.5, -0.5, -0.5, 1, -1]
        heads[0][0, 48, 49] = [3.3, 0, 0, 0, 0]
        heads[1][0, 24, 24] = [6, -0.5, -0.5, 0, 0]
        person, vehicle = contacts("F00", self.cam, heads)
        self.assertFalse(person.vehicle)
        self.assertEqual(person.score, 0.378)
        np.testing.assert_array_equal(person.foot, [544, 480])
        self.assertTrue(vehicle.vehicle)
        np.testing.assert_array_equal(vehicle.pixel, [512, 512])

    def test_registration(self):
        angle = 0.5
        s, c = np.sin(angle), np.cos(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        t = np.array([-40.0, 40.0, 0])
        public = [dict(cam=r["cam"], C=5 * rotation @ r["C"] + t) for r in self.rig]
        public[2].update(C=[92, 31, 8], confidence="prior")
        mapped = aligned_rig(public[::-1])
        for orig, out in zip(self.rig, mapped[::-1], strict=True):
            np.testing.assert_allclose(out["C"], 5 * rotation @ orig["C"] + t)
            np.testing.assert_allclose(out["R"], orig["R"] @ rotation.T)
            uv = [[200, 450]]
            xy = 5 * plane(orig, uv) @ rotation[:2, :2].T + t[:2]
            np.testing.assert_allclose(plane(out, uv), xy)
        public[1]["C"] = [40, 45, 8]
        with self.assertRaisesRegex(ValueError, "match"):
            aligned_rig(public)

    def test_external_resolution(self):
        k = np.array([[163, 0, 319.5], [0, 163, 255.5], [0, 0, 1]])
        src = np.zeros((512, 640, 3), np.uint8)
        src[255:257, 319:321] = 255
        img, cam = normalize_fisheye(src, dict(self.cam, K=k))
        self.assertEqual(img.shape, self.img.shape)
        self.assertEqual(img[512, 512, 0], 255)
        np.testing.assert_array_equal(
            cam["K"], [[326, 0, 512], [0, 326, 512], [0, 0, 1]]
        )

    @patch("labinputs.build.read_frames")
    def test_saved_inputs_match_live(self, read_frames):
        read_frames.return_value = [(0, self.img), (1, self.img)]
        predictions = {f"F00-{j:04}": self.predictions for j in (0, 1)}
        sample = ("F00", self.cam, self.img, self.predictions)
        live = LabDetector().detect(*sample)
        with tempfile.TemporaryDirectory() as tmp:
            extract(tmp, tmp, {"rfdetr": predictions}, fps=30, rig=[self.cam])
            root = Path(tmp) / "rfdetr"
            frames = json.loads((root / "hits/F00.json").read_text())["frames"]
            expected = [[h.vehicle, h.score, *h.pixel, *h.foot] for h in live]
            np.testing.assert_allclose(frames, [expected, expected])
            with np.load(root / "reid/F00.npz") as a:
                np.testing.assert_array_equal(a["ix"], [0])
                np.testing.assert_allclose(a["vec"][0], live[0].descriptor, atol=2e-4)

    @patch("labinputs.archive.requests.get")
    def test_invalid_archive(self, get):
        get.return_value.__enter__.return_value.iter_content.return_value = [b"partial"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(tmp)
            self.assertEqual(list(Path(tmp).iterdir()), [])
