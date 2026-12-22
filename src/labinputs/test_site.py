import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from liveinputs import _calibration, _Reader, open_site
from labinputs.detector import plane


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "cam": 0,
            "url_env": "FISHEYE_TEST_URL",
            "size": [1920, 1080],
            "K": [[344, 0, 959.5], [0, 344, 539.5], [0, 0, 1]],
            "D": [0.01, 0, 0, 0],
            "C": [2, 3, 5],
            "H": [[5, 0, 2], [0, -5, 3], [0, 0, 1]],
        }

    def test_floor_points_are_undistorted_before_fit(self):
        camera = dict(self.config)
        ideal = np.array(camera.pop("H"))
        rays = np.array([[-1.0, -1], [-1, 1], [1, 1], [1, -1], [0, 0]])
        uv = cv.fisheye.distortPoints(
            rays[:, None, :], np.array(camera["K"], float), np.array(camera["D"])
        ).reshape(-1, 2)
        xy = (np.c_[rays, np.ones(len(rays))] @ ideal.T)[:, :2]
        cam, raw, size, diameter = _calibration(dict(camera, points=np.c_[uv, xy]))
        np.testing.assert_allclose(cam["H"], ideal, atol=1e-6)
        self.assertEqual(size, (1920, 1080))
        self.assertEqual(diameter, 1080)
        self.assertEqual(raw["K"], self.config["K"])
        pixels = (uv - [959.5, 539.5]) * (1024 / diameter) + 512
        np.testing.assert_allclose(plane(cam, pixels), xy, atol=1e-5)
        with self.assertRaises(ValueError):
            _calibration(dict(camera, points=np.zeros((4, 4))))

    def _open(self, configs):
        with tempfile.TemporaryDirectory() as where:
            path = Path(where) / "site.json"
            path.write_text(json.dumps({"cameras": configs}))
            return open_site(path)

    @patch.dict(os.environ, FISHEYE_TEST_URL="rtsps://localhost/stream-token")
    @patch("liveinputs._Reader")
    def test_site_validates_all_inputs_before_connect(self, reader):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self._open([self.config, self.config])
        reader.assert_not_called()
        rig, sources = self._open([self.config])
        self.assertEqual(list(sources), ["F00"])
        self.assertNotIn("stream-token", json.dumps(rig))
        self.assertIs(reader.call_args.args[2], True)

    @patch("liveinputs.av.open", side_effect=OSError("private URL"))
    def test_read_during_outage(self, decoder):
        reader = _Reader("F00", "rtsp://localhost/private", True, {}, (512, 512), 512)
        try:
            for _ in range(100):
                if reader.status != "connecting":
                    break
                time.sleep(0.001)
            self.assertEqual(reader.status, "reconnecting (OSError)")
            self.assertIsNone(reader.read(0))
        finally:
            reader.close()
        self.assertFalse(reader._worker.is_alive())
        self.assertIsNone(reader.read(1))
