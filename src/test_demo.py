import json
import unittest

import cv2 as cv
import numpy as np

from streams import compose
from prepare import RUN
from tracking import Hit, Tracker, floor


class Tests(unittest.TestCase):
    def test_tag_outside_lens(self):
        raw = np.zeros((1024, 1024, 3), np.uint8)
        a = compose([raw], 1, 420)
        y, x = np.where(a[:, :, 0] > 0)
        self.assertGreater(np.hypot(x - 319.5, y - 319.5).min(), 320)
        self.assertEqual(
            cv.QRCodeDetector().detectAndDecode(a[:96, :96])[0], "00000420"
        )

    def test_floor(self):
        cam = {"K": [[326, 0, 512], [0, 326, 512], [0, 0, 1]], "H": np.diag([8, -8, 1])}
        np.testing.assert_allclose(floor(cam, [512, 512]), [0, 0])
        np.testing.assert_allclose(floor(cam, [512 + 326 * np.pi / 4, 512]), [8, 0])

    def test_handoff(self):
        tracker = Tracker()

        def h(c, x):
            return Hit(
                c,
                False,
                np.array([512.0, 512.0]),
                np.array([x, 1.0]),
                0.93,
                True,
                np.array([1.0, 0.0]),
            )

        a, b = h("F19", 1), h("F35", 1.1)
        self.assertEqual(len(tracker.update([a, b], 0)), 1)
        c = h("F35", 1.3)
        tracker.update([c], 0.3)
        self.assertEqual(a.identity, c.identity)

    @unittest.skipUnless(
        (RUN / "quality.json").exists(), "run the tutorial for a reconstruction test"
    )
    def test_solution(self):
        cams = json.loads((RUN / "estimates.json").read_text())
        self.assertEqual(len(cams), 36)
        for c in cams:
            self.assertTrue(np.isfinite(np.asarray(c["H"])).all())
            self.assertGreater(c["C"][2], 0)
        self.assertLess(
            json.loads((RUN / "quality.json").read_text())["median_pixels"], 1
        )
