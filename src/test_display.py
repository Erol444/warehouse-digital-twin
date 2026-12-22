import unittest

import numpy as np

from display import DisplayState
from tracking import Hit, Track
from viewer import label_groups


def hit(key, x):
    return Hit("F00", False, np.array([x, 410.0]), np.zeros(2), 0.93, identity=key)


class DisplayTests(unittest.TestCase):
    def test_marker_short_gap_and_expiry(self):
        d = DisplayState()
        t = Track(7, False, np.array([3.0, 4.0]), None, 1.0)
        d.world(1.0, [t], {})
        self.assertEqual(d.world(1.11, [], {})[0][0].identity, 7)
        self.assertEqual(d.world(1.22, [], {}), ([], {}))

    def test_filter_does_not_change_scoring_data(self):
        d = DisplayState()
        d.world(1.0, [Track(1, False, np.zeros(2), None, 1.0)], {})
        raw = Track(1, False, np.array([1.0, 0.0]), None, 1.033)
        shown = d.world(1.033, [raw], {})[0][0]
        self.assertTrue(0 < shown.xy[0] < 1)
        self.assertEqual(raw.xy[0], 1)
        self.assertEqual(len(raw.trail), 0)

    def test_short_camera_hold_is_local_and_clears(self):
        d = DisplayState()
        a = hit(1, 200)
        d.camera("F00", 1, [a], [])
        d.labels["F00"] = (1.0, {1})
        self.assertEqual(d.camera("F00", 1.08, [], [])[0][0].identity, 1)
        self.assertFalse(d.camera("F01", 1.08, [], [])[0])
        self.assertFalse(d.camera("F00", 1.18, [], [])[0])
        d.clear("F00")
        self.assertNotIn("F00", d.labels)

    def test_label_hysteresis(self):
        left, right = hit(3, 240), hit(4, 359)
        self.assertEqual(len(label_groups([left, right], {})[True]), 1)
        self.assertEqual(len(label_groups([left, right], {}, {3, 4})[True]), 2)
        self.assertEqual(
            label_groups([left, hit(4, 246)], {}, {4})[True][0][0].identity, 4
        )
