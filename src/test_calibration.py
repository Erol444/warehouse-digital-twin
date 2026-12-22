import json
import math
from pathlib import Path
import tempfile
import unittest

from prepare import calibration_current
from solver import profiles


class CalibrationTests(unittest.TestCase):
    def test_selected_profile(self):
        self.assertEqual(profiles.DEFAULT_TRIAL, "13-recall")
        self.assertEqual(profiles.DEFAULT_FOCAL, "circle")
        self.assertEqual(len(profiles.TRIALS) * len(profiles.FOCAL_MODES), 69)
        self.assertEqual(profiles.TRIALS["13-recall"].ratio, 0.91)

    def test_initial_focal(self):
        fit = {"K": [[327.1]]}
        expected = 1024 / math.pi if profiles.FOCAL == "circle" else 327.1
        self.assertAlmostEqual(profiles.initial_focal(fit), expected)

    def test_upgrade_old_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertFalse(calibration_current(root))
            stamp = root / "calibration.json"
            stamp.write_text(json.dumps(["old", profiles.FOCAL]))
            self.assertFalse(calibration_current(root))
            stamp.write_text(json.dumps([profiles.NAME, profiles.FOCAL]))
            self.assertTrue(calibration_current(root))
