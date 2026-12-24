import unittest

from labbenchmark.keypoints import score


class KeypointScoreTest(unittest.TestCase):
    def test_one_to_one_and_empty(self):
        pose = [[8, 4]] * 17
        truth = {"a": [[[20, pose]], []], "b": [[[20, pose]], []]}
        observations = {"a": [[pose, pose], []], "b": [[], []]}
        r = score(["a", "b"], truth, observations, 0)
        self.assertEqual((r["pred"], r["good"], r["contact_correct"]), (2, 1, 1))
        self.assertEqual(r["pose_f1"], 0.5)
        self.assertIsNone(score(["a"], truth, observations, 1)["pose_f1"])

    def test_vehicle_contact_is_independent(self):
        pose = [[10, 5]] * 9
        truth = {"a": [[], [[10, pose]]]}
        observations = {"a": [[], [[[15, 5]] + pose[1:]]]}
        r = score(["a"], truth, observations, 1)
        self.assertEqual((r["pose_f1"], r["contact_f1"]), (1, 0))
