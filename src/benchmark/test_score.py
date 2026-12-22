"""Synthetic regression cases for offline ID and center matching."""

import unittest

from benchmark.score import image_scores, track_scores


class EvaluationTests(unittest.TestCase):
    def test_switch_on_reacquisition(self):
        gt = [[[9, 0, 0]]] * 3
        before, after = [[20, 0.1, 0]], [[21, 0, 0]]
        m = track_scores(gt, [before, [], after])
        self.assertEqual((m["tp"], m["fn"], m["switches"]), (2, 1, 1))
        self.assertEqual(m["idf1"], 0.4)
        m = track_scores(gt, [before, [], before])
        self.assertEqual((m["idf1"], m["switches"]), (0.8, 0))

    def test_global_assignment_and_one_meter_gate(self):
        gt = [[[1, 0, 0], [2, 4, 4]]] * 3
        a = [[90, 0, 0], [91, 4, 4]]
        b = [[91, 0, 0], [90, 4, 4]]
        m = track_scores(gt, [a, b, a])
        self.assertEqual((m["switches"], m["idtp"], m["idf1"]), (4, 4, 0.6667))
        m = track_scores([[[1, 0, 0]]], [[[42, 0, 1]]])
        self.assertEqual((m["tp"], m["idtp"]), (0, 0))

    def test_track_ids_are_unique_per_tick(self):
        with self.assertRaises(ValueError):
            track_scores([[]], [[[1, 0, 0], [1, 1, 1]]])

    def test_raw_center_can_match_beyond_floor_gate(self):
        truth = [{"tracks": [[101, 2, 2]], "boxes": [[0, 101, 962, 500, 986, 524]]}]
        pred = [{"centers": [[0, 974, 512]], "hits": []}]
        self.assertEqual(image_scores(truth, pred, raw=True)["f1"], 1)
        retained = image_scores(truth, pred)
        self.assertEqual((retained["f1"], retained["in_gate"]), (0, 0))

    def test_detection_matching_is_one_to_one_per_camera(self):
        truth = [{"tracks": [[101, 2, 2]], "boxes": [[0, 101, 500, 500, 524, 524]]}]
        pred = [
            {"hits": [[0, 512, 512, 2, 2.5], [0, 515, 515, 2, 3], [1, 512, 512, 2, 2]]}
        ]
        m = image_scores(truth, pred)
        self.assertEqual(
            (m["tp"], m["pred"], m["f1"], m["median_contact_m"]), (1, 3, 0.5, 0.5)
        )


if __name__ == "__main__":
    unittest.main()
