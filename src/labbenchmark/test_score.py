"""Shift 03 cadence, coordinate frame and truth separation checks."""

import unittest
import numpy as np

from .score import from_live, compact, evaluate, from_demo, registration, person_groups


class LabScores(unittest.TestCase):
    def test_registration_ignores_prior_only_cameras(self):
        centers = np.array([[0, 0], [2, 0], [0, 2], [100, 100]])
        rig = [
            {"C": c, "confidence": "prior" if i == 3 else "high"}
            for i, c in enumerate(centers)
        ]
        reference = np.array([[1, 3], [1, 7], [-3, 3], [0, 0]])
        matrix = registration(rig, reference)
        np.testing.assert_allclose(
            matrix, [[0, -2, 1], [2, 0, 3], [0, 0, 1]], atol=1e-8
        )

    def test_score_uses_only_matching_ticks_and_classes(self):
        rows = [[[1, 0, 0, "person"], [2, 1, 0, "forklift"]]] * 360
        truth = [[[101, 1, 2, "person"], [1, 2, 2, "forklift"]], []] * 360
        scores = evaluate(truth, rows, 3, [[1, 0, 1], [0, 1, 2], [0, 0, 1]])
        for kind in ("person", "forklift"):
            self.assertEqual((scores[kind]["idf1"], scores[kind]["idtp"]), (1, 360))

    def test_demo_rejects_missing_or_reordered_samples(self):
        rows = [{"frame": f, "tracks": []} for f in range(0, 3600, 10)]
        self.assertEqual(from_demo(rows)[0], 3)
        with self.assertRaises(ValueError):
            from_demo(rows[1:])
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            from_demo(rows)

    def test_driver_and_stationary_share_one_match(self):
        gt = [[[101, 0, 0], [143, 0.4, 0]]] * 2
        groups = person_groups(gt, [[[1, 0.3, 0]], [[2, 0.3, 0]]])
        self.assertEqual(groups["driver"], {"total": 2, "matched": 2, "switches": 1})
        self.assertEqual(groups["stationary"]["matched"], 0)

    def test_live_never_backfills_from_future_and_expires_old_updates(self):
        rows = [
            {"frame": 5, "tracks": [{"id": 1, "xy": [0, 0], "kind": "person"}]},
            {"frame": 26, "tracks": [{"id": 2, "xy": [1, 1], "kind": "person"}]},
            {"frame": 31, "tracks": []},
        ]
        frames, coverage = from_live(
            rows, {"seconds": 120, "start": 0, "updates": 3, "target_fps": 30}
        )
        self.assertEqual(len(frames), 720)
        # Ticks 0, 5, 10, 15, 20, 25, 30, 35. A newer empty update clears a prior track.
        self.assertEqual(
            [f[0][0] if f else None for f in frames[:8]],
            [None, 1, 1, 1, 1, None, 2, None],
        )
        self.assertEqual(coverage["held_ticks"], 7)
        self.assertEqual(coverage["missing_ticks"], 712)

    def test_live_rejects_wrong_shift_and_nonmonotonic_timestamps(self):
        row = {"frame": 0, "tracks": []}
        for stats in (
            {"seconds": 30},
            {"seconds": 120, "completed": False},
            {"seconds": 120, "source_mode": "site"},
            {"seconds": 120, "start": 1},
            {"seconds": 120, "target_fps": 25},
            {"seconds": 120, "updates": 2},
        ):
            with self.assertRaises(ValueError):
                from_live([row], stats)
        for ticks in ([0, 0], [10, 5], [-1], [3600], [1.5]):
            with self.assertRaises(ValueError):
                from_live([dict(row, frame=i) for i in ticks], {"seconds": 120})
        frames, coverage = from_live([], {"seconds": 120})
        self.assertEqual((len(frames), coverage["missing_ticks"]), (720, 720))

    def test_dense_output_matches_demo(self):
        dense = [[[i, 3, 4, 0, None, 0, [7], "person"]] for i in range(3600)]
        demo = [
            {"frame": i, "tracks": [{"id": i, "xy": [3, 4], "kind": "person"}]}
            for i in range(3600)
        ]
        self.assertEqual((6, compact(dense, 6)), from_demo(demo))
