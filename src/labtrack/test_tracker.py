"""Small camera fixtures covering the online and retrospective interfaces."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from labtrack import LiveTracker, live_replay, track
from tracking import Hit


def rig():
    return [
        {
            "cam": i,
            "C": [0.0, 0.0, 8.0],
            "K": [[326.0, 0.0, 512.0], [0.0, 326.0, 512.0], [0.0, 0.0, 1.0]],
            "H": np.diag([8.0, 8.0, 1.0]).tolist(),
        }
        for i in range(2)
    ]


def hits(x, truck=False):
    scale = 0.84 if truck else 0.88
    uv = np.array([512 + 326 * np.arctan(x / (8.0 * scale)), 512.0])
    return [
        Hit(
            f"F{i:02}",
            truck,
            uv.copy(),
            np.array([x, 0.0]),
            0.97,
            descriptor=None if truck else np.array([1.0, 0.0]),
        )
        for i in range(2)
    ]


class LiveTests(unittest.TestCase):
    def test_forklift_floor_anchor(self):
        for weight in (0.0, 0.27, 0.75, 1.0):
            tracker = LiveTracker(rig(), forklift_anchor_weight=weight)
            group = hits(0.0, truck=True)
            for hit in group:
                hit.xy[0] = 1.0
            _, vehicles = tracker._project(group)
            self.assertAlmostEqual(vehicles[0].xy[0] * tracker.height, weight)
        with self.assertRaises(ValueError):
            LiveTracker(rig(), forklift_anchor_weight=float("nan"))

    def test_updates_and_current_views(self):
        tracker = LiveTracker(rig())
        self.assertEqual(tracker.update(hits(0), 0.0), [])
        group = hits(0.1)
        (path,) = tracker.update(group, 0.2)
        self.assertEqual([h.identity for h in group], [path.identity] * 2)
        self.assertFalse(path.inferred)
        np.testing.assert_allclose(path.descriptor, [1, 0])
        emitted = path.xy.copy()
        self.assertEqual(tracker.update([], 0.3), [])
        (next_path,) = tracker.update(hits(0.3)[:1], 0.5)
        self.assertEqual(next_path.identity, path.identity)
        # Future observations cannot revise emitted positions or trails.
        np.testing.assert_array_equal(path.xy, emitted)
        self.assertEqual(len(path.trail), 2)
        for t in (0.5, 0.4, np.nan):
            with self.assertRaises(ValueError):
                tracker.update([], t)

    def test_stabilization_opt_out_reports_raw_worker_position(self):
        tracker = LiveTracker(rig(), stabilize_people=False)
        tracker.update(hits(0), 0.0)
        (worker,) = tracker.update(hits(0.1), 0.2)
        np.testing.assert_allclose(worker.xy, [0.1, 0.0])

    def test_duplicate_votes_from_one_camera(self):
        tracker = LiveTracker(rig())
        for t in (0, 0.2):
            self.assertEqual(tracker.update(hits(0)[:1] + hits(0)[:1], t), [])
        (path,) = tracker.update(hits(0)[:1], 0.5)
        self.assertFalse(path.vehicle)

    def test_reid_resolves_two_plausible_candidates(self):
        for appearance in (False, True):
            tracker = LiveTracker(rig(), appearance=appearance)
            tracker.update(hits(0), 0)
            (original,) = tracker.update(hits(0), 0.2)
            nearer = hits(-0.45)
            for item in nearer:
                item.descriptor = np.array([0.0, 1.0])
            matching = hits(0.7)
            (continued,) = tracker.update(nearer + matching, 1.0)
            self.assertEqual(continued.identity, original.identity)
            chosen = matching if appearance else nearer
            self.assertEqual(chosen[0].identity, original.identity)

    def test_person_stabilization_is_causal_and_leaves_vehicle_anchors_alone(self):
        tracker = LiveTracker(rig())
        for t in (0.0, 0.2):
            tracks = tracker.update(hits(0) + hits(4, truck=True), t)
        old, _ = tracks
        worker, truck = tracker.update(hits(0.4) + hits(4.4, truck=True), 0.4)
        self.assertEqual(old.identity, worker.identity)
        np.testing.assert_allclose(old.xy, [0.0, 0.0])
        np.testing.assert_allclose(worker.xy, [0.4 * 0.2 / 0.42, 0.0])
        np.testing.assert_allclose(truck.xy, [4.4, 0.0])
        self.assertFalse(worker.inferred)
        self.assertEqual(tracker.update([], 0.7), [])
        # A new observation after a gap must not be blended with stale motion.
        (resumed,) = tracker.update(hits(0.6), 1.1)
        np.testing.assert_allclose(resumed.xy, [0.6, 0.0])
        self.assertEqual(resumed.identity, old.identity)

    def test_single_view_still_needs_sustained_evidence(self):
        for enabled in (False, True):
            tracker = LiveTracker(rig(), stabilize_people=enabled)
            for t in (0.0, 0.2, 0.4, 0.6):
                hit = hits(0)[0]
                hit.score = 0.65
                tracks = tracker.update([hit], t)
                self.assertEqual(len(tracks), int(enabled and t >= 0.45))

    def test_cab_requires_repeated_person_evidence(self):
        tracker = LiveTracker(rig())
        truck_only = LiveTracker(rig())
        for j in range(16):
            group = hits(j * 0.25, truck=True)
            self.assertTrue(all(p.vehicle for p in truck_only.update(group, j / 6)))
            paths = tracker.update(group + hits(j * 0.25), j / 6)
        (driver,) = [p for p in paths if not p.vehicle]
        self.assertFalse(driver.inferred)
        paths = tracker.update(hits(4, truck=True), 16 / 6)
        (inferred,) = [p for p in paths if not p.vehicle]
        self.assertTrue(inferred.inferred)
        self.assertEqual(inferred.identity, driver.identity)
        np.testing.assert_allclose(inferred.xy, [4, 0])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("hits", "motion", "reid"):
            (self.root / name).mkdir()

    def populate(self, fps=3, empty=False):
        for name in ("F00", "F01"):
            row = [] if empty else [[0, 0.95, 512, 512, 512, 512]]
            count = fps * 4
            frames = [row for _ in range(count)]
            (self.root / "hits" / f"{name}.json").write_text(
                json.dumps(dict(fps=fps, frames=frames))
            )
            np.save(self.root / "motion" / f"{name}.npy", np.zeros(len(row) * count))
            ix = np.arange(0, count, max(1, fps // 6))
            np.savez(
                self.root / "reid" / f"{name}.npz",
                ix=ix,
                vec=np.tile([1, 0], (len(ix), 1)),
            )

    def test_sparse_ticks_and_interpolation(self):
        self.populate()
        frames = track(rig(), self.root)
        self.assertEqual(len(frames), 120)
        self.assertEqual(frames[10][0][6], [0, 1])
        self.assertEqual(frames[11][0][6], [])
        replay = live_replay(rig(), self.root, past_motion=True)
        self.assertEqual(replay[0], [])
        self.assertEqual(replay[10][0][6], [0, 1])
        self.assertEqual(replay[11], [])
        for path in self.root.glob("motion/*.npy"):
            path.unlink()
        self.assertEqual(live_replay(rig(), self.root), replay)

    def test_native_embedding_indices(self):
        self.populate(fps=30)
        self.assertEqual(track(rig(), self.root)[5][0][6], [0, 1])
        np.savez(self.root / "reid/F00.npz", ix=[2], vec=[[1.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "Embedding indices"):
            track(rig(), self.root)
        self.assertTrue(track(rig(), self.root, appearance=False)[5])

    def test_empty_frames_no_fabricated_tracks(self):
        self.populate(empty=True)
        self.assertEqual(track(rig(), self.root), [[]] * 120)
        self.assertEqual(live_replay(rig(), self.root), [[]] * 120)


if __name__ == "__main__":
    unittest.main()
