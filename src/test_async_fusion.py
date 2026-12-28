"""Deterministic checks for delayed camera replies, without starting a stream."""

import asyncio
import io
import sys
import tempfile
import time
import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from demo import arguments
from labtrack import LiveTracker
from labtrack.forecast import FloorForecast
from labtrack.test_tracker import hits, rig
from live import AsyncFusion, Fusion, _fuse, align_delayed, bridge_tracks, pose_window
from streams import RATE


def reply(frame, *names):
    return frame, {name: (frame, None, []) for name in names}


def lane(*results):
    return SimpleNamespace(results=deque(results), counts={})


def options(*args):
    with (
        patch.dict("os.environ", ROBOFLOW_API_KEY="unused"),
        patch.object(sys, "argv", ["warehouse", "--model-id", "test/1", *args]),
        patch.object(sys, "stderr", io.StringIO()),
    ):
        return arguments()


WINDOW = ("--cloud-pose", "--pose-window", "5")


class AsyncFusionTests(unittest.TestCase):
    def test_full_warehouse_defaults(self):
        for options_list in ([], ["--sessions", "8"]):
            opt = options("--cloud-pose", *options_list)
            self.assertTrue(opt.high_quality_uplink and opt.compact_pose)
            self.assertTrue(opt.async_fusion and opt.release_when_ready)
            self.assertEqual(
                (opt.pose_window, opt.pose_wait_ms, opt.inference_cap), (5, 750, 6)
            )
            self.assertEqual(
                (opt.live_backend, opt.reid_policy, opt.reid_batch, opt.reid_per_view),
                ("cpu", "events", 2, 2),
            )
            self.assertEqual(opt.forklift_anchor_weight, 0.75)
        for flags in (
            ["--sessions", "4"],
            ["--cameras", "F00"],
            ["--no-compact-pose"],
            ["--cloud-tracker"],
        ):
            opt = options("--cloud-pose", *flags)
            self.assertFalse(opt.high_quality_uplink or opt.async_fusion)
            self.assertEqual((opt.pose_window, opt.pose_wait_ms), (10, 3000))
        opt = options(
            "--cloud-pose",
            "--no-high-quality-uplink",
            "--pose-wait-ms",
            "0",
            "--inference-cap",
            "9",
        )
        self.assertFalse(opt.high_quality_uplink)
        self.assertEqual((opt.pose_wait_ms, opt.inference_cap), (0, 9))

    def test_opt_in_and_limits(self):
        self.assertTrue(options(*WINDOW).async_fusion)
        args = (*WINDOW, "--async-fusion")
        self.assertEqual(options(*args).fusion_max_age_ms, 333)
        self.assertEqual(options(*args).pose_wait_ms, 750)
        self.assertEqual(options("--cloud-pose", "--pose-window", "0").pose_wait_ms, 0)
        for age in (167, 1000):
            opts = options(*args, "--fusion-max-age-ms", str(age))
            self.assertEqual(opts.fusion_max_age_ms, age)
        for invalid in (
            ("--async-fusion", "--pose-window", "5"),
            ("--async-fusion", "--cloud-pose", "--pose-window", "10"),
            (*args, "--pose-grace-ms", "0"),
            (*WINDOW, "--no-async-fusion", "--fusion-max-age-ms", "200"),
            (*args, "--fusion-max-age-ms", "166"),
            (*args, "--fusion-max-age-ms", "1001"),
        ):
            with self.subTest(args=invalid), self.assertRaises(SystemExit):
                options(*invalid)

    def test_fresh_replies_match_fixed_windows(self):
        replies = [reply(i, "F00", "F01") for i in (0, 4, 5, 7, 10, 11)]
        fixed, delayed = lane(*replies), lane(*replies)
        fusion = AsyncFusion(max_age_ms=333)
        for end in (5, 10, 15, 20):
            self.assertEqual(
                fusion.take([delayed], end, 5), pose_window([fixed], end, 5)
            )
            self.assertEqual(fixed.results, delayed.results)

    def test_late_once_no_rewind_and_no_future_leakage(self):
        fusion = AsyncFusion(max_age_ms=500)
        a = lane(reply(4, "F00"), reply(8, "F00"), reply(10, "F00"))
        b = lane()
        self.assertEqual(fusion.take([a, b], 5, 5), reply(4, "F00"))
        b.results.extend([reply(1, "F01"), reply(3, "F01")])
        index, views = fusion.take([a, b], 10, 5)
        self.assertEqual(index, 8)
        self.assertEqual({k: v[0] for k, v in views.items()}, {"F00": 8, "F01": 3})
        self.assertEqual(fusion.stats["late_views"], 1)
        # A repeated result is within the age limit but cannot count twice.
        b.results.append(reply(3, "F01"))
        self.assertEqual(fusion.take([a, b], 15, 5), reply(10, "F00"))
        self.assertEqual(fusion.stats["accepted_views"], 4)
        self.assertEqual(fusion.stats["duplicate_views"], 1)
        self.assertEqual(fusion.stats["superseded_views"], 1)
        self.assertIsNone(fusion.take([a, b], 20, 5))

    def test_late_only_pending_until_fresh_anchor_or_expiration(self):
        for age, expected in ((333, {"F00"}), (500, {"F00", "F01"})):
            fusion = AsyncFusion(max_age_ms=age)
            a, b = lane(reply(12, "F00")), lane(reply(4, "F01"))
            self.assertIsNone(fusion.take([a, b], 10, 5))
            index, views = fusion.take([a, b], 15, 5)
            self.assertEqual(index, 12)
            self.assertEqual(set(views), expected)

    def test_age_at_window_end(self):
        # The age at frame 14 is 300 ms for frame 5 and 333.33 ms for 4.
        fusion = AsyncFusion(max_age_ms=333)
        lanes = [
            lane(reply(i, name)) for i, name in [(4, "F00"), (5, "F01"), (12, "F02")]
        ]
        index, views = fusion.take(lanes, 15, 5)
        self.assertEqual(index, 12)
        self.assertEqual({k: v[0] for k, v in views.items()}, {"F01": 5, "F02": 12})

    def test_full_final_window_survives_long_pose_wait(self):
        for wait in (800, 2000, 3000, 10000):
            opts = options(
                *WINDOW,
                "--async-fusion",
                "--seconds",
                "12",
                "--pose-wait-ms",
                str(wait),
            )
            sender = lane(*(reply(i, "F00") for i in range(4, 355, 5)))
            sender.last = 355
            emitted = []

            def update(index, *unused):
                emitted.append(index)
                if index == 354:
                    # The last reply arrives during drain, after publication ends.
                    sender.results.append(reply(359, "F00"))
                    sender.last = 360

            worker = SimpleNamespace(
                opts=opts, rows=emitted, update=update, skipped_windows=0
            )
            clock = iter(wait / 1000 + n / 6 + 0.01 for n in range(1, 73))
            with (
                self.subTest(wait=wait),
                patch("live.time", SimpleNamespace(monotonic=lambda: next(clock))),
                ThreadPoolExecutor(1) as pool,
            ):
                asyncio.run(_fuse(worker, pool, [sender], 0))
            self.assertEqual(emitted, list(range(4, 360, 5)))

    def test_stalled_async_loop_discards_backlog_and_recovers(self):
        opts = options(*WINDOW, "--async-fusion", "--seconds", "2")
        sender = lane(*(reply(i, "F00") for i in range(4, 60, 5)))
        emitted = []

        def update(index, items, epoch, fallback, render):
            emitted.append((index, render))

        worker = SimpleNamespace(
            opts=opts, rows=emitted, update=update, skipped_windows=0
        )
        wait = opts.pose_wait_ms / 1000
        clock = iter([wait + 1.01, wait + 1.02, wait + 2.3])
        with (
            patch("live.time", SimpleNamespace(monotonic=lambda: next(clock))),
            ThreadPoolExecutor(1) as pool,
        ):
            asyncio.run(_fuse(worker, pool, [sender], 0))
        self.assertEqual(worker.skipped_windows, 4)
        self.assertEqual(emitted, [(24, False), (29, True)])
        self.assertEqual(worker.async_stats["accepted_views"], 2)

    def test_loop_with_nonzero_start_and_one_late_reply(self):
        for extra, expected in ((["--no-async-fusion"], {"F00"}), ([], {"F00", "F01"})):
            opts = options(*WINDOW, "--start", "1", "--seconds", "1", *extra)
            a, b = lane(reply(4, "F00"), reply(9, "F00")), lane()
            emitted = []

            def update(index, items, *unused):
                emitted.append((index, set(items)))
                if len(emitted) == 1:
                    b.results.append(reply(3, "F01"))

            worker = SimpleNamespace(
                opts=opts, rows=emitted, update=update, skipped_windows=0
            )
            # Advance just past each fixed deadline, then past the drain.
            wait = opts.pose_wait_ms / 1000
            clock = iter([wait + 0.01 + n / 6 for n in range(1, 7)] + [wait + 1.3])
            with (
                patch("live.time", SimpleNamespace(monotonic=lambda: next(clock))),
                ThreadPoolExecutor(1) as pool,
            ):
                asyncio.run(_fuse(worker, pool, [a, b], 0))
            self.assertEqual(emitted, [(34, {"F00"}), (39, expected)])


class AsyncTrackTests(unittest.TestCase):
    def test_hold_expires_without_track_feedback_or_a_new_id(self):
        for vehicle in (False, True):
            tracker = LiveTracker(rig())
            for frame in (0, 5, 10, 15):
                t = frame / RATE
                group = hits(t, vehicle)
                for hit in group:
                    hit.source_time = t
                measured = tracker.update(group, t)
                visible = bridge_tracks(tracker, measured, t, 333)
                self.assertEqual(len(visible), len(measured))
            (before,) = visible
            self.assertFalse(before.inferred)
            (path,) = tracker.paths[int(vehicle)]
            length = len(path.history)
            t = 20 / RATE
            (held,) = bridge_tracks(tracker, tracker.update([], t), t, 333)
            self.assertEqual(held.identity, before.identity)
            self.assertTrue(held.inferred)
            self.assertGreater(held.xy[0], before.xy[0])
            self.assertFalse(before.inferred)
            t = 25 / RATE
            self.assertEqual(bridge_tracks(tracker, tracker.update([], t), t, 333), [])
            self.assertEqual(path.last_seen, 15 / RATE)
            self.assertEqual(len(path.history), length)
            (back,) = tracker.update(hits(1, vehicle), 1)
            self.assertEqual(back.identity, before.identity)
            self.assertFalse(back.inferred)

    def test_delayed_measurement_of_moving_target(self):
        for vehicle in (False, True):
            tracker = LiveTracker(rig())
            for frame in range(0, 20, 5):
                tracker.update(hits(frame / RATE, vehicle), frame / RATE)
            delayed = hits(0.4, vehicle)
            for hit in delayed:
                hit.source_time = 0.4
            t = 20 / RATE
            align_delayed(tracker, delayed, t)
            (track,) = tracker.update(delayed, t)
            self.assertEqual(track.identity, 1)
            self.assertGreater(track.xy[0], 0.5)
            self.assertLessEqual(track.xy[0], t + 0.01)
            self.assertAlmostEqual(delayed[0].xy[0], 0.4)

    def test_no_velocity_borrowed_between_nearby_people(self):
        tracker = LiveTracker(rig())
        for frame in (0, 5, 10, 15):
            t = frame / RATE
            tracker.update(hits(-1.1 + t) + hits(1.1 - t), t)
        # At capture time the target is equally close to the two trajectories.
        ambiguous = hits(0.0)
        for hit in ambiguous:
            hit.source_time = 0.5
        align_delayed(tracker, ambiguous, 0.7)
        self.assertFalse(any(hasattr(h, "motion_offset") for h in ambiguous))

    def test_hold_age_is_based_on_capture_time(self):
        tracker = LiveTracker(rig())
        tracker.update(hits(0), 0)
        late = hits(0)
        for hit in late:
            hit.source_time = 0.1
        tracker.update(late, 0.3)
        self.assertTrue(bridge_tracks(tracker, [], 0.4, 333))
        self.assertFalse(bridge_tracks(tracker, [], 0.5, 333))

    def test_no_reembedding_or_double_count_on_hold(self):
        opts = options(
            *WINDOW,
            "--async-fusion",
            "--live-backend",
            "cpu",
            "--start",
            "1",
            "--seconds",
            "2",
            "--reid-policy",
            "events",
        )
        with (
            patch("live.LiveView"),
            patch("live.LabDetector") as factory,
            tempfile.TemporaryDirectory() as root,
        ):
            detector = factory.return_value
            detector.contact = None
            detector.reid.accelerated = None
            detector.reid.get_providers.return_value = ["CPUExecutionProvider"]
            worker = Fusion(opts, rig(), ["F00", "F01"], Path(root))
            worker.detect = lambda args: args[-1]
            try:
                for frame in (4, 9):
                    group = hits(0.0)
                    items = {h.camera: (frame, None, [h]) for h in group}
                    worker.update(frame + RATE, items, time.monotonic(), [], False)
                (measured,) = worker.rows[-1]["tracks"]
                self.assertEqual(group[0].source_time, (9 + RATE) / RATE)
                worker.update(
                    14 + RATE, {"F01": (14, None, [])}, time.monotonic(), [], False
                )
                (held,) = worker.rows[-1]["tracks"]
                self.assertEqual(worker.rows[-1]["source_frames"], {"F01": 14 + RATE})
                self.assertEqual(measured["id"], held["id"])
                self.assertTrue(held["inferred"])
                self.assertEqual(worker.reid_embeddings, 1)
                self.assertEqual(worker.reid_batches, 1)
                self.assertEqual(worker.rows[-1]["bridged_ids"], [measured["id"]])
                forecast = FloorForecast()
                for row in worker.rows:
                    forecast.observe(row)
                (predicted,) = forecast.at(1.5)
                self.assertEqual(predicted["source_frame"], 9 + RATE)
                self.assertEqual(forecast.at(2.9), [])
            finally:
                worker.close()
