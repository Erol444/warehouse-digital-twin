"""Exercise the opt-in client trace without a cloud account or a viewer."""

import asyncio
import itertools
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from labtrack.test_tracker import rig
from live import Fusion, _fuse
from test_async_fusion import WINDOW, lane, options, reply


class FusionTimingTests(unittest.TestCase):
    def play(self, enabled, *frames):
        opts = options(
            *WINDOW,
            "--async-fusion",
            "--pose-wait-ms",
            "3000",
            "--live-backend",
            "cpu",
            "--seconds",
            "1",
            "--start",
            "1",
            "--no-viewer",
        )
        sender = lane(*(reply(i, "F00") for i in frames))
        # Wake up at the sixth window, four seconds after the publishing epoch.
        clock = itertools.count(104.01, 0.00001)
        with (
            tempfile.TemporaryDirectory() as tmp,
            ThreadPoolExecutor(1) as pool,
            patch.dict("os.environ", WAREHOUSE_TRACE="1" if enabled else "0"),
            patch("live.time", SimpleNamespace(monotonic=clock.__next__)),
            patch("live.LiveView"),
            patch("live._jpeg", return_value=b""),
            patch("live.LabDetector") as factory,
        ):
            detector = factory.return_value
            detector.contact = detector.reid.accelerated = None
            detector.reid.get_providers.return_value = ["CPUExecutionProvider"]
            worker = Fusion(opts, rig(), ["F00"], Path(tmp))
            worker.detect = lambda args: []
            try:
                asyncio.run(_fuse(worker, pool, [sender], 100))
            finally:
                worker.close()
            path = Path(tmp) / "fusion-trace.json"
            if not enabled:
                self.assertFalse(path.exists())
                return worker.rows, []
            trace = json.loads(path.read_text())
            for values in trace["rows"]:
                self.assertTrue(
                    all(v is None or type(v) in (int, float) for v in values)
                )
            return worker.rows, [
                dict(zip(trace["columns"], row, strict=True)) for row in trace["rows"]
            ]

    def test_worker_and_display_use_publisher_clock(self):
        emitted, rows = self.play(True, 24, 29)
        self.assertEqual([r["end"] for r in rows], [5, 10, 15, 20, 25, 30])
        self.assertTrue(all(r["select_s"] is None for r in rows[:4]))
        # Catch-up skips one render, without suppressing the tracker output.
        self.assertIsNone(rows[4]["display_start_s"])
        self.assertIsNone(rows[4]["display_end_s"])
        self.assertEqual([row["frame"] for row in emitted], [54, 59])
        for trace, output in zip(rows[4:], emitted, strict=True):
            self.assertEqual(trace["frame"], output["frame"])
            self.assertEqual(trace["views"], 1)
            self.assertEqual(round(trace["emitted_s"], 4), output["wall_seconds"])
            times = [
                trace[key]
                for key in (
                    "select_s",
                    "submit_s",
                    "begin_s",
                    "detected_s",
                    "reid_start_s",
                    "reid_end_s",
                    "tracked_s",
                    "emitted_s",
                    "logged_s",
                )
            ]
            self.assertEqual(times, sorted(times))
            self.assertTrue(4.0 < min(times) <= max(times) < 4.1)
        last = rows[-1]
        self.assertLess(last["tracked_s"], last["display_start_s"])
        self.assertLess(last["display_start_s"], last["display_end_s"])

    def test_empty_window_and_disabled_trace(self):
        emitted, trace = self.play(True, 29)
        self.assertIsNotNone(trace[4]["select_s"])
        self.assertIsNone(trace[4]["frame"])
        self.assertIsNone(trace[4]["submit_s"])
        self.assertEqual(trace[4]["views"], 0)
        baseline, _ = self.play(False, 29)
        for row in emitted + baseline:
            row.pop("wall_seconds")
        self.assertEqual(emitted, baseline)
