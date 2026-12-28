"""No real transport, credentials or models required."""

import json
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from wiretrace import Trace
from live import pose_release
from test_async_fusion import options, WINDOW


class WireTests(unittest.TestCase):
    def test_end_marker_tcp_ack_and_wrap(self):
        t = Trace([["F00"]])
        w = SimpleNamespace(
            transport=SimpleNamespace(get_write_buffer_size=lambda: 0),
            get_extra_info=lambda _: None,
        )

        def packet(stamp):
            return struct.pack("!BBHII", 128, 227, 0, stamp, 1)

        t.frame(0, None, None, 0, None, 0, 20)
        t.sent(packet(0xFFFFFFFF), w)
        t.frame(2000, 0, 4, 4.01, 4.02, 4.03, 20)
        with patch("wiretrace.time.monotonic", return_value=4.04):
            t.sent(packet(1999), w)
        self.assertAlmostEqual(t.frames[0][5], 0.04)
        with patch("wiretrace.tcp_info", side_effect=[(1, 21, 0), (0, 20, 0)]):
            t.sample(w, 4.05)
            self.assertIsNone(t.frames[0][7])
            t.sample(w, 4.075)
        self.assertAlmostEqual(t.frames[0][7], 0.075)
        t.sent(packet(1999), w)
        self.assertFalse(t.pending)

    def test_result_clock_and_redaction(self):
        t = Trace([["F00"]])
        t.epoch = 10
        raw = {
            "seq": 5,
            "result": {
                "timestamp": "2026-01-01T00:00:00.000Z",
                "latencyMs": 150,
                "secret": "not-public",
                "outputs": {
                    "clock": {"predictions": [{"data": "00000012"}]},
                    "photos": ["not-public"],
                },
            },
        }
        t.result(0, raw, 10.5, 10.6, 5)
        tab = t.export()
        self.assertNotIn("not-public", json.dumps(tab))
        self.assertEqual(tab["results"]["rows"][0][1], 11)
        self.assertEqual(tab["results"]["rows"][0][9], 1767225600)
        self.assertEqual(len(tab["results"]["rows"][0]), len(tab["results"]["columns"]))

    def test_default_only_for_async_windows(self):
        args = (*WINDOW, "--async-fusion")
        self.assertTrue(options(*args).release_when_ready)
        self.assertFalse(options(*args, "--no-release-when-ready").release_when_ready)
        self.assertEqual(options(*args).pose_wait_ms, 750)
        self.assertFalse(options(*WINDOW, "--no-async-fusion").release_when_ready)
        self.assertFalse(options().release_when_ready)

    def test_release_does_not_preempt_stragglers(self):
        lanes = [SimpleNamespace(last=5), SimpleNamespace(last=4)]

        def ready(now, enabled=True):
            return pose_release(
                lanes, 5, 5, now, 3000, None, None, release_when_ready=enabled
            )[0]

        self.assertFalse(ready(1))
        self.assertTrue(ready(3.2))
        lanes[1].last = 6
        self.assertFalse(ready(0.1))
        self.assertFalse(ready(0.2, False))
        self.assertTrue(ready(0.2))
        self.assertTrue(
            options(
                *WINDOW, "--async-fusion", "--release-when-ready"
            ).release_when_ready
        )
        with self.assertRaises(SystemExit):
            options(*WINDOW, "--no-async-fusion", "--release-when-ready")
