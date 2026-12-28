"""Local publisher checks must never create a metered job."""

import asyncio
import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import demo
import live


class PublisherChecks(unittest.TestCase):
    @patch.dict("os.environ", {"ROBOFLOW_API_KEY": "test-only"})
    def test_live_worker_stabilization_defaults_and_opt_out(self):
        for mode in ([], ["--cloud-pose", "--model-id", "test/1"]):
            for flags, active in (
                ([], True),
                (["--stabilize-people"], True),
                (["--no-stabilize-people"], False),
            ):
                with (
                    self.subTest(mode=mode, flags=flags),
                    patch.object(sys, "argv", ["warehouse", *mode, *flags]),
                ):
                    self.assertIs(demo.arguments().stabilize_people, active)

    @patch.dict("os.environ", {"ROBOFLOW_API_KEY": "test", "POSE_MODEL_ID": "pose/1"})
    def test_configured_default_and_explicit_model_selection(self):
        with patch.object(sys, "argv", ["warehouse"]):
            opts = demo.arguments()
            self.assertEqual(opts.model_id, "pose/1")
            self.assertTrue(
                opts.cloud_pose and opts.compact_pose and opts.high_quality_uplink
            )
            self.assertEqual((opts.live_backend, opts.pose_wait_ms), ("cpu", 750))
        for flags in (
            ["--deploy"],
            ["--example"],
            ["--model-id", "boxes/1"],
            ["--prepare-only"],
            ["--detector", "hybrid"],
        ):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["warehouse", *flags]),
            ):
                opts = demo.arguments()
                self.assertFalse(opts.cloud_pose)
                self.assertNotEqual(opts.model_id, "pose/1")

    def test_no_credentials_model_or_calibration(self):
        with (
            TemporaryDirectory() as root,
            patch.object(live, "RUN", Path(root)),
            patch.object(
                sys, "argv", ["warehouse", "--publisher-check", "--cloud-pose"]
            ),
            patch.dict("os.environ", {"ROBOFLOW_API_KEY": ""}),
            patch("demo.fetch") as fetch,
            patch("live.Recording"),
            patch("live.Cloud") as cloud,
            patch("live.provision") as provision,
            patch("live.check_publishers") as check,
        ):
            demo.main()
            fetch.assert_called_once_with()
            check.assert_awaited_once()
            senders, seconds = check.await_args.args
            self.assertEqual(seconds, 10)
            self.assertEqual(len(senders), 4)
            self.assertEqual([len(s.names) for s in senders], [10, 10, 8, 8])
            self.assertEqual(
                [len(lane.names) for s in senders for lane in s.lanes],
                [5] * 4 + [4] * 4,
            )
            cloud.assert_not_called()
            provision.assert_not_called()

    def test_one_and_two_camera_job_coordinates(self):
        from streams import ROW_TILE, row_specification
        from test_cloudpose import detection
        import numpy as np

        for jobs in (18, 36):
            with (
                TemporaryDirectory() as root,
                patch.object(live, "RUN", Path(root)),
                patch.object(
                    sys,
                    "argv",
                    [
                        "warehouse",
                        "--publisher-check",
                        "--cloud-pose",
                        "--sessions",
                        str(jobs),
                    ],
                ),
                patch("demo.fetch"),
                patch("live.Recording"),
                patch("live.Cloud") as cloud,
                patch("live.check_publishers") as check,
            ):
                demo.main()
                cloud.assert_not_called()
                publishers, _ = check.await_args.args
                self.assertEqual(len(publishers), 4)
                self.assertEqual([len(s.names) for s in publishers], [10, 10, 8, 8])
                self.assertEqual(sum(len(s.lanes) for s in publishers), jobs)
                names = []
                for pub in publishers:
                    for lane in pub.lanes:
                        names.extend(lane.names)
                        count = len(lane.names)
                        self.assertEqual(count, 36 // jobs)
                        spec = row_specification(
                            "model", lane.row_index, count, lane.column
                        )
                        crop = next(s for s in spec["steps"] if s["name"] == "row")
                        tiles = []
                        for name in lane.names:
                            y, x = divmod(pub.names.index(name), pub.grid)
                            u, v = (x + 0.5) * ROW_TILE, (y + 0.5) * ROW_TILE
                            self.assertEqual(u, crop["x_center"])
                            self.assertLess(
                                abs(v - crop["y_center"]), crop["height"] / 2
                            )
                            tiles.append(
                                dict(
                                    image=dict(
                                        width=pub.grid * ROW_TILE, height=2 * ROW_TILE
                                    ),
                                    predictions=[detection(True, u, v)],
                                )
                            )
                        groups = lane.unpack(tiles)
                        for name in lane.names:
                            np.testing.assert_allclose(groups[name][0][1], [512, 512])
                self.assertEqual(sorted(names), [f"F{i:02}" for i in range(36)])

    def test_no_live_camera_or_deployment(self):
        for args in (["--site", "example.json"], ["--deploy"], ["--example"]):
            with (
                patch.object(sys, "argv", ["warehouse", "--publisher-check", *args]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                demo.arguments()

    def test_paired_sender_counts_only_timed_frames(self):
        sender = live.Sender({"F01": None, "F02": None}, 1, paired=True)

        async def receive():
            if sender.epoch is None:
                return
            sender.next += 1
            for lane in sender.lanes:
                lane.sent += 1
                lane.recent[sender.next] = object()

        sender.recv = receive
        with redirect_stdout(io.StringIO()) as output:
            asyncio.run(live.check_publishers([sender], 1))
        self.assertIn("30.00", output.getvalue())
        self.assertTrue(all(not lane.recent for lane in sender.lanes))
        sender.lanes[0].sent = 16
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            asyncio.run(live.check_publishers([sender], 1))
