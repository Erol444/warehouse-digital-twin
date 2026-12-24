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
            self.assertEqual([len(s.names) for s in senders], [9] * 4)
            self.assertEqual(
                [len(lane.names) for s in senders for lane in s.lanes], [5, 4] * 4
            )
            cloud.assert_not_called()
            provision.assert_not_called()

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
