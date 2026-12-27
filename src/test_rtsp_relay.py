"""Verify registered source routing and cleanup without connecting to the cloud."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import rtsp_relay as relay
import streams


def publishers(jobs):
    cameras = iter(f"F{i:02d}" for i in range(36))
    result = []
    for width in (10, 10, 8, 8) if jobs == 18 else (9, 9, 9, 9):
        sender = streams.Sender(
            {next(cameras): None for _ in range(width)}, 2, paired=True, cloud_pose=True
        )
        sender.split_columns(36 // jobs, 2)
        result.append(sender)
    return result


class ConnectorTests(unittest.IsolatedAsyncioTestCase):
    def test_reuses_private_identity_and_disables_discovery(self):
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "connector"
            slug = relay.identity(data)
            self.assertEqual(slug, relay.identity(data))
            args = relay.connector_args(
                "rfv-connector", data, slug, ["cam"], ["rtsp://127.0.0.1:1234/grid"]
            )
            for flag in (
                "--no-ui",
                "--no-browser",
                "--no-thumbnails",
                "--net-discovery=false",
            ):
                self.assertIn(flag, args)
            self.assertEqual(args[-2:], ["--rtsp", "cam=rtsp://127.0.0.1:1234/grid"])
            self.assertNotIn("--api-key", args)
            with self.assertRaises(ValueError):
                relay.connector_args(
                    "connector", data, slug, ["cam"], ["rtsp://camera:1234/grid"]
                )

    async def test_identify_preserves_order_and_rejects_duplicates(self):
        sources = [
            dict(name="B", status="connected", id="cam/b"),
            dict(name="A", status="offline", id="old"),
            dict(name="A", status="online", id="new"),
        ]
        api = Mock()
        api.call.return_value = dict(sources=sources)
        self.assertEqual(await relay.identify(api, ["A", "B"]), ["new", "cam%2Fb"])
        sources.append(dict(name="B", status="ready", id="other"))
        with self.assertRaisesRegex(RuntimeError, "Duplicate"):
            await relay.identify(api, ["A", "B"])

    async def test_small_tracked_preview_requires_connector_before_billing(self):
        api = Mock()
        sender = streams.Sender({"F00": None}, 1, cloud_pose=True)
        sender.cloud_tracker = True
        sender.tracker_connector = True
        with (
            patch("rtsp_relay.shutil.which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "rfv-connector"),
        ):
            await streams.run_streams(api, "demo", [sender], AsyncMock())
        api.source.assert_not_called()
        api.job.assert_not_called()

    async def test_missing_binary_bills_nothing(self):
        api = Mock()
        with (
            patch("rtsp_relay.shutil.which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "rfv-connector"),
        ):
            await streams.run_streams(api, "demo", publishers(36), AsyncMock())
        api.job.assert_not_called()
        api.source.assert_not_called()

    async def test_registered_previews_use_the_correct_source_and_stop_before_connector(
        self,
    ):
        for count in (18, 36):
            senders = publishers(count)
            api = Mock()
            opened = []
            closed = []

            @asynccontextmanager
            async def registered(client, group):
                self.assertIs(api, client)
                self.assertEqual(group, senders)
                try:
                    yield ["a", "b", "c", "d"]
                finally:
                    closed.append("connector")

            @contextmanager
            def job(sid, spec, fps, size):
                self.assertEqual((fps, size), (30, "s"))
                self.assertIn("keypoint_detection_model", spec["steps"][-1]["type"])
                opened.append(sid)
                try:
                    yield sid
                finally:
                    closed.append(sid)

            async def listen(client, sid, lane):
                self.assertIn(lane, senders["abcd".index(sid)].lanes)
                lane.ready.set()
                await asyncio.Future()

            api.job = job
            consumer = AsyncMock()
            with (
                patch("rtsp_relay.registered_sources", registered),
                patch("streams.subscribe", listen),
                patch("streams.renew") as renew,
            ):
                await asyncio.wait_for(
                    streams.run_streams(api, "demo", senders, consumer), 4
                )
            renew.assert_not_called()
            api.source.assert_not_called()
            consumer.assert_awaited_once()
            self.assertEqual(len(opened), count)
            self.assertEqual(closed[-1], "connector")
            self.assertCountEqual(closed[:-1], opened)

    async def test_cancel_during_startup_stops_all_processes(self):
        opened = asyncio.Event()
        done = []

        @contextmanager
        def server(names, env):
            self.assertNotIn("ROBOFLOW_API_KEY", env)
            try:
                yield [f"rtsp://127.0.0.1:1234/{name}" for name in names]
            finally:
                done.append("relay")

        @contextmanager
        def process(args, env):
            self.assertEqual(env["ROBOFLOW_API_KEY"], "example-key")
            self.assertNotIn("example-key", args)
            try:
                yield Mock(poll=lambda: None)
            finally:
                done.append("connector")

        async def identify(*args):
            opened.set()
            await asyncio.Future()

        async def pump(*args):
            try:
                await asyncio.Future()
            finally:
                done.append("pump")

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(relay, "RUN", Path(root)),
            patch.dict(os.environ, ROBOFLOW_API_KEY="example-key"),
            patch.object(relay, "required_binary", return_value="connector"),
            patch.object(relay, "relay", server),
            patch.object(relay, "process", process),
            patch.object(relay, "identify", identify),
            patch.object(relay, "pump", pump),
        ):
            api = Mock()
            task = asyncio.create_task(
                streams.run_streams(api, "demo", publishers(18), AsyncMock())
            )
            await asyncio.wait_for(opened.wait(), 3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        api.job.assert_not_called()
        self.assertEqual(done.count("pump"), 4)
        self.assertEqual(done.count("connector"), 1)
        self.assertEqual(done[-1], "relay")
