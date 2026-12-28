"""Offline tests of metered-job lifetimes. Never start a real workflow."""

import asyncio
from contextlib import asynccontextmanager, contextmanager, redirect_stderr
import io
import os
import socket
import sys
import time
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

import bounded_stream as bounded
from cloud import Cloud
import demo
import streams
from test_rtsp_relay import publishers


class BoundedTests(unittest.TestCase):
    def test_opt_in_only_for_short_registered_runs(self):
        args = ["warehouse", "--model-id", "demo/1", "--cloud-pose", "--sessions"]
        with patch.dict(os.environ, ROBOFLOW_API_KEY="unused"):
            with patch.object(sys, "argv", args + ["18"]):
                self.assertFalse(demo.arguments().bounded_stream)
            for count in ("18", "36"):
                with patch.object(sys, "argv", args + [count, "--bounded-stream"]):
                    self.assertTrue(demo.arguments().bounded_stream)
            for extra in (
                ["8"],
                ["18", "--seconds", "121"],
                ["36", "--publisher-check"],
            ):
                with (
                    patch.object(sys, "argv", args + extra + ["--bounded-stream"]),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    demo.arguments()

    def test_job_scope_and_immediate_cleanup(self):
        api = Cloud.__new__(Cloud)
        api.call = Mock(return_value={"job": {"id": "job-1"}})
        api.stop = Mock()
        guard = Mock()
        with self.assertRaises(KeyboardInterrupt):
            with api.job("source", {"steps": []}, guard=guard):
                guard.send.assert_called_once_with("add", "job-1")
                raise KeyboardInterrupt
        payload = api.call.call_args.args[2]
        self.assertEqual(payload["purpose"], "deployment")
        self.assertEqual(payload["recoveryPolicy"], "none")
        api.stop.assert_called_once_with("/video-jobs/v1/job-1/cancel")
        guard.send.assert_called_with("remove", "job-1")
        with api.job("source", {"steps": []}):
            self.assertEqual(api.call.call_args.args[2]["purpose"], "preview")

    def test_no_guard_no_deployment(self):
        api = Cloud.__new__(Cloud)
        api.call = Mock()
        guard = Mock()
        guard.check.side_effect = RuntimeError("watchdog failed")
        with self.assertRaises(RuntimeError):
            with api.job("source", {"steps": []}, guard=guard):
                self.fail()
        api.call.assert_not_called()

    def test_parent_stop_failure_leaves_watchdog_armed(self):
        api = Cloud.__new__(Cloud)
        api.call = Mock(return_value={"job": {"id": "job-1"}})
        api.stop = Mock(side_effect=RuntimeError("offline"))
        guard = Mock()
        with self.assertRaises(RuntimeError):
            with api.job("source", {"steps": []}, guard=guard):
                pass
        guard.send.assert_called_once_with("add", "job-1")

    def test_parent_exit_deadline_and_stalled_publisher(self):
        for reason in ("exit", "deadline", "stall"):
            parent, child = socket.socketpair()
            with parent, child, patch.object(bounded, "STALL", 0.1):
                parent.sendall(
                    b'["add", "closed"]\n["add", "own/id"]\n["remove", "closed"]\n'
                )
                if reason == "exit":
                    parent.shutdown(socket.SHUT_WR)
                elif reason == "deadline":
                    parent.sendall(b'["deadline", 0]\n')
                jobs = bounded.pending(child, time.monotonic() + 1)
                self.assertEqual(jobs, {"own/id"})
            with patch("cloud.Cloud") as factory:
                bounded.cancel_remaining(jobs)
                self.assertEqual(
                    factory.return_value.mock_calls,
                    [call.stop("/video-jobs/v1/own%2Fid/cancel")],
                )

    def test_watchdog_exits_without_cloud_when_every_job_closed(self):
        with patch.dict(os.environ, {}, clear=True), bounded.watchdog(2) as guard:
            guard.send("add", "local-test")
            guard.measuring(time.monotonic())
            self.assertLessEqual(guard.deadline - time.monotonic(), 8)
            guard.send("remove", "local-test")
        self.assertEqual(guard.proc.returncode, 0)


class RegisteredTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_recent_tags_count(self):
        lane = publishers(18)[0].lanes[0]
        self.assertFalse(streams.fresh_tag(lane, 100))
        lane.ready.set()
        lane.last_tag_at = 88
        self.assertFalse(streams.fresh_tag(lane, 100))
        lane.last_tag_at = 89
        self.assertTrue(streams.fresh_tag(lane, 100))

    async def test_replaces_only_during_warmup_and_cancels_before_replacement(self):
        for epoch, count in ((None, 5), (1, 1)):
            api = Mock()
            events = []

            @contextmanager
            def job(*args, **kwargs):
                events.append("open")
                try:
                    yield "id"
                finally:
                    events.append("close")

            api.job = job
            lane = publishers(18)[0].lanes[0]
            lane.epoch = epoch
            with (
                patch("streams.subscribe", side_effect=RuntimeError("workflow ended")),
                patch("streams.asyncio.sleep", new_callable=AsyncMock),
                self.assertRaisesRegex(RuntimeError, "workflow ended"),
            ):
                await streams.bounded_lane(
                    api, "source", {}, lane, "s", asyncio.Semaphore(1), Mock()
                )
            self.assertEqual(events, ["open", "close"] * count)
            self.assertEqual(lane.replacements, count - 1)
            self.assertFalse(lane.ready.is_set())

    async def test_registered_startup_budget(self):
        @asynccontextmanager
        async def registered(*args):
            yield ["a", "b", "c", "d"]

        for seconds, startup in ((None, 460), (120, 1350)):
            with (
                patch("rtsp_relay.registered_sources", registered),
                patch("bounded_stream.watchdog") as watchdog,
                patch("streams._run_jobs", new_callable=AsyncMock) as run,
            ):
                await streams.run_streams(
                    Mock(), "demo", publishers(18), AsyncMock(), bounded_seconds=seconds
                )
                self.assertEqual(run.await_args.args[-2], startup)
                if seconds is None:
                    watchdog.assert_not_called()
                else:
                    watchdog.assert_called_once_with(seconds)

    async def test_measurement_starts_after_warmup_and_guard_wraps_jobs(self):
        @asynccontextmanager
        async def registered(*args):
            yield ["a", "b", "c", "d"]

        async def subscribe(api, path, lane, *, poll):
            self.assertEqual(poll, 4)
            lane.last_tag_at = time.monotonic()
            lane.ready.set()
            await asyncio.Future()

        api = Mock()
        open_jobs = []

        @contextmanager
        def job(sid, spec, fps, size, guard):
            open_jobs.append(guard)
            try:
                yield "job"
            finally:
                open_jobs.pop()

        api.job = job

        async def consume(lanes, epoch):
            self.assertEqual(open_jobs, [guard] * 18)
            guard.measuring.assert_called_once_with(epoch, 10)

        with (
            patch("rtsp_relay.registered_sources", registered),
            patch("streams.subscribe", subscribe),
            patch("bounded_stream.watchdog") as watchdog,
        ):
            guard = watchdog.return_value.__enter__.return_value
            guard.seconds = 2
            guard.keep_alive = lambda: asyncio.sleep(10)
            senders = publishers(18)
            for sender in senders:
                for lane in sender.lanes:
                    lane.configure_pose_buffer(10000, 5)
            await streams.run_streams(api, "demo", senders, consume, bounded_seconds=2)
            self.assertFalse(open_jobs)
            watchdog.return_value.__exit__.assert_called_once()
