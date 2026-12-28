"""Exercise the streaming protocol and media paths without a Roboflow account."""

import asyncio
import json
import threading
import time
import unittest
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, Mock, patch

import av
import cv2 as cv
import numpy as np

import streams
from cloud import Cloud
from live import synchronized, fill_missing
from streams import RATE, SIDE, TILE, Sender, separate, specification


def prediction(x, y):
    return {
        "class": "forklift",
        "confidence": 0.8,
        "x": x,
        "y": y,
        "width": 56,
        "height": 112,
    }


def event(tag, boxes=()):
    return {
        "latencyMs": 14,
        "outputs": {
            "clock": {"predictions": [{"data": tag}]},
            "predictions": {"predictions": list(boxes)},
        },
    }


class StreamingTests(unittest.TestCase):
    def test_preview_contract_and_cleanup(self):
        api = Cloud.__new__(Cloud)
        api.call = Mock(
            side_effect=[
                {"sourceId": "input/a", "whipUrl": "test://whip"},
                {"job": {"id": "job/a", "processingPrice": {"creditsPerHour": 0.2}}},
                {},
                {},
            ]
        )
        spec = specification("test/1", 2)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with (
                api.source() as (sid, url),
                api.job(sid, spec, fps=RATE, size="m") as job,
            ):
                self.assertEqual(url, "test://whip")
                self.assertEqual(job, "/video-jobs/v1/job%2Fa")
                raise RuntimeError("interrupted")
        calls = [c.args for c in api.call.call_args_list]
        self.assertEqual(
            [c[1] for c in calls],
            [
                "/video-sources/v1/temporary",
                "/video-sources/v1/input%2Fa/jobs",
                "/video-jobs/v1/job%2Fa/cancel",
                "/video-sources/v1/input%2Fa/stop-session",
            ],
        )
        body = calls[1][2]
        self.assertEqual(body["workflowSpecification"], spec)
        self.assertEqual(body["mode"], "stream")
        self.assertEqual(body["purpose"], "preview")
        self.assertEqual(body["recoveryPolicy"], "none")
        self.assertEqual(body["processorSize"], "gpu-m-v1")
        self.assertEqual(body["maxFps"], 30)
        self.assertFalse(body.get("autoSize"))

    def test_explicit_cell_for_registered_benchmark(self):
        api = Cloud.__new__(Cloud)
        api.inference_cap = 15
        api.placement = {"src": "cell-1"}
        api.call = Mock(side_effect=[{"job": {"id": "job"}}, {}])
        with api.job("src", specification("test/1"), guard=Mock()):
            self.assertEqual(api.call.call_args.args[2]["cell"], "cell-1")
            self.assertEqual(api.call.call_args.args[2]["maxFps"], 15)

    def test_overpriced_job_is_cancelled(self):
        api = Cloud.__new__(Cloud)
        api.call = Mock(
            side_effect=[
                {"job": {"id": "job", "processingPrice": {"creditsPerHour": 0.4}}},
                {},
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "rate"):
            with api.job("test", specification("test/1")):
                self.fail("An expensive job must not reach the publisher")
        api.call.assert_called_with("POST", "/video-jobs/v1/job/cancel", {})

    def test_clock_crop_and_detection_branches(self):
        for grid in (1, 2, 3):
            spec = specification("test/1", grid)
            steps = {s["name"]: s for s in spec["steps"]}
            outputs = {s["name"]: s["selector"] for s in spec["outputs"]}
            self.assertEqual(steps["stamp"]["images"], "$inputs.image")
            self.assertEqual(steps["clock"]["images"], "$steps.stamp.crops")
            self.assertEqual(outputs["clock"], "$steps.clock.predictions")
            self.assertEqual(steps["detect"]["model_id"], "test/1")
            if grid == 1:
                self.assertEqual(steps["detect"]["image"], "$inputs.image")
                self.assertEqual(outputs["predictions"], "$steps.detect.predictions")
            else:
                self.assertEqual(steps["views"]["slice_width"], TILE)
                self.assertEqual(steps["views"]["slice_height"], TILE)
                self.assertEqual(steps["views"]["overlap_ratio_width"], 0)
                self.assertEqual(steps["views"]["overlap_ratio_height"], 0)
                self.assertEqual(steps["detect"]["image"], "$steps.views.slices")
                self.assertEqual(
                    steps["combine"]["predictions"], "$steps.detect.predictions"
                )
                self.assertEqual(outputs["predictions"], "$steps.combine.predictions")

    def test_h264_tile_order_tag_and_padding(self):
        for grid in (1, 2, 3):
            n = 1 if grid == 1 else grid * grid - 1
            sources = {
                f"F{i:02}": Mock(
                    read=Mock(return_value=np.full((64, 64, 3), 20 * (i + 1), np.uint8))
                )
                for i in range(n)
            }
            sender = Sender(sources, 2)
            packet, _ = sender.prepare(29, True, 90000)
            decoder = av.CodecContext.create("h264", "r")
            (frame,) = decoder.decode(packet)
            pixels = frame.to_ndarray(format="bgr24")
            side = SIDE if grid == 1 else TILE
            self.assertEqual(pixels.shape[:2], (side * grid, side * grid))
            crop = specification("test/1", grid)["steps"][0]
            qr = pixels[: crop["height"], : crop["width"]]
            self.assertEqual(cv.QRCodeDetector().detectAndDecode(qr)[0], "00000030")
            for i in range(grid * grid):
                y, x = divmod(i, grid)
                value = pixels[y * side + side // 2, x * side + side // 2].mean()
                self.assertAlmostEqual(value, 20 * (i + 1) if i < n else 0, delta=5)

    def test_dense_rectangular_publishers(self):
        for count, columns, side in [
            (10, 4, 384),
            (12, 4, 384),
            (13, 6, 320),
            (18, 6, 320),
        ]:
            with self.subTest(count=count):
                sources = {
                    f"F{i:02}": Mock(
                        read=Mock(
                            return_value=np.full((64, 64, 3), 12 * (i + 1), np.uint8)
                        )
                    )
                    for i in range(count)
                }
                sender = Sender(sources, 2)
                self.assertEqual(sender.grid, columns)
                packet, _ = sender.prepare(29, True, 90000)
                (frame,) = av.CodecContext.create("h264", "r").decode(packet)
                pixels = frame.to_ndarray(format="bgr24")
                self.assertEqual(pixels.shape[:2], (side * 3, side * columns))
                self.assertEqual(
                    cv.QRCodeDetector().detectAndDecode(pixels[:66, :66])[0], "00000030"
                )
                slicer = specification("test/1", columns)["steps"][2]
                self.assertEqual(
                    (slicer["slice_width"], slicer["slice_height"]), (side, side)
                )
                boxes = []
                for i in range(3 * columns):
                    row, col = divmod(i, columns)
                    x, y = col * side + side // 2, row * side + side // 2
                    self.assertAlmostEqual(
                        pixels[y, x].mean(), 12 * (i + 1) if i < count else 0, delta=5
                    )
                    boxes.append(prediction(x, y))
                groups = sender.unpack(
                    dict(
                        image=dict(width=side * columns, height=side * 3),
                        predictions=boxes,
                    )
                )
                self.assertEqual(set(groups), set(sources))
                for group in groups.values():
                    self.assertEqual(len(group), 1)
                    self.assertEqual((group[0]["x"], group[0]["y"]), (512, 512))
        with self.assertRaises(ValueError):
            Sender(dict.fromkeys(map(str, range(19))), 1)

    def test_split_detections_and_reject_resizing(self):
        groups = separate(
            {
                "predictions": [
                    prediction(112, 112),
                    prediction(TILE, 0),
                    prediction(224, TILE + 112),
                    prediction(TILE, TILE),
                    prediction(-1, 0),
                    prediction(2 * TILE, 0),
                ]
            },
            2,
            ["F03", "F07", "F09"],
        )
        self.assertEqual([len(g) for g in groups.values()], [1, 1, 1])
        self.assertEqual(groups["F07"][0]["x"], 0)
        self.assertEqual(
            groups["F09"][0], dict(prediction(512, 256), width=128, height=256)
        )
        with self.assertRaisesRegex(RuntimeError, "rescaled"):
            separate({"image": {"width": TILE}, "predictions": []}, 2, ["F00"])

    def test_fusion_counters_distinguish_missing_views(self):
        from live import delivery_metrics

        rows = [{"source_frames": {"F00": 0, "F01": 1}}, {"source_frames": {"F00": 2}}]
        stats = delivery_metrics(rows, [100, 200], ["F00", "F01", "F02"], 2)
        self.assertEqual(stats["fused_camera_fps"], {"F00": 1, "F01": 0.5, "F02": 0})
        self.assertEqual(stats["mean_views_per_update"], 1.5)
        self.assertEqual(stats["p95_update_ms"], 195)
        self.assertIsNone(delivery_metrics([], [], [], 1)["p95_update_ms"])

    def test_pose_queue_retains_full_wait_and_reports_evictions(self):
        lane = Sender({"F00": None}, 2, cloud_pose=True)
        lane.epoch = time.monotonic()
        value = event("00000000")
        value["outputs"]["predictions"]["image"] = {"width": SIDE, "height": SIDE}
        for number in range(1, 51):
            lane.recent[number] = {"F00": object()}
            value["outputs"]["clock"]["predictions"][0]["data"] = f"{number:08}"
            lane.accept(value)
        self.assertEqual(lane.stats()["result_evictions"], 2)
        self.assertEqual(lane.results[0][0], 2)
        self.assertEqual(lane.results[-1][0], 49)

    def test_delayed_poses_retain_images_and_results_for_full_window(self):
        lane = Sender({"F00": None}, 12, cloud_pose=True)
        lane.configure_pose_buffer(10000, 15)
        lane.epoch = 0
        frames = 10 * RATE + 15

        async def publish():
            for frame in range(frames):
                with patch("streams.time", monotonic=lambda: frame / RATE):
                    await lane.recv()

        image = object()
        with patch.object(lane, "prepare", return_value=(object(), {"F00": image})):
            asyncio.run(publish())
        self.assertEqual(len(lane.recent), frames)
        with patch.object(lane, "unpack", return_value={"F00": []}):
            for tag in range(1, frames + 1):
                lane.accept(event(f"{tag:08}"))
        self.assertEqual(lane.stats()["result_evictions"], 0)
        self.assertEqual(len(lane.results), frames)
        self.assertFalse(lane.recent)

    def test_match_tag_once_and_ignore_missing_images(self):
        sender = Sender({"F00": None, "F02": None}, 1)
        sender.accept(event("00000000"))
        self.assertTrue(sender.ready.is_set())
        self.assertFalse(sender.results)
        sender.epoch = time.monotonic() - 1
        image = np.zeros((8, 8, 3), np.uint8)
        sender.recent[2] = {"F00": image, "F02": None}
        for tag in ("bad", "1234567x", "00000001", "00000002", "00000002", "00000001"):
            sender.accept(event(tag, [prediction(112, 112)]))
        self.assertEqual(sender.received, 1)
        self.assertEqual(sender.missing, 1)
        self.assertFalse(sender.recent)
        self.assertEqual(sender.counts, {"F00": 1, "F02": 0})
        self.assertEqual(sender.stats()["cloud_ms"], 14)
        index, row = sender.results.popleft()
        self.assertEqual(index, 1)
        self.assertEqual(set(row), {"F00"})
        self.assertIs(row["F00"][1], image)
        self.assertEqual(row["F00"][2][0]["x"], 256)

    def test_late_cloud_view_uses_only_current_local_image(self):
        s = Sender({"F01": None}, 1)
        s.raw.extend([(3, {"F01": "old"}), (8, {"F01": "ok"}), (10, {"F01": "future"})])
        items = {}
        self.assertEqual(fill_missing(9, 4, items, [s]), ["F01"])
        self.assertEqual(items["F01"], (8, "ok", []))
        self.assertEqual(fill_missing(14, 10, {}, [s]), [])
        self.assertEqual(fill_missing(8, 8, {}, [s]), [])
        self.assertEqual(fill_missing(9, 4, items, [s]), [])

    def test_align_current_tick_only(self):
        a, b = [Sender({name: None}, 1) for name in ("F00", "F07")]
        for s, ticks in ((a, [2, 6, 8]), (b, [1, 6])):
            for tick in ticks:
                s.results.append((tick, {s.name: (tick, None, [])}))
        index, items = synchronized([a, b], 2)
        self.assertEqual(index, 6)
        self.assertEqual(set(items), {"F00", "F07"})
        self.assertIsNone(synchronized([a, b], index))
        index, items = synchronized([a, b], index, allow_partial=True)
        self.assertEqual(index, 8)
        self.assertEqual(set(items), {"F00"})
        self.assertIsNone(synchronized([a, b], index, allow_partial=True))


class AsyncStreamingTests(unittest.IsolatedAsyncioTestCase):
    async def test_result_reconnect_after_zero_and_new_generation(self):
        api = Mock()
        sender = Mock(gaps=0)
        grant = dict(eventsUrl="wss://example.invalid/?job=demo", accessToken="test")
        api.call.side_effect = [
            {"retryAfterSeconds": 1},
            *[dict(grant, executionGeneration=g) for g in (3, 3, 4)],
            {"ended": True},
        ]
        urls = []

        @asynccontextmanager
        async def connect(url, **kwargs):
            urls.append(url)

            async def messages():
                yield json.dumps(dict(type="result", seq=0, result=len(urls)))
                if len(urls) == 2:
                    yield json.dumps(dict(type="gap", fromSeq=1, toSeq=4))
                    yield json.dumps(dict(type="result", seq=5, result=5))

            yield messages()

        with (
            patch("streams.websocket", connect),
            patch("streams.asyncio.sleep", AsyncMock()),
        ):
            with self.assertRaisesRegex(RuntimeError, "preview ended"):
                await streams.subscribe(api, "/job", sender)
        url = grant["eventsUrl"]
        self.assertEqual(urls, [url, url + "&after=0", url])
        self.assertEqual([c.args[0] for c in sender.accept.call_args_list], [1, 5, 3])
        self.assertEqual(sender.gaps, 4)

    async def test_cancel_during_creation_still_releases_resource(self):
        entered = asyncio.Event()
        proceed = threading.Event()
        closed = threading.Event()
        loop = asyncio.get_running_loop()

        @contextmanager
        def resource():
            loop.call_soon_threadsafe(entered.set)
            proceed.wait(3)
            try:
                yield "job"
            finally:
                closed.set()

        async def client():
            async with streams.managed(resource()):
                self.fail("Cancelled caller must not consume a new job")

        task = asyncio.create_task(client())
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        proceed.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_publishers_are_admitted_before_billing_and_cancel_as_one(self):
        senders = [Sender({f"F{i:02}": None}, 2) for i in range(6)]
        connected, closed, billed = [], [], []
        busy = peak = 0

        @contextmanager
        def source():
            try:
                yield "camera", "test://publisher"
            finally:
                closed.append("source")

        @contextmanager
        def job(*args, **kwargs):
            billed.append(len(connected))
            try:
                yield "/job"
            finally:
                closed.append("job")

        async def publish(peer, url, sender, stack):
            nonlocal busy, peak
            busy += 1
            peak = max(peak, busy)
            await asyncio.sleep(0.01)
            connected.append(sender.name)
            busy -= 1

        async def listen(api, job, sender):
            sender.accept(event("00000000"))
            await asyncio.Event().wait()

        async def consume(batch, epoch):
            self.assertEqual({s.epoch for s in batch}, {epoch})
            raise RuntimeError("reader failed")

        api = Mock(source=source, job=job)
        with (
            patch("streams.RTCPeerConnection", return_value=Mock(close=AsyncMock())),
            patch("streams.connect", publish),
            patch("streams.subscribe", listen),
            self.assertRaisesRegex(RuntimeError, "reader failed"),
        ):
            await asyncio.wait_for(
                streams.run_streams(api, "test/1", senders, consume), 4
            )
        self.assertLessEqual(peak, 4)
        self.assertEqual(billed, [len(senders)] * len(senders))
        self.assertEqual(closed.count("source"), len(senders))
        self.assertEqual(closed.count("job"), len(senders))


class DualWorkflowTests(unittest.TestCase):
    def test_each_cloud_job_only_detects_its_row(self):
        for row, count in ((0, 5), (1, 4)):
            spec = streams.row_specification("test/1", row, count)
            steps = {s["name"]: s for s in spec["steps"]}
            self.assertEqual(steps["row"]["width"], 384 * count)
            self.assertEqual(steps["row"]["y_center"], 384 * row + 192)
            self.assertEqual(steps["views"]["slice_width"], 384)
            self.assertEqual(steps["views"]["image"], "$steps.row.crops")
            self.assertEqual(steps["detect"]["image"], "$steps.views.slices")

    def test_row_coordinates_and_unused_tile(self):
        parent = Sender({f"F{i:02}": None for i in range(9)}, 1, paired=True)
        top, bottom = parent.lanes
        self.assertEqual([len(top.names), len(bottom.names)], [5, 4])
        data = dict(
            image=dict(width=1920, height=768),
            predictions=[
                prediction(192, 192),
                prediction(1728, 192),
                prediction(192, 576),
                prediction(1344, 576),
                prediction(1728, 576),
            ],
        )
        for lane, expected in ((top, ["F00", "F04"]), (bottom, ["F05", "F08"])):
            grouped = separate(data, lane.grid, lane.names, lane.row_index)
            self.assertEqual([k for k, v in grouped.items() if v], expected)
            for key in expected:
                self.assertEqual(len(grouped[key]), 1)
                self.assertEqual(grouped[key][0]["x"], 512)
                self.assertEqual(grouped[key][0]["y"], 512)

    def test_parallel_tiles_preserve_source_colors_clock_and_padding(self):
        rng = np.random.default_rng(37)
        frames = [
            rng.integers(0, 256, (100, 100, 3), dtype=np.uint8) if i != 3 else None
            for i in range(9)
        ]
        sources = {
            f"F{i:02}": Mock(read=Mock(return_value=img))
            for i, img in enumerate(frames)
        }
        sender = Sender(sources, 2, paired=True, cloud_pose=True)
        with streams.decode_pool([sender]):
            canvas, originals = streams._grid(
                sources.values(), 5, 41, True, index=40, pool=sender.decode
            )
        expected = np.zeros((768, 1920, 3), dtype=np.uint8)
        for i, img in enumerate(frames):
            sources[f"F{i:02}"].read.assert_called_once_with(40)
            self.assertIs(originals[i], img)
            if img is not None:
                y, x = divmod(i, 5)
                expected[384 * y : 384 * (y + 1), 384 * x : 384 * (x + 1)] = cv.resize(
                    img, (384, 384), interpolation=cv.INTER_LINEAR
                )
        expected[3:61, 3:61] = cv.resize(
            streams.marker(41), (58, 58), interpolation=cv.INTER_NEAREST
        )[:, :, None]
        np.testing.assert_array_equal(canvas, expected)

    def test_cloud_pose_retains_originals_only_until_matched(self):
        img = np.full((48, 48, 3), (12, 96, 220), np.uint8)
        sources = {name: Mock(read=Mock(return_value=img)) for name in ("F01", "F02")}
        sender = Sender(sources, 3, paired=True, cloud_pose=True)
        sender.epoch = time.monotonic()
        for lane in sender.lanes:
            lane.epoch = sender.epoch
            self.assertIsNone(lane.stats()["last_published_frame"])
            self.assertIsNone(lane.stats()["last_matched_frame"])
        asyncio.run(sender.recv())
        for lane in sender.lanes:
            self.assertFalse(lane.raw)
            tag = next(iter(lane.recent))
            self.assertEqual(lane.stats()["last_published_frame"], tag - 1)
            with patch.object(lane, "unpack", return_value={lane.name: []}):
                lane.accept(event(f"{tag:08}"))
            self.assertFalse(lane.recent)
            self.assertEqual(lane.stats()["last_matched_frame"], tag - 1)
            self.assertIs(lane.latest[lane.name][1], img)

    def test_two_subscriptions_share_only_their_frame_clock(self):
        class Reader:
            def __init__(self, i):
                self.i = i

            def read(self, n):
                return np.full((48, 48, 3), self.i, np.uint8)

        sender = Sender({f"F{i:02}": Reader(i) for i in range(9)}, 1, paired=True)
        sender.epoch = time.monotonic() + 0.02
        for lane in sender.lanes:
            lane.epoch = sender.epoch
        packet = asyncio.run(sender.recv())
        self.assertTrue(packet.size)
        self.assertEqual((sender.encoder.width, sender.encoder.height), (1920, 768))
        a, b = sender.lanes
        self.assertTrue(a.raw and b.raw)
        stamp = next(iter(a.recent))
        self.assertEqual(stamp, next(iter(b.recent)))
        a.accept(event(f"{stamp:08}"))
        self.assertTrue(b.recent)
        self.assertFalse(a.recent)
        b.accept(event(f"{stamp:08}"))
        self.assertFalse(set(a.latest) & set(b.latest))
        self.assertEqual(set(a.latest) | set(b.latest), set(sender.names))
        self.assertEqual(b.latest["F08"][1][0, 0, 0], 8)
