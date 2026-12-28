"""Paced WHIP and loopback RTSP publishers with one or more workflows per source."""

import asyncio
import time
from collections import OrderedDict, deque
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from fractions import Fraction
from functools import lru_cache

from concurrent.futures import ThreadPoolExecutor
import av
import cv2 as cv
import numpy as np
import orjson
from aiortc import RTCConfiguration, RTCPeerConnection, VideoStreamTrack

from av import VideoFrame
from websockets.asyncio.client import connect as websocket
from websockets.exceptions import WebSocketException

from cloud import connect, workflow

SIDE = 640
TILE = 448
RATE = 30


def tile_side(grid):
    # Fit dense batches into a single 1920 x 1080 pixel budget.
    return {1: SIDE, 4: 384, 6: 320}.get(grid, TILE)


def grid_rows(grid):
    return 3 if grid in (4, 6) else grid


def specification(model, grid=1):
    spec = workflow(model)
    spec["steps"][0]["images"] = "$steps.stamp.crops"
    spec["steps"].insert(
        0,
        dict(
            name="stamp",
            type="roboflow_core/absolute_static_crop@v1",
            images="$inputs.image",
            x_center=48,
            y_center=48,
            width=96,
            height=96,
        ),
    )
    if grid > 1:
        spec["steps"][0].update(x_center=33, y_center=33, width=66, height=66)
        spec["steps"].insert(
            2,
            dict(
                name="views",
                type="roboflow_core/image_slicer@v2",
                image="$inputs.image",
                slice_width=tile_side(grid),
                slice_height=tile_side(grid),
                overlap_ratio_width=0.0,
                overlap_ratio_height=0.0,
            ),
        )
        spec["steps"][-1]["image"] = "$steps.views.slices"
        spec["steps"].append(
            dict(
                name="combine",
                type="roboflow_core/detections_stitch@v1",
                reference_image="$inputs.image",
                predictions="$steps.detect.predictions",
                overlap_filtering_strategy="none",
                iou_threshold=0.2,
            )
        )
        spec["outputs"][-1]["selector"] = "$steps.combine.predictions"
    return spec


ROW_TILE = 384


def row_specification(model, row, count, column=None):
    """Select a row, a vertical pair, or a single tile before slicing in the cloud."""
    width, height = (count, 1) if column is None else (1, count)
    x = 0 if column is None else column
    spec = specification(model, 3)
    steps = spec["steps"]
    steps.insert(
        2,
        dict(
            name="row",
            type="roboflow_core/absolute_static_crop@v1",
            images="$inputs.image",
            x_center=x * ROW_TILE + width * ROW_TILE // 2,
            y_center=row * ROW_TILE + height * ROW_TILE // 2,
            width=width * ROW_TILE,
            height=height * ROW_TILE,
        ),
    )
    steps[3].update(
        image="$steps.row.crops", slice_width=ROW_TILE, slice_height=ROW_TILE
    )
    steps[-1].update(reference_image="$steps.row.crops")
    return spec


@lru_cache(maxsize=256)
def marker(number):
    qr = cv.QRCodeEncoder_create().encode(f"{number:08d}")
    qr = cv.copyMakeBorder(qr, 2, 2, 2, 2, cv.BORDER_CONSTANT, value=255)
    return cv.resize(qr, (87, 87), interpolation=cv.INTER_NEAREST)[:, :, None]


class Recording:
    def __init__(self, path, start):
        self.cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        if not self.cap.isOpened() or abs(self.cap.get(cv.CAP_PROP_FPS) - RATE) > 0.01:
            self.close()
            raise ValueError(f"Expected a 30 fps recording at {path}")
        if start:
            self.cap.set(cv.CAP_PROP_POS_FRAMES, start * RATE)
        self.next = 0
        self.img = None

    def read(self, index):
        if index >= self.next:
            while self.next <= index:
                if not self.cap.grab():
                    raise ValueError("Recording ended early")
                self.next += 1
            ok, self.img = self.cap.retrieve()
            if not ok:
                raise ValueError("Video decode failed")
        return self.img

    def close(self):
        self.cap.release()


def compose(images, grid, number, *, paired=False):
    canvas, _ = _grid(images, grid, number, paired)
    return canvas


def _grid(inputs, grid, number, paired, index=None, pool=None):
    """Read and shrink each camera in the same worker, retaining its original pixels."""
    side = ROW_TILE if paired else tile_side(grid)
    rows = 2 if paired else grid_rows(grid)
    canvas = np.zeros((rows * side, grid * side, 3), np.uint8)

    def tile(item):
        i, source = item
        img = source if index is None else source.read(index)
        if img is None:
            return None
        y, x = divmod(i, grid)
        cv.resize(
            img,
            (side, side),
            dst=canvas[y * side : (y + 1) * side, x * side : (x + 1) * side],
            interpolation=cv.INTER_LINEAR,
        )
        return img

    # Writes are disjoint. Consume in source order and join before stamping the QR.
    run = pool.map if pool else map
    images = list(run(tile, enumerate(inputs)))
    # Keep the media clock entirely in the first tile's unlit corner.
    qr = marker(number)
    if grid == 1 and not paired:
        canvas[3:90, 3:90] = qr
    else:
        canvas[3:61, 3:61] = cv.resize(qr, (58, 58), interpolation=cv.INTER_NEAREST)[
            :, :, None
        ]
    return canvas, images


def separate(out, grid, names, row_index=None):
    side = ROW_TILE if row_index is not None else tile_side(grid)
    rows = 2 if row_index is not None else grid_rows(grid)
    if (
        out.get("image", {}).get("width", side * grid) != side * grid
        or out.get("image", {}).get("height", side * rows) != side * rows
    ):
        raise RuntimeError(
            "Video was rescaled before inference. Check the publisher resolution."
        )
    groups = {name: [] for name in names}
    for p in out["predictions"]:
        col, x = divmod(p["x"], side)
        row, y = divmod(p["y"], side)
        if row_index is not None and row != row_index:
            continue
        k = int(col if row_index is not None else row * grid + col)
        if not (0 <= col < grid and 0 <= row < rows and k < len(names)):
            continue
        groups[names[k]].append(
            dict(
                {"class": p["class"], "confidence": p["confidence"]},
                x=x * 1024 / side,
                y=y * 1024 / side,
                width=p["width"] * 1024 / side,
                height=p["height"] * 1024 / side,
            )
        )
    return groups


class Sender(VideoStreamTrack):
    def __init__(self, sources, seconds, *, paired=False, cloud_pose=False):
        self.layout = None
        self.cloud_pose = cloud_pose
        self.cloud_tracker = False
        self.compact_pose = False
        self.tracker_connector = False
        self.forklift_model_id = None
        self.pose_counts = [0, 0]
        super().__init__()
        self.names = list(sources)
        self.name = ",".join(self.names)
        self.sources = sources
        if len(sources) > 18:
            raise ValueError("At most 18 cameras per publisher")
        self.grid = 6 if len(sources) > 12 else int(np.ceil(np.sqrt(len(sources))))
        self.column = None
        self.row_index = None
        self.lanes = [self]
        if paired:
            if not 2 <= len(sources) <= 10:
                raise ValueError("Dual-job sources need two to ten cameras")
            self.grid = (len(sources) + 1) // 2
            self.lanes = []
            for i in (0, 1):
                part = dict(list(sources.items())[i * self.grid : (i + 1) * self.grid])
                lane = Sender(part, seconds, cloud_pose=cloud_pose)
                lane.row_index = i
                lane.grid = self.grid
                self.lanes.append(lane)
        self.counts = dict.fromkeys(self.names, 0)
        self.limit = seconds * RATE
        self.epoch = None
        self.first = None
        self.next = 0
        self.count = 0
        self.recent = OrderedDict()
        self.pose_wait_ms = 0
        self.recent_limit = 90 if cloud_pose else 45
        self.ready = asyncio.Event()
        self.last_tag_at = None
        self.replacements = 0
        self.sent = self.received = self.missing = self.responses = 0
        self.latest = None
        self.results = deque(maxlen=48 if cloud_pose else 10)
        self.result_evictions = 0
        self.raw = deque(maxlen=24)
        self.gaps = 0
        self.last = 0
        self.last_published = None
        self.error = None
        self.latency = []
        self.service = []
        self.last_image = None
        self.encoder = None
        self.protect_clock = None
        self.high_quality_uplink = False
        self.encoding_live = None
        self.probe = None
        self.decode = None

    def configure_pose_buffer(self, wait_ms, window):
        # Retain both unreturned camera frames and returned poses through the
        # deadline, including a full source window and 300 ms of scheduling slack.
        self.pose_wait_ms = wait_ms
        capacity = (wait_ms * RATE + 999) // 1000 + window + 9
        self.recent_limit = max(self.recent_limit, capacity)
        if capacity > self.results.maxlen:
            self.results = deque(self.results, maxlen=capacity)

    def split_columns(self, cameras_per_job, seconds):
        """Assign one vertical pair or a single tile to each cloud job."""
        if not self.cloud_pose or len(self.lanes) != 2 or cameras_per_job not in (1, 2):
            raise ValueError("Requires a two-row cloud pose publisher")
        if len(self.names) % cameras_per_job:
            raise ValueError("Cannot split an incomplete column")
        self.lanes = []
        for col in range(self.grid):
            column = self.names[col :: self.grid]
            for row in range(0, len(column), cameras_per_job):
                group = column[row : row + cameras_per_job]
                lane = Sender(
                    {k: self.sources[k] for k in group}, seconds, cloud_pose=True
                )
                lane.grid = self.grid
                lane.row_index = row
                lane.column = col
                self.lanes.append(lane)

    def prepare(self, n, live, pts):
        start = time.monotonic()
        number = n + 1 if live else 0
        compact_pair = (
            self.layout is None
            and len(self.lanes) == 2
            and self.cloud_pose
            and all(
                lane.compact_pose and not lane.tracker_connector for lane in self.lanes
            )
        )
        if compact_pair and not live:
            # Don't retransmit the entire warehouse while waiting for the last job
            # to warm up. Only the clock reads this marker outside the live range.
            canvas, _ = _grid([], self.grid, 0, paired=True)
        elif self.layout:
            # Packed circles can overlap. Their masked writes must stay ordered.
            if n < self.limit:
                run = self.decode.map if self.decode else map
                values = run(lambda s: s.read(n), self.sources.values())
                self.last_image = dict(zip(self.names, values))
            canvas = self.layout.compose(self.last_image.values(), marker(number))
        else:
            read = n < self.limit
            canvas, values = _grid(
                self.sources.values() if read else self.last_image.values(),
                self.grid,
                number,
                paired=len(self.lanes) > 1,
                index=n if read else None,
                pool=self.decode,
            )
            if read:
                self.last_image = dict(zip(self.names, values))
        images = self.last_image
        # The canvas stays alive through encode. Avoid copying another ~4 MB per
        # packet into an intermediate BGR buffer before x264's YUV conversion.
        pixels = time.monotonic()
        frame = VideoFrame.from_numpy_buffer(canvas, format="bgr24")
        if compact_pair and self.encoding_live != live:
            # No inter-frame dependency on the low-bandwidth warmup image.
            self.encoder = None
            self.encoding_live = live
        if self.encoder is None:
            codec = av.CodecContext.create("libx264", "w")
            codec.width, codec.height = frame.width, frame.height
            codec.pix_fmt = "yuv420p"
            codec.time_base = Fraction(1, 90000)
            codec.framerate = Fraction(RATE, 1)
            codec.bit_rate = (
                1500000 if self.grid == 1 and len(self.lanes) == 1 else 4600000
            )
            codec.thread_count = 3
            codec.options = {
                "tune": "zerolatency",
                "preset": "ultrafast",
                "profile": "baseline",
                "x264-params": "keyint=30:scenecut=0:repeat-headers=1",
            }
            if compact_pair:
                from uplink import configure

                self.protect_clock = configure(
                    codec, high_quality=self.high_quality_uplink
                )
            self.encoder = codec
        frame.pts = pts
        frame.time_base = self.encoder.time_base
        if self.protect_clock is not None:
            frame = self.protect_clock(frame)
            if not live and self.count % 12 == 0:
                frame.pict_type = av.video.frame.PictureType.I
        (packet,) = self.encoder.encode(frame)
        if self.probe is not None:
            self.probe.frame(
                pts,
                n if live else None,
                self.epoch,
                start,
                pixels,
                time.monotonic(),
                packet.size,
            )
        return packet, images

    async def recv(self):
        try:
            if self.epoch is None:
                await asyncio.sleep(1 / 12)
            if self.epoch is not None:
                await asyncio.sleep(
                    max(0, self.epoch + self.next / RATE - time.monotonic())
                )
            now = time.monotonic()
            if self.first is None:
                self.first = now
            n = (
                0
                if self.epoch is None
                else max(self.next, int((now - self.epoch) * RATE))
            )
            live = self.epoch is not None and now >= self.epoch and n < self.limit
            frame, img = await asyncio.to_thread(
                self.prepare, n, live, round((now - self.first) * 90000)
            )
            if live and img is not None:
                for lane in self.lanes:
                    lane.sent += 1
                    subset = {name: img[name] for name in lane.names}
                    lane.last_published = n
                    # Only local contact fallback reads raw. Cloud pose matches
                    # originals by tag in recent and never uses that fallback.
                    if not lane.cloud_pose:
                        lane.raw.append((n, subset))
                    lane.recent[n + 1] = subset
                    while len(lane.recent) > lane.recent_limit:
                        lane.recent.popitem(last=False)
            if self.epoch is not None and now >= self.epoch:
                self.next = n + 1
            self.count += 1
            return frame
        except Exception as exc:
            self.error = type(exc).__name__
            raise RuntimeError(f"{self.name} capture failed") from None

    def unpack(self, out):
        if self.layout:
            return self.layout.unpack(out)
        if self.cloud_pose:
            from labinputs.cloudpose import split_poses

            side = ROW_TILE if self.row_index is not None else tile_side(self.grid)
            return split_poses(
                out,
                self.grid,
                self.names,
                self.row_index,
                side,
                sliced=not (self.cloud_tracker or self.compact_pose),
                rows=grid_rows(self.grid),
                column=self.column,
            )
        return separate(out, self.grid, self.names, self.row_index)

    def accept(self, event):
        out = event["outputs"]
        clock = out.get("clock") or {}
        if self.compact_pose:
            from labinputs.cloudpose import compact_tiles

            predictions = compact_tiles(
                out,
                len(self.names),
                self.grid,
                self.row_index,
                self.column,
                ROW_TILE if self.row_index is not None else tile_side(self.grid),
                grid_rows(self.grid),
                tracked=self.cloud_tracker,
            )
        elif self.cloud_tracker:
            from labinputs.cloudpose import tracked_tiles

            predictions = tracked_tiles(out, len(self.names))
        elif "predictions" in out:
            predictions = out["predictions"]
        else:
            return
        if self.forklift_model_id:
            from labinputs.cloudpose import combine_classes

            predictions = combine_classes(predictions, out["forklift_predictions"])
        tags = [str(p.get("data", "")) for p in clock.get("predictions", [])]
        if self.epoch is not None:
            self.responses += 1
        for key in tags:
            if len(key) != 8 or not key.isdecimal():
                continue
            number = int(key)
            if number == 0:
                self.unpack(predictions)
                self.last_tag_at = time.monotonic()
                self.ready.set()
                continue
            if self.epoch is None or number <= self.last:
                continue
            image = self.recent.get(number)
            if image is None:
                self.missing += 1
                continue
            self.received += 1
            self.last = number
            self.latency.append(
                (time.monotonic() - self.epoch - (number - 1) / RATE) * 1000
            )
            if event.get("latencyMs") is not None:
                self.service.append(event["latencyMs"])
            groups = self.unpack(predictions)
            if self.cloud_pose:
                for group in groups.values():
                    for p in group:
                        self.pose_counts[int(p[0])] += 1
            self.latest = {
                k: (number - 1, img, groups[k])
                for k, img in image.items()
                if img is not None
            }
            if len(self.results) == self.results.maxlen:
                self.result_evictions += 1
            self.results.append((number - 1, self.latest))
            for k in self.latest:
                self.counts[k] += 1
            while self.recent and next(iter(self.recent)) <= number:
                self.recent.popitem(last=False)

    def stats(self):
        def median(samples):
            return round(float(np.median(samples)), 1) if samples else None

        return dict(
            sent=self.sent,
            last_published_frame=self.last_published,
            warmup_replacements=self.replacements,
            last_matched_frame=self.last - 1 if self.last else None,
            camera_matches=self.counts,
            **(
                {"matched_poses": dict(zip(("person", "forklift"), self.pose_counts))}
                if self.cloud_pose
                else {}
            ),
            matched=self.received,
            expired=self.missing,
            result_gaps=self.gaps,
            result_evictions=self.result_evictions,
            p95_ms=round(float(np.percentile(self.latency, 95)), 1)
            if self.latency
            else None,
            fps=round(self.received * RATE / self.limit, 2),
            median_ms=median(self.latency),
            cloud_ms=median(self.service),
        )


async def subscribe(api, job, sender, *, poll=0.5):
    last = -1
    generation = None
    failures = 0
    while True:
        grant = await asyncio.to_thread(
            api.call, "POST", job + "/results/subscribe", {}
        )
        if grant.get("ended"):
            raise RuntimeError(f"{sender.name} preview ended")
        if not grant.get("eventsUrl"):
            await asyncio.sleep(max(poll, float(grant.get("retryAfterSeconds", 1))))
            continue
        if generation != grant.get("executionGeneration"):
            last = -1
            generation = grant.get("executionGeneration")
        url = grant["eventsUrl"]
        if last >= 0:
            url += ("&" if "?" in url else "?") + f"after={last}"
        try:
            async with websocket(
                url,
                additional_headers={"Authorization": "Bearer " + grant["accessToken"]},
                proxy=None,
                open_timeout=8,
            ) as feed:
                async for raw in feed:
                    received = time.monotonic()
                    msg = orjson.loads(raw)
                    parsed = time.monotonic()
                    if msg["type"] == "gap":
                        sender.gaps += msg["toSeq"] - msg["fromSeq"] + 1
                    if msg["type"] == "end":
                        raise RuntimeError(f"{sender.name} workflow ended")
                    if msg["type"] == "result" and msg["seq"] > last:
                        last = msg["seq"]
                        sender.accept(msg["result"])
                        if getattr(sender, "probe", None) is not None:
                            sender.probe.result(
                                sender.probe_lane,
                                msg,
                                received,
                                parsed,
                                len(raw),
                                getattr(feed, "latency", None),
                            )
                        failures = 0
        except (OSError, TimeoutError, WebSocketException):
            pass
        failures += 1
        if failures > 4:
            raise RuntimeError(f"{sender.name} subscription disconnected")
        await asyncio.sleep(1)


async def renew(api, job):
    while True:
        await asyncio.sleep(30)
        await asyncio.to_thread(api.call, "POST", job + "/hold-preview", {})


@asynccontextmanager
async def managed(ctx):
    """A cancelled caller still owns any resource created by the HTTP thread."""
    create = asyncio.create_task(asyncio.to_thread(ctx.__enter__))
    try:
        value = await asyncio.shield(create)
        yield value
    finally:
        if await create is not None:
            await asyncio.to_thread(ctx.__exit__, None, None, None)


async def bounded_lane(api, sid, spec, lane, size, slots, guard):
    """Replace a known failed subscription only after cancelling its old job."""
    transient = (
        "preview ended",
        "workflow ended",
        "subscription disconnected",
        "returned 404",
        "returned 410",
        "returned 502",
        "returned 503",
        "returned 504",
        "Could not reach",
    )
    for attempt in range(5):
        lane.ready.clear()
        lane.last_tag_at = None
        async with AsyncExitStack() as stack:
            async with slots:
                # Never retry an ambiguous create or a failed cancel.
                job = await stack.enter_async_context(
                    managed(api.job(sid, spec, fps=RATE, size=size, guard=guard))
                )
            try:
                await subscribe(api, job, lane, poll=4)
                raise RuntimeError(f"{lane.name} workflow ended")
            except RuntimeError as exc:
                lane.ready.clear()
                if (
                    attempt == 4
                    or lane.epoch is not None
                    or not any(reason in str(exc) for reason in transient)
                ):
                    raise
        lane.replacements += 1
        print(f"Replacing stopped warmup job {lane.name} ({attempt + 1}/4)", flush=True)
        await asyncio.sleep(2 + attempt)


def fresh_tag(lane, now):
    return (
        lane.ready.is_set()
        and lane.last_tag_at is not None
        and now - lane.last_tag_at < 12
    )


async def camera(api, model, sender, size, slots, barrier, source_id=None, guard=None):
    async with AsyncExitStack() as stack:
        pc = None
        if source_id is None:
            async with slots:
                sid, url = await stack.enter_async_context(managed(api.source()))
                pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
                stack.push_async_callback(pc.close)
                await connect(pc, url, sender, stack)
            await barrier.wait()
        else:
            sid = source_id
        async with asyncio.TaskGroup() as tasks:
            for lane in sender.lanes:
                spec = (
                    specification(model, sender.grid)
                    if lane.row_index is None
                    else row_specification(
                        model, lane.row_index, len(lane.names), lane.column
                    )
                )
                if lane.layout:
                    spec = lane.layout.specification(model)
                elif lane.cloud_pose:
                    from labinputs.cloudpose import pose_workflow

                    spec = pose_workflow(spec, lane.forklift_model_id)
                    if lane.cloud_tracker:
                        from labinputs.cloudpose import tracked_workflow

                        side = (
                            ROW_TILE
                            if lane.row_index is not None
                            else tile_side(lane.grid)
                        )
                        spec = tracked_workflow(
                            spec,
                            lane.grid,
                            len(lane.names),
                            lane.row_index,
                            lane.column,
                            side,
                        )
                    if lane.compact_pose:
                        from labinputs.cloudpose import compact_workflow

                        spec = compact_workflow(
                            spec, len(lane.names), tracked=lane.cloud_tracker
                        )
                if guard is not None:
                    tasks.create_task(
                        bounded_lane(api, sid, spec, lane, size, slots, guard)
                    )
                    continue
                job = await stack.enter_async_context(
                    managed(api.job(sid, spec, fps=RATE, size=size))
                )
                if pc is not None:
                    tasks.create_task(renew(api, job))
                tasks.create_task(subscribe(api, job, lane))
            while True:
                await asyncio.sleep(1)
                if sender.error or (pc is not None and pc.connectionState == "failed"):
                    raise RuntimeError(f"{sender.name} capture or transport failed")


def decode_pool(senders):
    """Share the decode budget across publishers in both preflight and live runs."""
    decode = ThreadPoolExecutor(12)
    for s in senders:
        if len(s.names) > 1:
            s.decode = decode
    return decode


async def run_streams(api, model, senders, consume, size="s", *, bounded_seconds=None):
    lanes = [lane for s in senders for lane in s.lanes]
    cleanup = nullcontext(None)
    if bounded_seconds is not None:
        if len(lanes) not in (18, 36) or not 1 <= bounded_seconds <= 120:
            raise ValueError(
                "Bounded streaming needs 18 or 36 jobs and 1 to 120 seconds"
            )
        from bounded_stream import STARTUP, watchdog

        cleanup = watchdog(bounded_seconds)
    if len(lanes) in (18, 36) or any(
        getattr(lane, "tracker_connector", False) for lane in lanes
    ):
        # Use the tested connector transport for isolated tracking branches.
        # Temporary WHIP sources support only two active jobs per publisher.
        from rtsp_relay import registered_sources

        sources = registered_sources(api, senders)
        warmup = 460 if bounded_seconds is None else STARTUP
    else:
        sources = nullcontext([None] * len(senders))
        warmup = 270 if any(s.cloud_pose for s in lanes) else 135
    with decode_pool(senders):
        async with sources as ids:
            if bounded_seconds and isinstance(
                getattr(api, "stream_cells", None), (list, tuple)
            ):
                api.placement = dict(zip(ids, api.stream_cells, strict=True))
            with cleanup as guard:
                await _run_jobs(
                    api, model, senders, consume, size, lanes, ids, warmup, guard
                )


async def _run_jobs(api, model, senders, consume, size, lanes, ids, warmup, guard):
    slots = asyncio.Semaphore(4)
    barrier = asyncio.Barrier(len(senders))
    tasks = [
        asyncio.create_task(camera(api, model, s, size, slots, barrier, sid, guard))
        for s, sid in zip(senders, ids, strict=True)
    ]
    if guard is not None:
        tasks.append(asyncio.create_task(guard.keep_alive()))
    try:
        until = time.monotonic() + warmup
        ready = -1
        while True:
            for task in tasks:
                if task.done():
                    task.result()
            now = time.monotonic()
            count = sum(
                fresh_tag(s, now) if guard is not None else s.ready.is_set()
                for s in lanes
            )
            if count != ready:
                ready = count
                print(
                    f"{ready}/{len(lanes)} workflows returning tagged predictions",
                    flush=True,
                )
            if ready == len(lanes):
                break
            if time.monotonic() > until:
                raise TimeoutError("Timed out warming up concurrent streams")
            await asyncio.sleep(0.25)
        epoch = time.monotonic() + 0.1
        if guard is not None:
            wait = max(lane.pose_wait_ms for lane in lanes) / 1000
            guard.measuring(epoch, wait)
        for s in [*senders, *lanes]:
            s.epoch = epoch
        consumer = asyncio.create_task(consume(lanes, epoch))
        tasks.append(consumer)
        done, _ = await asyncio.wait(
            tasks,
            # Leave time for cancellation before the independent watchdog.
            timeout=guard.seconds + wait + 2 if guard is not None else None,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            raise TimeoutError("Benchmark measurement timed out")
        for task in done:
            task.result()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result
