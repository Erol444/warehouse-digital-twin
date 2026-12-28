"""Concurrent Cloud Streaming and causal multi-camera fusion."""

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import astuple, dataclass, fields
from functools import partial

import cv2 as cv
import numpy as np

from cloud import Cloud
from deploy import provision
from labinputs import LabDetector, aligned_rig
from labinputs.accelerate import backends, configure
from labtrack import LiveTracker
from labtrack.async_fusion import AsyncFusion, align_delayed, bridge_tracks
from labtrack.reid import EventReID
from liveview import LiveView
from pose import Pose, PoseEstimator
from labinputs.cloudpose import observations
from prepare import RUN
from streams import RATE, Recording, Sender, run_streams
from viewer import FEATURED


@dataclass(slots=True)
class _FusionTiming:
    """Boundaries in seconds since publication began, recorded with WAREHOUSE_TRACE=1.

    Frame includes the recording offset, as in live.jsonl. End is the exclusive
    window end on the publisher's zero-based clock. Skipped windows have no
    selection time, empty selections have no frame, and display runs in parallel.
    """

    frame: int | None = None
    end: int | None = None
    views: int = 0
    select_s: float | None = None
    submit_s: float | None = None
    begin_s: float | None = None
    detected_s: float | None = None
    reid_start_s: float | None = None
    reid_end_s: float | None = None
    tracked_s: float | None = None
    emitted_s: float | None = None
    logged_s: float | None = None
    display_start_s: float | None = None
    display_end_s: float | None = None


def _jpeg(image):
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("Could not encode the Rerun camera image")
    return data.tobytes()


class Fusion:
    def __init__(self, opts, rig, names, run):
        self.opts = opts
        self.rig = {f"F{int(c['cam']):02}": c for c in rig}
        self.tracker = LiveTracker(
            rig,
            forklift_anchor_weight=opts.forklift_anchor_weight,
            stabilize_people=getattr(opts, "stabilize_people", True),
        )
        self.detector = LabDetector(opts.detector)
        configure(self.detector, opts.live_backend)
        if (
            opts.cloud_pose
            and opts.live_backend == "cpu"
            and (
                self.detector.contact is not None
                or self.detector.reid.get_providers() != ["CPUExecutionProvider"]
            )
        ):
            raise RuntimeError(
                "CPU cloud pose requires hosted contacts and CPU-only Re-ID"
            )
        print("Local inference", backends(self.detector), flush=True)
        self.pose = (
            PoseEstimator(rig, people=opts.poses == "all")
            if opts.poses != "off" and not opts.cloud_pose
            else None
        )
        self.shown = (
            [c for c in FEATURED if c in names]
            + [c for c in names if c not in FEATURED]
        )[:6]
        self.view = LiveView(
            run, rig, self.shown, no_viewer=opts.no_viewer, custom_site=bool(opts.site)
        )
        self.local = ThreadPoolExecutor(4)
        self.display = ThreadPoolExecutor(1)
        self.jpeg = ThreadPoolExecutor(3)
        self.pending = None
        self.refreshes = 0
        self.skipped_windows = 0
        self.rows = []
        self.run_dir = run
        self.log = (run / "live.jsonl").open("w", buffering=1)
        self.described = dict.fromkeys(names, -1.0)
        self.reid_events = EventReID() if opts.reid_policy == "events" else None
        self.reid_embeddings = self.reid_batches = 0
        self.timings = []
        self.stages = []
        self.trace = [] if os.getenv("WAREHOUSE_TRACE") == "1" else None

    def annotate(self, t, tracks, images, groups, timing, epoch):
        if timing is not None:
            timing.display_start_s = time.monotonic() - epoch
        # Encode the original images in parallel with pose inference.
        encoded = {
            c: self.jpeg.submit(_jpeg, images[c]) for c in self.shown if c in images
        }
        poses = {}
        if self.opts.cloud_pose and self.opts.poses != "off":
            for c in self.shown:
                poses[c] = [
                    Pose(h, h.cloud_joints, h.score)
                    for h in groups.get(c, [])
                    if h.identity and (h.vehicle or self.opts.poses == "all")
                ]
        elif self.pose:
            for c in self.shown:
                hits = [h for h in groups.get(c, []) if h.identity]
                if hits:
                    poses[c] = self.pose.predict(images[c], self.rig[c], hits)
        self.view.update(
            t, tracks, {c: f.result() for c, f in encoded.items()}, groups, poses
        )
        if timing is not None:
            # Rerun logging completed here. Screen presentation happens later.
            timing.display_end_s = time.monotonic() - epoch
        self.refreshes += 1

    def detect(self, args):
        if self.opts.cloud_pose:
            name, cam, image, predictions = args
            return observations(
                name, cam, predictions, self.detector.motion(name, image)
            )
        return self.detector.detect(*args, describe=False)

    def update(self, index, items, epoch, fallback, render=True, timing=None):
        t = index / RATE
        begin = time.monotonic()
        if timing is not None:
            timing.begin_s = begin - epoch
        batch = [
            (name, self.rig[name], image, preds)
            for name, (_, image, preds) in items.items()
        ]
        groups = dict(zip(items, self.local.map(self.detect, batch)))
        images = {name: v[1] for name, v in items.items()}
        detected = time.monotonic()
        if timing is not None:
            timing.detected_s = detected - epoch
        hits = [h for group in groups.values() for h in group]
        asynchronous = getattr(self.opts, "async_fusion", False)
        if asynchronous:
            # Item tags are relative to the streaming epoch. Track time includes
            # the optional recording start offset. Keep normal in-window jitter
            # identical to fixed fusion, correcting only newly admitted late hits.
            width = self.opts.pose_window
            first = (index - self.opts.start * RATE) // width * width
            late = [c for c, v in items.items() if v[0] < first]
            for h in hits:
                h.source_time = self.opts.start + items[h.camera][0] / RATE
            if late:
                align_delayed(self.tracker, [h for c in late for h in groups[c]], t)
        if self.reid_events:
            selected = self.reid_events.select(
                self.tracker, hits, t, self.opts.reid_batch, self.opts.reid_per_view
            )
        else:
            # Rotate the least recently described cameras, as in the baseline.
            due = sorted(
                (c for c in items if t - self.described[c] >= 0.16),
                key=self.described.get,
            )[: self.opts.reid_batch]
            selected = {
                c: sorted(
                    (h for h in groups[c] if not h.vehicle), key=lambda h: -h.score
                )[: self.opts.reid_per_view]
                for c in due
            }
            for c in due:
                self.described[c] = t
        if timing is not None:
            timing.reid_start_s = time.monotonic() - epoch
        self.detector.describe([images[c] for c in selected], selected.values())
        if timing is not None:
            timing.reid_end_s = time.monotonic() - epoch
        embedded = sum(
            h.descriptor is not None for group in selected.values() for h in group
        )
        self.reid_embeddings += embedded
        self.reid_batches += int(embedded > 0)
        described = time.monotonic()
        tracks = self.tracker.update(hits, t)
        if self.reid_events:
            self.reid_events.record(self.tracker, t)
        if asynchronous:
            emitted = len(tracks)
            tracks = bridge_tracks(self.tracker, tracks, t, self.opts.fusion_max_age_ms)
        if timing is not None:
            timing.tracked_s = time.monotonic() - epoch
        # A slow skeleton fit can skip a visualization tick, never hold up association.
        if render and (self.pending is None or self.pending.done()):
            if self.pending:
                self.pending.result()
            self.pending = self.display.submit(
                self.annotate, t, tracks, images, groups, timing, epoch
            )
        elapsed = time.monotonic() - epoch
        if timing is not None:
            timing.emitted_s = elapsed
        self.stages.append(
            np.diff([begin, detected, described, elapsed + epoch]) * 1000
        )
        self.timings.append(1000 * (elapsed - t + self.opts.start))
        row = dict(
            frame=index,
            wall_seconds=round(elapsed, 4),
            local_only=fallback,
            source_frames={k: v[0] + RATE * self.opts.start for k, v in items.items()},
            tracks=[
                dict(
                    id=tr.identity,
                    kind="forklift" if tr.vehicle else "person",
                    xy=tr.xy.tolist(),
                    inferred=bool(tr.inferred),
                )
                for tr in tracks
            ],
        )
        if asynchronous:
            row["late_cameras"] = late
            row["bridged_ids"] = [tr.identity for tr in tracks[emitted:]]
        if getattr(self.opts, "cloud_tracker", False):
            row["camera_tracks"] = [
                dict(camera=h.camera, local=h.local_id, global_id=h.identity or None)
                for h in hits
                if h.local_id is not None
            ]
        self.log.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.rows.append(row)
        if timing is not None:
            timing.logged_s = time.monotonic() - epoch

    def close(self):
        self.log.close()
        self.local.shutdown()
        self.display.shutdown()
        self.jpeg.shutdown()
        if self.trace is not None:
            # Serialize only after display tasks finish. No image, job or ID data.
            trace = dict(
                columns=[field.name for field in fields(_FusionTiming)],
                rows=[astuple(row) for row in self.trace],
            )
            (self.run_dir / "fusion-trace.json").write_text(
                json.dumps(trace, separators=(",", ":"), allow_nan=False)
            )
        self.view.close()
        if self.pending:
            self.pending.result()


def synchronized(senders, previous, allow_partial=False):
    """Choose a recent common instant from bounded per-source result buffers."""
    active = [s for s in senders if s.results and s.results[-1][0] > previous]
    if not active or (len(active) != len(senders) and not allow_partial):
        return None
    newest = max(s.results[-1][0] for s in active)
    # A slow camera cannot hold up the whole rig. Allow ~200 ms of extra jitter.
    high = max(newest - 6, min(s.results[-1][0] for s in active))
    items = {}
    for s in active:
        # Prefer a close match even if a newer result arrived during a CNN pass.
        candidates = [
            (n, row)
            for n, row in s.results
            if n > previous and high - 2 <= n <= high + 2
        ]
        if candidates:
            _, row = min(candidates, key=lambda v: abs(v[0] - high))
            items.update(row)
    if not items or not any(v[0] >= newest - 6 for v in items.values()):
        items = {
            k: v
            for s in active
            for n, row in [s.results[-1]]
            if n >= newest - 4
            for k, v in row.items()
        }
    if not items:
        return None
    index = max(v[0] for v in items.values())
    for s in senders:
        while s.results and s.results[0][0] <= index:
            s.results.popleft()
    return index, items


def fill_missing(index, previous, items, senders):
    """Use local contact predictions if a cloud group misses the live deadline."""
    local = []
    for sender in senders:
        if any(c in items for c in sender.names):
            continue
        for n, images in reversed(sender.raw):
            if n > index:
                continue
            if n <= previous or index - n > 2:
                break
            for name, image in images.items():
                if image is not None:
                    items[name] = (n, image, [])
                    local.append(name)
            break
    return local


def pose_window(senders, end, width):
    """Take at most one result per lane from this fixed source-time interval.

    Late groups never roll the live clock back or replace a newer result. Keep
    future results for the next interval. No observation is used twice.
    """
    items = {}
    for lane in senders:
        candidate = None
        while lane.results and lane.results[0][0] < end:
            frame, row = lane.results.popleft()
            if frame >= end - width:
                candidate = row
        if candidate is not None:
            items.update(candidate)
    if not items:
        return None
    return max(v[0] for v in items.values()), items


def pose_release(
    senders,
    end,
    width,
    now,
    wait_ms,
    grace_ms,
    grace_start,
    *,
    release_when_ready=False,
):
    """Decide when to close one source window without consuming any results.

    Lanes accept increasing frame tags only. Seeing a later interval means
    waiting cannot recover a missed one. A grace timer requires real current
    observations from all but one lane, even when other lanes have advanced.
    """
    closed = end / RATE
    if now < closed:
        return False, None
    if now >= closed + wait_ms / 1000:
        return True, None
    # Sender.last is the one-based high-water mark. No later accepted result
    # can change this window once every sender reaches its final source frame.
    if release_when_ready and senders and all(s.last >= end for s in senders):
        return True, None
    if grace_ms is None:
        return False, None
    start = end - width
    if all(s.results and s.results[-1][0] >= start for s in senders):
        return True, None
    if len(senders) < 4 or grace_ms >= wait_ms:
        return False, None
    if grace_start is None:
        covered = sum(
            any(start <= frame < end for frame, _ in s.results) for s in senders
        )
        if covered < len(senders) - 1:
            return False, None
        grace_start = now
    return now >= grace_start + grace_ms / 1000, grace_start


def catch_up(end, now, wait_ms, limit, width=2):
    """Skip display work before discarding stale source windows."""
    due = min(limit, int((now - wait_ms / 1000) * RATE))
    overdue = max(0, (due - end) // width)
    if overdue >= 3:
        end += width * (overdue - 1)
    return end, overdue == 0 or end == limit


async def fuse(worker, pool, senders, epoch):
    """Never block publishers on local processing or rewind to a late observation."""
    opts = worker.opts
    hz = getattr(opts, "forecast_hz", 0)
    if not hz:
        return await _fuse(worker, pool, senders, epoch)
    from labtrack.forecast import stream

    async with asyncio.TaskGroup() as group:
        group.create_task(
            stream(
                worker.rows,
                worker.run_dir / "forecast.jsonl",
                epoch=epoch,
                seconds=opts.seconds,
                start=opts.start,
                hz=hz,
            )
        )
        await _fuse(worker, pool, senders, epoch)


async def _fuse(worker, pool, senders, epoch):
    opts = worker.opts
    trace = getattr(worker, "trace", None)
    previous = -1
    waiting = None
    window = opts.pose_window if opts.cloud_pose else 0
    # The final window closes when capture ends. Give it the same response
    # budget as other windows, plus room for a late scheduler wake-up.
    limit = opts.seconds * RATE
    drain = max(1.0, opts.pose_wait_ms / 1000 + 0.2) if window else 1.0
    asynchronous = getattr(opts, "async_fusion", False)
    if asynchronous:
        selection = AsyncFusion(opts.fusion_max_age_ms, rate=RATE)
        worker.async_stats = selection.stats
    end = window
    grace_start = None
    grace_ms = getattr(opts, "pose_grace_ms", None)
    report = 0
    loop = asyncio.get_running_loop()
    while not window or end <= limit:
        now = time.monotonic() - epoch
        if now >= opts.seconds + drain:
            break
        if now >= report:
            print(
                f"{now:.1f}s  {sum(sum(s.counts.values()) for s in senders)} matched camera frames  {len(worker.rows)} live updates",
                flush=True,
            )
            report = now + 5
        # After capture stops no stream can advance beyond the final frame.
        # Keep draining replies without mistaking the wait for a dead stream.
        source_now = min(now, opts.seconds)
        if source_now > 10 and max(s.last for s in senders) < (source_now - 10) * RATE:
            raise RuntimeError("No fresh cloud results for 10 seconds")
        if waiting is None and any(s.results for s in senders):
            waiting = now
        render = True
        if window:
            # Allow for network and GPU jitter, with a fixed wall-clock bound.
            ready, grace_start = pose_release(
                senders,
                end,
                window,
                now,
                opts.pose_wait_ms,
                grace_ms,
                grace_start,
                release_when_ready=getattr(opts, "release_when_ready", False),
            )
            if not ready:
                await asyncio.sleep(0.004)
                continue
            if asynchronous or window == 2 or (window == 5 and grace_ms is not None):
                old_end = end
                end, render = catch_up(end, now, opts.pose_wait_ms, limit, window)
                worker.skipped_windows += (end - old_end) // window
                if trace is not None:
                    trace.extend(
                        _FusionTiming(end=i) for i in range(old_end, end, window)
                    )
            batch = (
                selection.take(senders, end, window)
                if asynchronous
                else pose_window(senders, end, window)
            )
            grace_start = None
            end += window
        else:
            allow_partial = waiting is not None and now - waiting >= 0.045
            batch = synchronized(senders, previous, allow_partial)
        if trace is not None and (window or batch is not None):
            timing = _FusionTiming(end=end - window if window else None, select_s=now)
            trace.append(timing)
        if batch is None:
            await asyncio.sleep(0.004)
            continue
        waiting = None
        index, items = batch
        fallback = (
            fill_missing(index, previous, items, senders)
            if opts.detector != "rfdetr"
            else []
        )
        previous = index
        update = worker.update
        if trace is not None:
            timing.frame = index + opts.start * RATE
            timing.views = len(items)
            update = partial(update, timing=timing)
            timing.submit_s = time.monotonic() - epoch
        await loop.run_in_executor(
            pool,
            update,
            index + opts.start * RATE,
            items,
            epoch,
            fallback,
            render,
        )


async def check_publishers(senders, seconds):
    """Exercise the actual publisher hot path without opening any cloud jobs."""
    from streams import decode_pool

    async def measure(sender):
        while sender.next < sender.limit:
            await sender.recv()
            # No cloud replies arrive to release the buffered originals.
            for lane in sender.lanes:
                lane.recent.clear()
                lane.raw.clear()
        return sender.lanes[0].sent / max(seconds, time.monotonic() - sender.epoch)

    with decode_pool(senders):
        await asyncio.gather(*(s.recv() for s in senders))
        epoch = time.monotonic() + 0.1
        for sender in senders:
            sender.epoch = epoch
        rates = await asyncio.gather(*(measure(s) for s in senders))
    print(f"Local publisher FPS (target {RATE}):", ", ".join(f"{r:.2f}" for r in rates))
    if min(rates) < RATE * 0.95:
        raise SystemExit(
            "A publisher missed 95% of target FPS before network or inference."
        )


def delivery_metrics(rows, timings, cameras, seconds):
    """Distinguish delivered frames from the tagged observations actually fused."""
    counts = dict.fromkeys(cameras, 0)
    for row in rows:
        for name in row["source_frames"]:
            counts[name] += 1
    return dict(
        fused_camera_fps={k: round(n / seconds, 3) for k, n in counts.items()},
        mean_views_per_update=round(sum(counts.values()) / len(rows), 2) if rows else 0,
        p95_update_ms=round(float(np.percentile(timings, 95)), 1) if timings else None,
    )


def run(opts):
    cv.setNumThreads(1)
    if opts.live_backend == "cpu":
        cv.ocl.setUseOpenCL(False)
    with ExitStack() as stack:
        if opts.site:
            from liveinputs import open_site

            rig, sources = open_site(opts.site)
            for reader in sources.values():
                stack.callback(reader.close)
            root = RUN / "site"
        else:
            root = RUN
            if not opts.publisher_check:
                rig = json.loads((RUN / "estimates.json").read_text())
                if not opts.fresh_rig:
                    rig = aligned_rig(rig)
            sources = {}
            for name in opts.cameras:
                reader = Recording(RUN / "videos" / f"{name}.mp4", opts.start)
                stack.callback(reader.close)
                sources[name] = reader
        root.mkdir(exist_ok=True, parents=True)
        sessions = opts.sessions or (8 if len(sources) == 36 else 4)
        high_quality = getattr(opts, "high_quality_uplink", False)
        if high_quality and sessions != 8:
            raise SystemExit("--high-quality-uplink requires eight sessions")
        if len(sources) > min(36, 18 * sessions):
            raise SystemExit(
                "At most 18 cameras per publisher and 36 total. Increase --sessions or reduce the camera list."
            )
        deadline = time.monotonic() + 15
        while missing := [name for name, s in sources.items() if s.read(0) is None]:
            if time.monotonic() > deadline:
                raise SystemExit(
                    f"No frames from {missing}. Check URLs, certificates and configured resolution."
                )
            time.sleep(0.1)
        if sessions == 8 and len(sources) < 8:
            raise SystemExit("Eight sessions require at least eight cameras.")
        if sessions in (18, 36) and len(sources) != 36:
            raise SystemExit("18 and 36 sessions require all 36 cameras.")
        n = min(4, sessions, len(sources))
        groups = [list(sources.items())[i::n] for i in range(n)]
        if sessions in (18, 36) or (
            sessions == 8
            and len(sources) == 36
            and (
                getattr(opts, "cloud_tracker", False)
                or getattr(opts, "compact_pose", False)
            )
        ):
            # Identical source grids keep the bitrate and camera order fixed across layouts.
            groups[0].append(groups[2].pop())
            groups[1].append(groups[3].pop())
        senders = [
            Sender(
                dict(groups[i]),
                opts.seconds,
                paired=sessions in (8, 18, 36),
                cloud_pose=opts.cloud_pose,
            )
            for i in range(n)
        ]
        for sender in senders:
            sender.high_quality_uplink = high_quality
            if sessions in (18, 36):
                sender.split_columns(36 // sessions, opts.seconds)
            for lane in sender.lanes:
                if opts.cloud_pose and opts.pose_window:
                    lane.configure_pose_buffer(opts.pose_wait_ms, opts.pose_window)
                lane.forklift_model_id = opts.forklift_model_id
                lane.cloud_tracker = getattr(opts, "cloud_tracker", False)
                lane.compact_pose = getattr(opts, "compact_pose", False)
                lane.tracker_connector = getattr(opts, "tracker_connector", False)
        if opts.pose_diameter:
            from labinputs.packing import PoseLayout

            for sender in senders:
                sender.layout = PoseLayout(opts.pose_diameter, sender.names)
                if sessions == 8:
                    sender.layout.split_jobs(sender.lanes)
        if opts.publisher_check:
            return asyncio.run(check_publishers(senders, opts.seconds))
        model = opts.model_id or provision(RUN, opts.deploy)
        if os.environ.get("WAREHOUSE_TRACE") == "1":
            from wiretrace import attach

            attach(stack, root, senders)
        api = Cloud()
        api.inference_cap = getattr(opts, "inference_cap", RATE)
        api.stream_cells = getattr(opts, "stream_cells", None)
        lanes = [lane for s in senders for lane in s.lanes]
        size = opts.gpu[0]
        estimate = (
            len(lanes) * {"s": 0.1, "m": 0.2, "l": 0.4}[size] * opts.seconds / 3600
        )
        bounded = getattr(opts, "bounded_stream", False)
        mode = "bounded deployment" if bounded else "preview"
        print(
            f"Metered {mode}: {model} on {len(lanes)} concurrent {opts.gpu} jobs, {RATE} FPS target. "
            f"At standard rates ~{estimate:.4f} credits plus startup and shutdown. Ctrl+C stops all.",
            flush=True,
        )
        pool = stack.enter_context(ThreadPoolExecutor(1))
        worker = pool.submit(Fusion, opts, rig, list(sources), root).result()
        stack.callback(lambda: pool.submit(worker.close).result())
        (root / "tracking-rig.json").write_text(json.dumps(rig))
        # Never combine an untraced run with timing files from a previous job.
        for name in ("tracks.json", "stream-trace.json", "fusion-trace.json"):
            (root / name).unlink(missing_ok=True)
        completed = False
        try:
            extra = {"bounded_seconds": opts.seconds} if bounded else {}
            asyncio.run(
                run_streams(
                    api, model, senders, partial(fuse, worker, pool), size, **extra
                )
            )
            completed = bool(worker.rows) and all(
                min(s.counts.values()) > 0 for s in lanes
            )
        finally:
            if worker.pending:
                worker.pending.result()
            stats = dict(
                completed=completed,
                bounded_stream=bounded,
                requested_cells=api.stream_cells,
                inference_cap=api.inference_cap,
                last_update_frame=worker.rows[-1]["frame"] if worker.rows else None,
                source_mode="site" if opts.site else "recording",
                model=model,
                forklift_model=opts.forklift_model_id,
                cloud_tracker=getattr(opts, "cloud_tracker", False),
                compact_pose=getattr(opts, "compact_pose", False),
                high_quality_uplink=high_quality,
                forecast_hz=getattr(opts, "forecast_hz", 0),
                connector=sessions in (18, 36)
                or getattr(opts, "tracker_connector", False),
                forklift_anchor_weight=opts.forklift_anchor_weight,
                gpu=opts.gpu,
                seconds=opts.seconds,
                start=opts.start,
                detector=opts.detector,
                cloud_pose=opts.cloud_pose,
                pose_diameter=opts.pose_diameter,
                pose_window=opts.pose_window if opts.cloud_pose else 0,
                stabilize_people=getattr(opts, "stabilize_people", True),
                async_fusion=getattr(opts, "async_fusion", False),
                release_when_ready=getattr(opts, "release_when_ready", False),
                fusion_max_age_ms=getattr(opts, "fusion_max_age_ms", None)
                if getattr(opts, "async_fusion", False)
                else None,
                async_stats=getattr(worker, "async_stats", None),
                pose_grace_ms=getattr(opts, "pose_grace_ms", None),
                pose_wait_ms=opts.pose_wait_ms
                if opts.cloud_pose and opts.pose_window
                else 0,
                live_backends=backends(worker.detector),
                reid_policy=opts.reid_policy,
                reid_batch=opts.reid_batch,
                reid_per_view=opts.reid_per_view,
                reid_embeddings=worker.reid_embeddings,
                reid_batches=worker.reid_batches,
                target_fps=RATE,
                updates=len(worker.rows),
                skipped_windows=worker.skipped_windows,
                median_local_ms=dict(
                    zip(
                        ("contacts", "osnet", "association"),
                        np.median(worker.stages, axis=0).round(2).tolist(),
                    )
                )
                if worker.stages
                else {},
                local_only_observations=sum(
                    len(row["local_only"]) for row in worker.rows
                ),
                observed_views=sum(len(row["source_frames"]) for row in worker.rows),
                camera_fps=round(
                    sum(sum(s.counts.values()) for s in lanes)
                    / len(sources)
                    / opts.seconds,
                    2,
                ),
                viewer_updates=worker.refreshes,
                updates_per_second=round(len(worker.rows) / opts.seconds, 2),
                median_update_ms=round(float(np.median(worker.timings)), 1)
                if worker.timings
                else None,
                streams={s.name: s.stats() for s in lanes},
                **delivery_metrics(worker.rows, worker.timings, sources, opts.seconds),
            )
            (root / "live-stats.json").write_text(json.dumps(stats, indent=2))
            (root / "tracks.json").write_text(json.dumps(worker.rows))
        if not worker.rows or any(not min(s.counts.values()) for s in lanes):
            raise SystemExit("Missing camera results. Check live-stats.json.")
        print(
            f"{'Benchmark jobs' if bounded else 'Previews'} stopped. Mean matched FPS {sum(sum(s.counts.values()) for s in lanes) / len(sources) / opts.seconds:.2f}, "
            f"{stats['updates_per_second']} live updates/s. See {root}/live-stats.json"
        )
