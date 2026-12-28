"""Opt-in timing probes. No packets, image data, URLs, job IDs or predictions are saved."""

import asyncio
from collections import deque
from datetime import datetime
import socket
import struct
import sys
import time

import orjson


def tcp_info(sock):
    """Darwin tcp_connection_info includes outstanding bytes (also in flight)."""
    if sys.platform != "darwin" or sock is None:
        return None, None, None
    try:
        data = sock.getsockopt(socket.IPPROTO_TCP, 0x106, 112)
        return tuple(
            struct.unpack_from(fmt, data, pos)[0]
            for pos, fmt in [(32, "=I"), (44, "=I"), (72, "=Q")]
        )
    except (OSError, struct.error, AttributeError):
        return None, None, None


def number(x):
    return x if type(x) in (int, float) else None


def timestamp(x):
    if isinstance(x, str):
        try:
            stamp = datetime.fromisoformat(x.replace("Z", "+00:00"))
            if stamp.tzinfo:
                return stamp.timestamp()
        except (ValueError, OverflowError, OSError):
            pass
    return number(x)


class Trace:
    def __init__(self, lanes):
        self.lanes = lanes
        self.transport = "unknown"
        self.frames = []
        self.events = []
        self.samples = []
        self.total = 0
        self.pending = deque()
        self.origin = None
        self.by_pts = {}
        self.epoch = None
        self.candidates = []
        self.metadata = {}
        self.task = None

    def frame(self, pts, index, epoch, start, ready, encoded, size):
        # H264 packets on this path use 90 kHz PTS, with a random RTP offset.
        if not self.by_pts and self.origin is None:
            self.first_pts = pts
        self.by_pts[pts] = None
        if index is not None and epoch is not None:
            self.epoch = epoch
            row = [
                index,
                start - epoch,
                ready - epoch if ready else None,
                encoded - epoch,
                size,
                None,
                None,
                None,
            ]
            self.frames.append(row)
            self.by_pts[pts] = row

    def sent(self, data, writer):
        self.total += len(data) + 2
        # SRTP leaves RTP timestamps and end-of-access-unit markers visible.
        if len(data) < 12 or data[0] >> 6 != 2 or data[1] < 224 or not self.by_pts:
            return
        ts = int.from_bytes(data[4:8], "big")
        if self.origin is None:
            self.origin = (ts - self.first_pts) & 0xFFFFFFFF
        row = self.by_pts.pop((ts - self.origin) & 0xFFFFFFFF, None)
        if row is not None:
            row[5] = time.monotonic() - self.epoch
            row[6] = writer.transport.get_write_buffer_size()
            self.pending.append((self.total, row))

    def sample(self, writer, now):
        queued = writer.transport.get_write_buffer_size()
        outstanding, rtt, resent = tcp_info(writer.get_extra_info("socket"))
        self.samples.append([now, self.total, queued, outstanding, rtt, resent])
        if outstanding is not None and self.epoch is not None:
            # First sample by which the TCP peer has acknowledged the full frame.
            # This is NOT proof of ingestion or decoding by a cloud worker.
            acked = self.total - queued - outstanding
            while self.pending and self.pending[0][0] <= acked:
                self.pending.popleft()[1][7] = now - self.epoch

    async def poll(self, writer):
        while not writer.is_closing():
            self.sample(writer, time.monotonic())
            await asyncio.sleep(0.025)

    def result(self, lane, msg, t, decoded, length, ping_s=None):
        res = msg["result"]
        if not isinstance(res, dict):
            return
        if not self.metadata:
            # Record names of timing fields only, never their free-form values.
            self.metadata = {
                k: [
                    x
                    for x in data
                    if x.isidentifier()
                    and x.lower().endswith(
                        ("ms", "at", "time", "timestamp", "duration")
                    )
                ]
                for k, data in [("event", msg), ("result", res)]
            }
        if self.epoch is None:
            return
        preds = ((res.get("outputs") or {}).get("clock") or {}).get("predictions") or []
        key = next(
            (
                s
                for p in preds
                if len(s := str(p.get("data", ""))) == 8 and s.isdecimal()
            ),
            None,
        )
        now = time.monotonic()
        server = timestamp(res.get("timestamp"))
        self.events.append(
            [
                lane,
                int(key) - 1 if key else None,
                number(msg.get("seq")),
                number(res.get("frameId")),
                t - self.epoch,
                decoded - self.epoch,
                now - self.epoch,
                length,
                number(res.get("latencyMs")),
                server,
                time.time() - (now - self.epoch),
                number(ping_s),
            ]
        )

    def export(self):
        base = self.epoch if self.epoch is not None else 0
        return dict(
            lanes=self.lanes,
            transport=self.transport,
            candidates=self.candidates,
            metadata=self.metadata,
            frames=dict(
                columns="frame prepare_s pixels_s encoded_s bytes tcp_write_s write_buffer_bytes tcp_ack_sample_s".split(),
                rows=self.frames,
            ),
            samples=dict(
                columns="at_s total_written_bytes write_buffer_bytes outstanding_bytes rtt_ms retransmit_bytes".split(),
                rows=[[t - base, *x] for t, *x in self.samples] if base else [],
            ),
            results=dict(
                columns="lane frame seq cloud_frame_id receipt_s parsed_s accepted_s bytes reported_ms server_timestamp epoch_unix_s ws_rtt_s".split(),
                rows=self.events,
            ),
        )


def attach(stack, root, senders):
    traces = []
    for sender in senders:
        probe = Trace([list(lane.names) for lane in sender.lanes])
        traces.append(probe)
        sender.probe = probe
        for i, lane in enumerate(sender.lanes):
            lane.probe = probe
            lane.probe_lane = i

    def save():
        (root / "stream-trace.json").write_bytes(
            orjson.dumps([p.export() for p in traces])
        )

    stack.callback(save)
