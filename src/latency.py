"""Summarize a WAREHOUSE_TRACE run locally without loading video or credentials."""

from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np


def rows(table):
    for r in table["rows"]:
        yield dict(zip(table["columns"], r, strict=True))


def quantiles(values):
    p = np.percentile(values, [50, 95, 99, 100])
    return dict(
        n=len(values),
        **{k: round(float(v), 3) for k, v in zip(("p50", "p95", "p99", "max"), p)},
    )


def summarize(root):
    uplinks = json.loads((root / "stream-trace.json").read_bytes())
    fusion = json.loads((root / "fusion-trace.json").read_bytes())
    data = defaultdict(list)
    times = defaultdict(list)
    pairs = defaultdict(dict)
    seen = set()
    arrivals = {}
    by_frame = defaultdict(list)
    sent = matched = 0
    streams = []

    def span(label, a, b):
        if a is not None and b is not None:
            data[label].append(1000 * (b - a))

    for i, u in enumerate(uplinks):
        frames = {r["frame"]: r for r in rows(u["frames"])}
        sent += len(frames)
        for f, r in frames.items():
            span("publisher_start", f / 30, r["prepare_s"])
            span("read_and_tile", r["prepare_s"], r["pixels_s"])
            span("encode", r["pixels_s"], r["encoded_s"])
            span("packetize_and_write", r["encoded_s"], r["tcp_write_s"])
            span("write_to_ack_sample", r["tcp_write_s"], r["tcp_ack_sample_s"])
        previous = None
        for r in rows(u["samples"]):
            if r["at_s"] >= 0:
                if previous is not None:
                    data["loop_poll_overrun"].append(
                        1000 * max(0, r["at_s"] - previous - 0.025)
                    )
                previous = r["at_s"]
            if r["at_s"] >= 0 and r["rtt_ms"] is not None:
                data["tcp_smoothed_rtt"].append(r["rtt_ms"])
        replies = defaultdict(list)
        for r in rows(u["results"]):
            f, lane = r["frame"], r["lane"]
            if f not in frames or (i, lane, f) in seen:
                continue
            seen.add((i, lane, f))
            matched += 1
            recv = r["receipt_s"]
            for name in u["lanes"][lane]:
                arrivals[name, f] = recv
            by_frame[f].append(recv)
            replies[lane].append(1000 * (recv - f / 30))
            span("source_to_reply", f / 30, recv)
            span("encoded_to_reply", frames[f]["encoded_s"], recv)
            span("json_parse", recv, r["parsed_s"])
            span("accept", r["parsed_s"], r["accepted_s"])
            if r.get("ws_rtt_s"):
                data["last_websocket_ping"].append(r["ws_rtt_s"] * 1000)
            latency = r["reported_ms"]
            if latency is None:
                continue
            data["processor_frame_to_result"].append(latency)
            data["outside_processor_after_encode"].append(
                (recv - frames[f]["encoded_s"]) * 1000 - latency
            )
            server = r["server_timestamp"]
            if server is not None and server > 1e12:
                server /= 1000
            if server is not None and abs(server - r["epoch_unix_s"]) < 86400:
                server -= r["epoch_unix_s"]
                # Remove a constant worker/client clock offset for each job.
                times[i, lane].append(
                    (server - latency / 1000 - frames[f]["encoded_s"], recv - server)
                )
            else:
                server = None
            pairs[i, f][lane] = (recv, server, latency)
        for lane, cameras in enumerate(u["lanes"]):
            streams.append(
                dict(
                    publisher=i,
                    lane=lane,
                    cameras=cameras,
                    source_to_reply_ms=quantiles(replies[lane])
                    if replies[lane]
                    else None,
                )
            )
    for group in times.values():
        for column, label in zip(
            zip(*group), ["before_processor_excess", "after_event_excess"]
        ):
            floor = float(np.percentile(column, 1))
            data[label].extend((v - floor) * 1000 for v in column)
    for group in pairs.values():
        if len(group) < 2:
            continue
        ordered = sorted(group.values(), key=lambda v: v[0])
        a, b = ordered[0], ordered[-1]
        span("same_upload_reply_gap", a[0], b[0])
        if a[1] is not None and b[1] is not None:
            data["same_upload_event_gap"].append(abs(a[1] - b[1]) * 1000)
    for group in by_frame.values():
        if len(group) >= 2:
            span("same_frame_reply_gap", min(group), max(group))
    live = {x["frame"]: x for x in json.loads((root / "tracks.json").read_bytes())}
    stats = json.loads((root / "live-stats.json").read_bytes())
    offset = stats["start"] * 30
    early = emitted = 0
    for r in rows(fusion):
        if r["emitted_s"] is None:
            continue
        emitted += 1
        if r["end"] is not None:
            span("window_close_to_selection", r["end"] / 30, r["select_s"])
            early += r["select_s"] < r["end"] / 30 + stats["pose_wait_ms"] / 1000
        if r["frame"] in live:
            source = live[r["frame"]]["source_frames"]
            used = [arrivals.get((cam, n - offset)) for cam, n in source.items()]
            if used and None not in used:
                span("last_used_reply_to_selection", max(used), r["select_s"])
        for label, left, right in [
            ("selection", "select_s", "submit_s"),
            ("worker_queue", "submit_s", "begin_s"),
            ("motion_and_projection", "begin_s", "detected_s"),
            ("appearance_selection", "detected_s", "reid_start_s"),
            ("reid", "reid_start_s", "reid_end_s"),
            ("global_tracking", "reid_end_s", "tracked_s"),
            ("worker_total", "begin_s", "emitted_s"),
            ("rerun_log", "display_start_s", "display_end_s"),
        ]:
            span(label, r[left], r[right])
        span("source_to_update", (r["frame"] - offset) / 30, r["emitted_s"])
        span("source_to_rerun_log", (r["frame"] - offset) / 30, r["display_end_s"])
    return dict(
        publishers=len(uplinks),
        transport=[u["transport"] for u in uplinks],
        streams=streams,
        published_frames=sent,
        unique_tagged_replies=matched,
        updates=emitted,
        early_windows=early,
        ms={k: quantiles(v) for k, v in data.items() if v},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path, nargs="?", default=Path("run"))
    print(json.dumps(summarize(ap.parse_args().directory), indent=2))
