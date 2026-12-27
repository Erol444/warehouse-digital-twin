"""Causal floor-plane extrapolation. Predictions never enter association or Re-ID."""

import asyncio
from collections import deque
import json
import time


class FloorForecast:
    """Fit velocity from fresh positions in scene units using source times."""

    def __init__(self, *, history=0.65, ttl=1.5, horizon=1.0):
        if not (0 < history <= ttl <= 5 and 0 <= horizon <= ttl):
            raise ValueError("Invalid motion windows")
        self.history, self.ttl, self.horizon = history, ttl, horizon
        self.tracks = {}
        self.last = -1

    def observe(self, row):
        t = row["frame"] / 30
        if t <= self.last:
            raise ValueError("Out-of-order measurement")
        self.last = t
        for key in list(self.tracks):
            if t - self.tracks[key][-1][0] > self.ttl:
                del self.tracks[key]
        # A short async bridge is a projection of an older observation.
        # Re-ingesting it would falsely refresh both the velocity fit and TTL.
        held = set(row.get("bridged_ids", ()))
        for tr in row["tracks"]:
            if tr["id"] in held:
                continue
            key = tr["kind"], tr["id"]
            samples = self.tracks.setdefault(key, deque(maxlen=32))
            while samples and t - samples[0][0] > self.history:
                samples.popleft()
            samples.append((t, *tr["xy"], tr.get("inferred", False)))

    def at(self, t):
        if t < self.last:
            raise ValueError("Cannot read future measurements")
        result = []
        for (kind, identity), samples in self.tracks.items():
            source, x, y, inferred = samples[-1]
            age = t - source
            if age > self.ttl:
                continue
            mean = sum(s[0] for s in samples) / len(samples)
            denom = sum((s[0] - mean) ** 2 for s in samples)
            if denom > 1e-12:
                factor = min(self.horizon, age) / denom
                x += factor * sum((s[0] - mean) * s[1] for s in samples)
                y += factor * sum((s[0] - mean) * s[2] for s in samples)
            result.append(
                dict(
                    kind=kind,
                    id=identity,
                    xy=[x, y],
                    source_frame=round(source * 30),
                    age_ms=round(1000 * age, 2),
                    inferred=inferred,
                    is_predicted=age > 0,
                )
            )
        return result


async def stream(rows, path, *, epoch, seconds, start, hz):
    """Emit separate current-time estimates. Drop late ticks instead of backfilling."""
    model = FloorForecast()
    index = tick = 0
    with path.open("w", buffering=1) as out:
        while tick < seconds * hz:
            await asyncio.sleep(max(0, epoch + tick / hz - time.monotonic()))
            elapsed = time.monotonic() - epoch
            if elapsed >= seconds:
                break
            tick = max(tick, int(elapsed * hz))
            while index < len(rows) and rows[index]["wall_seconds"] <= elapsed:
                model.observe(rows[index])
                index += 1
            out.write(
                json.dumps(
                    dict(
                        tick=tick,
                        wall_seconds=elapsed,
                        tracks=model.at(start + elapsed),
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
            tick += 1
