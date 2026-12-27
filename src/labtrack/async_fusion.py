"""Causal ingestion of late camera results and short, output-only track holds."""

import numpy as np
from scipy.spatial.distance import cdist

from tracking import Track


class AsyncFusion:
    """Consume each camera tag at most once, including late tags from earlier windows."""

    def __init__(self, max_age_ms=333, *, rate=30):
        if not 167 <= max_age_ms <= 1000:
            raise ValueError("Fusion age must be between 167 and 1000 ms")
        self.max_age_ms = max_age_ms
        self.rate = rate
        self.latest = {}
        self.pending = {}
        self.stats = dict(
            accepted_views=0,
            late_views=0,
            expired_views=0,
            superseded_views=0,
            duplicate_views=0,
        )

    def take(self, senders, end, width):
        """Select the latest unseen sample per camera, with a real current clock tick."""
        oldest = end - 1 - self.max_age_ms * self.rate // 1000
        for camera, sample in list(self.pending.items()):
            if sample[0] < oldest:
                del self.pending[camera]
                self.stats["expired_views"] += 1
        for sender in senders:
            while sender.results and sender.results[0][0] < end:
                frame, row = sender.results.popleft()
                for camera, sample in row.items():
                    if sample[0] != frame:
                        raise ValueError("Camera time disagrees with result tag")
                    if frame <= self.latest.get(camera, -1):
                        self.stats["duplicate_views"] += 1
                        continue
                    self.latest[camera] = frame
                    if frame < oldest:
                        self.stats["expired_views"] += 1
                        continue
                    if camera in self.pending:
                        self.stats["superseded_views"] += 1
                    self.pending[camera] = sample

        # A batch consisting entirely of late packets cannot advance the source
        # clock. Retain it until fresh evidence, a newer tag or the age bound.
        index = max((v[0] for v in self.pending.values()), default=-1)
        if index < end - width:
            return None
        items, self.pending = self.pending, {}
        self.stats["accepted_views"] += len(items)
        self.stats["late_views"] += sum(v[0] < end - width for v in items.values())
        return index, items


def align_delayed(tracker, hits, t):
    """Advance late floor measurements using unambiguous, previously confirmed paths.

    The camera pixels, original contact, appearance crops and camera calibration
    remain unchanged. Offsets use the tracker's camera-height-normalized units.
    """
    for vehicle, paths in enumerate(tracker.paths):
        group = [h for h in hits if h.vehicle == vehicle and h.source_time < t]
        recent = [p for p in paths if p.confirmed and t - p.time <= 1.0]
        if not group or not recent:
            continue
        xy = np.stack([p.xy for p in recent])
        velocity = np.stack([p.velocity for p in recent])
        times = np.array([p.time for p in recent])
        starts = np.array([p.start for p in recent])
        gate = 0.18 if vehicle else 0.1
        for h in group:
            # Match at capture time, then compensate only the delay. An
            # ambiguous crossing should never borrow a neighbor's velocity.
            prior = xy + velocity * (h.source_time - times)[:, None]
            distances = cdist([np.asarray(h.xy) / tracker.height], prior)[0]
            distances[starts > h.source_time] = np.inf
            i = distances.argmin()
            if distances[i] > gate:
                continue
            if np.count_nonzero(distances < distances[i] + 0.035) == 1:
                h.motion_offset = velocity[i] * (t - h.source_time)


def bridge_tracks(tracker, tracks, t, max_age_ms):
    """Fill short gaps for confirmed identities without feeding predictions back."""
    result = list(tracks)
    for paths in tracker.paths:
        for path in paths:
            if not path.confirmed or path.time >= t or not path.members:
                continue
            observed = max(getattr(h, "source_time", path.time) for h in path.members)
            if (t - observed) * 1000 > max_age_ms + 1e-6:
                continue
            xy = (path.xy + (t - path.time) * path.velocity) * tracker.height
            # Do not draw a ghost beside a nearby reacquired identity.
            radius = (0.18 if path.vehicle else 0.08) * tracker.height
            if any(
                tr.vehicle == path.vehicle and np.linalg.norm(tr.xy - xy) < radius
                for tr in result
            ):
                continue
            held = Track(
                path.number,
                path.vehicle,
                xy,
                None,
                t,
                path.velocity * tracker.height,
                [(u, p * tracker.height) for u, p, _, _ in path.history],
            )
            held.inferred = True
            result.append(held)
    return result
