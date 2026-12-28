"""Forward-only Camera Lab association. Each update is a synchronized set of current detections."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from labinputs.detector import plane
from tracking import Hit, Track

from .offline import cameras, inputs
from .people import unit


@dataclass
class Cluster:
    xy: np.ndarray
    score: float
    members: list
    feature: np.ndarray | None


def clusters(observations, vehicle):
    """Project, rank, and fuse a single time slice, retaining one vote per camera."""
    if not observations:
        return []
    observations.sort(key=lambda sample: -sample[1])
    dist = cdist([p for p, _, _ in observations], [p for p, _, _ in observations])
    radius = 0.29 if vehicle else 0.128
    used = np.zeros(len(observations), bool)
    result = []
    for i, (_, score, _) in enumerate(observations):
        if used[i]:
            continue
        neighbors = np.flatnonzero((dist[i] < radius) & ~used)
        used[neighbors] = True
        group = {}
        for j in neighbors:
            obs = observations[j]
            group.setdefault(obs[2].camera, obs)
        weights = np.exp([6 * (v - score) for _, v, _ in group.values()])
        xy = weights @ np.stack([p for p, _, _ in group.values()]) / weights.sum()
        hits = [h for _, _, h in group.values()]
        feats = [
            w * h.descriptor for w, h in zip(weights, hits) if h.descriptor is not None
        ]
        bonus = (
            min(0.20, 0.12 * (len(hits) - 1))
            if vehicle
            else min(0.25, 0.14 * (len(hits) - 1))
        )
        result.append(
            Cluster(
                xy, score + bonus, hits, unit(np.sum(feats, axis=0)) if feats else None
            )
        )
    return result


class _Path:
    def __init__(self, number, vehicle, t, *, stabilize_people):
        self.stabilize = stabilize_people and not vehicle
        self.number = number
        self.vehicle = vehicle
        self.start = t
        self.history = deque(maxlen=241)
        self.velocity = np.zeros(2)
        self.feature = None
        self.confirmed = False
        self.members = []
        self.cab = None
        self.last_cab = None
        self.support = deque(maxlen=121)
        self.last_seen = None

    def apply(self, obs, t, *, inferred=False):
        if not inferred:
            self.last_seen = t
        self.members = obs.members
        point = obs.xy
        if self.stabilize and self.cab is None and self.history:
            # Predict only across short gaps. Use elapsed seconds so changing
            # cadence does not give each noisy floor contact the same weight.
            dt = t - self.time
            if dt < 0.5:
                weight = dt / (dt + 0.22)
                predicted = self.xy + self.velocity * dt
                point = predicted * (1 - weight) + point * weight
        self.history.append((t, point, obs.score, len(obs.members)))
        while self.history[0][0] < t - 4:
            self.history.popleft()
        window = 0.57 if self.vehicle else 0.67
        first = next((r for r in self.history if r[0] >= t - window), self.history[0])
        top = 0.42 if self.vehicle else 0.276
        self.velocity = np.clip(
            (obs.xy - first[1]) / max(0.33, t - first[0]), -top, top
        )
        if obs.feature is not None:
            self.feature = (
                obs.feature
                if self.feature is None
                else unit(0.83 * self.feature + 0.17 * obs.feature)
            )
        if not self.confirmed:
            recent = [r for r in self.history if t - r[0] <= 1.65]
            multi = sum(n > 1 for _, _, _, n in recent)
            score = sum(q for _, _, q, _ in recent) / len(recent)
            threshold = 0.70 if self.vehicle else 0.685
            if self.stabilize:
                # Still require repeated evidence spanning at least 450 ms.
                threshold = 0.63
            # Short warm-up in place of full-path retrospective quality checks.
            self.confirmed = (
                len(recent) >= 2
                and t - recent[0][0] >= 0.14
                and (
                    (multi >= 2 and score >= 0.54)
                    or (score >= threshold and t - recent[0][0] >= 0.45)
                )
            )

    @property
    def xy(self):
        return self.history[-1][1]

    @property
    def time(self):
        return self.history[-1][0]

    def output(self, t, height):
        for h in self.members:
            h.identity = self.number
        # Return independent arrays. A later update must never revise an emitted position.
        tr = Track(
            self.number,
            self.vehicle,
            self.xy * height,
            None if self.feature is None else self.feature.copy(),
            t,
            self.velocity * height,
            [(u, p * height) for u, p, _, _ in self.history],
        )
        tr.inferred = self.last_seen < t
        return tr


class LiveTracker:
    """Causal tracker. Call update once per strictly increasing timestamp in seconds."""

    def __init__(
        self,
        rig,
        appearance=True,
        *,
        forklift_anchor_weight=0.27,
        stabilize_people=True,
    ):
        self.stabilize_people = stabilize_people
        if not 0 <= forklift_anchor_weight <= 1:
            raise ValueError("Forklift anchor weight must be in [0, 1]")
        self.forklift_anchor_weight = forklift_anchor_weight
        self.cameras = {f"F{int(c['cam']):02d}": c for c in cameras(rig)}
        if not self.cameras:
            raise ValueError("At least one camera required")
        self.height = float(np.median([c["C"][2] for c in self.cameras.values()]))
        if not np.isfinite(self.height) or self.height <= 0:
            raise ValueError("Invalid camera height")
        self.appearance = appearance
        self.last_time = -np.inf
        self.next_id = 1
        self.paths = [[], []]

    def _project(self, hits):
        by_cam = defaultdict(list)
        for hit in hits:
            hit.identity = 0
            by_cam[hit.camera].append(hit)
        output = [[], []]
        for key, group in by_cam.items():
            cam = self.cameras[key]
            cen = np.asarray(cam["C"])[:2] / self.height
            centers = (
                plane(cam, np.asarray([h.pixel for h in group], float)) / self.height
            )
            for h, center in zip(group, centers):
                foot = np.asarray(h.xy) / self.height
                if h.vehicle:
                    m = float(getattr(h, "motion", 0.0))
                    if h.score <= 0.44 or (m <= 0.055 and h.score <= 0.63):
                        continue
                    rad = np.linalg.norm(foot - cen)
                    prior = cen + 0.84 * (center - cen)
                    w = self.forklift_anchor_weight
                    xy = w * foot + (1 - w) * prior
                    q = (
                        h.score
                        + 0.13 * min(m * 5, 1)
                        - 0.07 * rad
                        - 0.095 * (m < 0.045)
                    )
                    if rad < 3.30 and q > 0.42:
                        if hasattr(h, "motion_offset"):
                            xy = xy + h.motion_offset
                        output[1].append((xy, q, h))
                else:
                    prior = cen + 0.88 * (center - cen)
                    xy = 0.74 * foot + 0.26 * prior
                    rad = np.linalg.norm(xy - cen)
                    q = (
                        h.score
                        - 0.09 * rad
                        - 0.27 * min(0.5, np.linalg.norm(foot - prior))
                    )
                    # At grazing angles small pixel errors displace feet by meters.
                    # Require stronger evidence there before fusing with a nearer view.
                    threshold = 0.38 if self.stabilize_people and rad >= 2.6 else 0.265
                    if rad < 3.25 and q > threshold:
                        if hasattr(h, "motion_offset"):
                            xy = xy + h.motion_offset
                        output[0].append((xy, q, h))
        return clusters(output[0], False), clusters(output[1], True)

    def _match(self, obs, t, vehicle):
        paths = self.paths[int(vehicle)]
        # Retain quiet paths for reacquisition, but never emit absent stationary workers.
        ttl = 3.0 if vehicle else 11 / 6
        paths[:] = [
            p
            for p in paths
            if p.cab is not None
            or t - p.time <= ttl
            or (
                p.stabilize
                and p.confirmed
                and t - p.time <= 3
                and np.linalg.norm(p.velocity) > 0.085
            )
            or (p.confirmed and t - p.time < 12 and np.linalg.norm(p.velocity) < 0.04)
        ]
        movable = [p for p in paths if p.cab is None]
        used = set()
        if movable and obs:
            dt = np.array([t - p.time for p in movable])[:, None]
            x = np.stack([p.xy for p in movable])
            v = np.stack([p.velocity for p in movable])
            pts = np.stack([a.xy for a in obs])
            q = np.array([a.score for a in obs])[None, :]
            cur = cdist(x, pts)
            if vehicle:
                pred = x + v * np.minimum(19 / 30, dt)
                dist = 0.78 * cdist(pred, pts) + 0.22 * cur
                cost = dist + 0.03 * dt - 0.035 * q
                gate = 0.182 + 0.15 * dt
            else:
                pred = x + v * np.minimum(1.0, dt)
                dist = 0.77 * cdist(pred, pts) + 0.23 * cur
                cost = dist + 0.036 * dt - 0.028 * q
                gate = 0.088 + 0.144 * dt
                if self.appearance:
                    ii = [i for i, p in enumerate(movable) if p.feature is not None]
                    jj = [i for i, o in enumerate(obs) if o.feature is not None]
                    if ii and jj:
                        sim = (
                            np.stack([movable[i].feature for i in ii])
                            @ np.stack([obs[j].feature for j in jj]).T
                        )
                        cost[np.ix_(ii, jj)] += np.clip(0.72 - sim, -0.22, 0.55) * (
                            0.10 + 0.054 * dt[ii]
                        )
            # Weak continuity cue within a view. Never bypass the geometry gate,
            # share IDs across cameras, or let one tracker outvote other views.
            owners = {
                (h.camera, h.local_id): i
                for i, path in enumerate(movable)
                if t - path.time <= 0.5
                for h in path.members
                if getattr(h, "local_id", None) is not None
            }
            if owners:
                for j, cluster in enumerate(obs):
                    matches = {
                        owners[(h.camera, h.local_id)]
                        for h in cluster.members
                        if (h.camera, getattr(h, "local_id", None)) in owners
                    }
                    if len(matches) == 1:
                        cost[matches.pop(), j] -= 0.02
            invalid = np.where(dt > ttl, cur > 0.084, dist > gate)
            if self.stabilize_people and not vehicle:
                # Beyond the normal timeout only reconnect a walking track to
                # a strong contact near its extrapolated position. No gap filling.
                walking = (dt > ttl) & (np.linalg.norm(v, axis=1)[:, None] > 0.085)
                if walking.any():
                    off_course = cdist(x + v * dt, pts) > 0.20
                    invalid = np.where(
                        walking, off_course | (cur > 0.85) | (q < 0.50), invalid
                    )
            cost[invalid] = 99
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1:
                    movable[i].apply(obs[j], t)
                    used.add(j)
        limit = 0.3654 if vehicle else 0.154
        for j, a in enumerate(obs):
            if j in used or a.score < (0.675 if vehicle else 0.53):
                continue
            if any(
                (p.xy[0] - a.xy[0]) ** 2 + (p.xy[1] - a.xy[1]) ** 2 < limit**2
                for p in paths
                if t - p.time < 0.33
            ):
                continue
            p = _Path(self.next_id, vehicle, t, stabilize_people=self.stabilize_people)
            self.next_id += 1
            p.apply(a, t)
            paths.append(p)

    def _driver_candidate(self, driver, obs, t):
        """A dormant cab association must yield to a nearby walking track."""
        if driver.feature is not None and obs.feature is not None:
            if driver.feature @ obs.feature < 0.4:
                return False
        for path in self.paths[0]:
            dt = t - path.time
            if path.confirmed and path.cab is None and dt <= 1:
                offset = obs.xy - (path.xy + path.velocity * dt)
                if np.linalg.norm(offset) < 0.088 + 0.144 * dt:
                    return False
        return True

    def _cab(self, people, t):
        # Only infer an operator after repeated person evidence alongside a moving vehicle.
        trucks = [p for p in self.paths[1] if p.confirmed and p.time == t]
        by_id = {p.number: p for p in trucks}
        known_trucks = {p.number for p in self.paths[1]}
        # Remove dormant driver paths before ordinary pedestrian matching.
        # Otherwise the stationary-path grace period can prolong a stale ID.
        self.paths[0][:] = [
            p
            for p in self.paths[0]
            if not (p.stabilize and p.cab is not None and t - p.last_cab > 16)
        ]
        occupied = set()
        remaining = list(people)
        for p in self.paths[0]:
            if p.cab is None:
                continue
            # Remember an established driver through a longer occlusion only
            # while its truck is tracked. Stop emitting inferred occupants at 6 s.
            hidden = t - p.last_cab
            if hidden > 6 and (not p.stabilize or p.cab not in known_trucks):
                p.cab = None
                continue
            truck = by_id.get(p.cab)
            if truck is None:
                continue
            occupied.add(p.cab)
            near = [o for o in remaining if np.linalg.norm(o.xy - truck.xy) < 0.176]
            if hidden > 6:
                near = [
                    o
                    for o in near
                    if np.linalg.norm(o.xy - truck.xy) < 0.116
                    and self._driver_candidate(p, o, t)
                ]
            else:
                remaining = [
                    o for o in remaining if np.linalg.norm(o.xy - truck.xy) >= 0.176
                ]
            if near:
                o = min(near, key=lambda ob: np.linalg.norm(ob.xy - truck.xy))
                if hidden > 6:
                    remaining = [
                        candidate for candidate in remaining if candidate is not o
                    ]
                p.last_cab = t
                p.apply(Cluster(truck.xy, o.score, o.members, o.feature), t)
            elif hidden <= 6:
                p.apply(Cluster(truck.xy, 0.0, [], None), t, inferred=True)
        self._match(remaining, t, False)
        free = [truck for truck in trucks if truck.number not in occupied]
        workers = [p for p in self.paths[0] if p.time == t and p.cab is None]
        if not free or not workers:
            return
        d = cdist([p.xy for p in free], [p.xy for p in workers])
        for i, j in zip(*linear_sum_assignment(np.where(d < 0.116, d, 10))):
            if d[i, j] >= 0.116:
                continue
            truck, p = free[i], workers[j]
            p.support.append((t, truck.number, truck.xy))
            samples = [
                (u, xy)
                for u, num, xy in p.support
                if num == truck.number and t - u <= 6
            ]
            if (
                p.confirmed
                and len(samples) >= 4
                and t - samples[0][0] >= 1.5
                and np.linalg.norm(np.ptp([r[1] for r in samples], axis=0)) >= 0.25
            ):
                p.cab = truck.number
                p.last_cab = t

    def update(self, hits, t):
        if not np.isfinite(t) or t <= self.last_time:
            raise ValueError("Timestamps must increase")
        self.last_time = t
        people, trucks = self._project(hits)
        self._match(trucks, t, True)
        self._cab(people, t)
        return [
            p.output(t, self.height)
            for paths in self.paths
            for p in paths
            if p.confirmed and p.time == t
        ]


def live_replay(rig, cache, appearance=True, *, past_motion=False):
    """Replay in order. Only set past_motion for causal (never full-clip) motion caches."""
    tracker = LiveTracker(rig, appearance)
    groups = defaultdict(list)
    for c, rows, motion, ix, vec, stride, size in inputs(
        rig, cache, appearance, causal=not past_motion
    ):
        name = f"F{int(c['cam']):02d}"
        if not len(rows):
            continue
        ticks = np.flatnonzero(rows[:, 0] % 5 == 0)
        if not len(ticks):
            continue
        xy = plane(c, rows[ticks, 5:7])
        vectors = dict(zip(ix, vec)) if appearance and vec is not None else {}
        for k, pos in zip(ticks, xy):
            a = rows[k]
            hit = Hit(
                name, bool(a[1]), a[3:5], pos, float(a[2]), descriptor=vectors.get(k)
            )
            if motion is not None:
                hit.motion = float(motion[k])
            groups[int(a[0])].append(hit)
    frames = [[] for _ in range(size)]
    for j in range(0, size, max(5, stride)):
        active = tracker.update(groups[j], j / 30)
        views = defaultdict(list)
        for hit in groups[j]:
            if hit.identity:
                views[hit.identity].append(int(hit.camera[1:]))
        frames[j] = [
            [
                p.identity,
                *p.xy.tolist(),
                0,
                None,
                0,
                sorted(views[p.identity]),
                "forklift" if p.vehicle else "person",
            ]
            for p in active
        ]
    return frames
