"""Schedule optional appearance lookups before live association."""

import numpy as np
from scipy.spatial.distance import cdist


class EventReID:
    """Request one crop per candidate across views, using only earlier track state."""

    def __init__(self):
        self.last = {}

    def select(self, tracker, hits, t, max_views, per_view):
        # Use the tracker's calibrated coordinates and deduplication. The second
        # projection in update() will pick up the newly computed descriptors.
        people, _ = tracker._project([h for h in hits if not h.vehicle])
        if not people:
            return {}
        paths = tracker.paths[0]
        if paths:
            dt = np.array([t - p.time for p in paths])
            pred = (
                np.stack([p.xy for p in paths])
                + np.stack([p.velocity for p in paths]) * np.minimum(dt, 1)[:, None]
            )
            distances = cdist([obs.xy for obs in people], pred)
            # A narrow prior is enough for scheduling. The tracker still makes
            # its own final assignment with the full geometry and appearance.
            gates = np.minimum(0.088 + 0.144 * dt, 0.22)
            valid = distances <= gates
            eligible = np.where(valid, distances, np.inf)
            plausible = valid & (
                (distances <= eligible.min(axis=1, keepdims=True) + 0.08)
                & (distances <= eligible.min(axis=0) + 0.08)
            )
            conflict = (plausible.sum(axis=1) > 1) | np.any(
                plausible & (plausible.sum(axis=0) > 1), axis=1
            )

        ranked = []
        for i, obs in enumerate(people):
            path = None
            if paths and valid[i].any():
                path = paths[eligible[i].argmin()]
            if path is None and obs.score < 0.53:
                continue  # Below the tracker's minimum score for a new person.
            age = t - self.last.get(path.number, -np.inf) if path else np.inf
            if path and conflict[i]:
                priority = 0
            elif path is None or path.feature is None:
                priority = 1
            elif t - path.time > 0.75 and age >= 1:
                priority = 2  # Reacquisition after a gap.
            elif age >= 5:
                priority = 3
            else:
                continue
            ranked.append((priority, -age, -obs.score, i))

        selected = {}
        for *_, i in sorted(ranked):
            for hit in sorted(people[i].members, key=lambda h: -h.score):
                if hit.camera not in selected and len(selected) >= max_views:
                    continue
                group = selected.setdefault(hit.camera, [])
                if len(group) < per_view:
                    group.append(hit)
                    break
        return selected

    def record(self, tracker, t):
        # Refresh only the path that actually received the descriptor after
        # association, including tentative tracks that have no public ID yet.
        self.last = {
            p.number: t
            if p.time == t and any(h.descriptor is not None for h in p.members)
            else self.last.get(p.number, -np.inf)
            for p in tracker.paths[0]
        }
