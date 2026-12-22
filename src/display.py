"""Short causal display buffers. Never feed these estimates back into tracking."""

from dataclasses import replace
from math import exp

import numpy as np


class DisplayState:
    """Maintain independent, time-based histories for the floor and each camera."""

    def __init__(self):
        self.floor = {}
        self.cameras = {}
        self.labels = {}

    def world(self, t, tracks, directions):
        floor = self.floor
        for tr in tracks:
            key = tr.identity
            prev = floor.get(key)
            history = []
            facing = np.array([1.0, 0.0])
            xy = tr.xy
            if prev and 0 < t - prev[0] < 0.5:
                last, old, facing = prev
                alpha = 1 - exp(-(t - last) / 0.11)
                xy = old.xy + alpha * (xy - old.xy)
                history = [v for v in old.trail if t - v[0] <= 3]
            else:
                alpha = 1
            delta = directions.get(key, tr.velocity)
            speed = np.linalg.norm(delta)
            if speed > (0.06 if key in directions else 0.28):
                vec = delta / speed
                # Hold the last measured truck orientation during a brief pose gap.
                if not tr.vehicle or key in directions or not history:
                    mixed = facing + alpha * (vec - facing)
                    facing = mixed / max(1e-6, np.linalg.norm(mixed))
            history.append((t, xy))
            shown = replace(tr, xy=xy, trail=history)
            floor[key] = (t, shown, facing)
        self.floor = {k: v for k, v in floor.items() if t - v[0] <= 0.20}
        return [v[1] for v in self.floor.values()], {
            k: v[2] for k, v in self.floor.items()
        }

    def clear(self, name):
        self.cameras.pop(name, None)
        self.labels.pop(name, None)

    def camera(self, name, t, hits, poses):
        state = self.cameras.setdefault(name, {})
        fitted = {p.hit.identity: p for p in poses}
        for hit in hits:
            key = hit.identity
            if not key:
                continue
            pose = fitted.get(key)
            prev = state.get(key)
            count = 1
            if prev and 0 < t - prev[0] <= 0.20:
                last, old, old_pose, count = prev
                count += 1
                a = 1 - exp(-(t - last) / 0.060)
                hit = replace(hit, pixel=old.pixel + a * (hit.pixel - old.pixel))
                if pose is not None and old_pose is not None:
                    pose = replace(pose, xy=old_pose.xy + a * (pose.xy - old_pose.xy))
            state[key] = (t, hit, pose, count)
        self.cameras[name] = {k: v for k, v in state.items() if t - v[0] <= 0.16}
        # Suppress one-frame IDs at video rates, preserve slow viewers' updates.
        previous, visible = self.labels.get(name, (None, set()))
        active = [
            v
            for v in self.cameras[name].values()
            if v[3] >= 3
            or previous is None
            or t - previous > 0.10
            or v[1].identity in visible
        ]
        return (
            [v[1] for v in active],
            [v[2] for v in active if v[2] is not None],
            visible,
        )
