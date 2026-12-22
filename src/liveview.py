"""Streaming Rerun sink. Use a single writer thread for this class."""

from pathlib import Path

import rerun as rr

from display import DisplayState
from viewer import blueprint, feed, headings, static, world


class LiveView:
    """Write live detections to the Rerun viewer, or to live.rrd in headless mode."""

    def __init__(self, run, rig, cams, no_viewer=False, custom_site=False):
        self.cams = list(cams)
        self.rig = {int(c.get("cam", i)): c for i, c in enumerate(rig)}
        if not self.cams or not all(int(c[1:]) in self.rig for c in self.cams):
            raise ValueError("Select at least one calibrated camera for display")
        self.state = DisplayState()
        self.last_frame = {}
        self.closed = False
        self.showing = not no_viewer
        run = Path(run)
        layout = blueprint(self.cams, site=rig if custom_site else None, live=True)
        rr.init("Warehouse live", strict=True)
        if no_viewer:
            run.mkdir(parents=True, exist_ok=True)
            rr.save(run / "live.rrd", default_blueprint=layout)
        else:
            rr.spawn(default_blueprint=layout, hide_welcome_screen=True)
        static(rig, run=run, custom_site=custom_site)
        # Hide the static actor meshes until the tracker confirms a path.
        rr.set_time("shift", duration=0.0)
        world([], {})

    def update(self, t, tracks, images, groups, poses=None):
        """Log one emitted tick, using 1024px JPEG or BGR frames and per-camera Hit and Pose lists."""
        if self.closed:
            raise RuntimeError("LiveView is closed")
        rr.set_time("shift", duration=t)
        poses = poses or {}
        for name in self.cams:
            if name in images:
                visible = [h for h in groups.get(name, ()) if h.identity]
                estimates = [p for p in poses.get(name, ()) if p.hit.identity]
                hits, fitted, previous = self.state.camera(name, t, visible, estimates)
                shown = feed(name, images[name], hits, fitted, previous)
                self.state.labels[name] = (t, shown)
                self.last_frame[name] = t
            elif name in self.last_frame and t - self.last_frame[name] > 2:
                # A disconnected camera must not display stale detections indefinitely.
                rr.log("fisheyes/" + name, rr.Clear(recursive=True))
                self.state.clear(name)
                del self.last_frame[name]
        current = [p for group in poses.values() for p in group if p.hit.identity]
        world(*self.state.world(t, tracks, headings(self.rig, current)))
        if self.showing:
            # Flush once per complete camera + world tick, rather than letting
            # the SDK present several track updates together every ~200 ms.
            rr.get_data_recording().flush(timeout_sec=0)

    def close(self):
        if not self.closed:
            rr.disconnect()
            self.closed = True
