"""Pack calibrated circles into the fixed square input of the hosted pose model."""

from copy import copy

import cv2 as cv
import numpy as np

from .cloudpose import decode_pose


class PoseLayout:
    """Each entry describes one detector image. Positions are in publisher pixels."""

    def __init__(self, effective_px, names):
        self.names = list(names)
        n = len(names)
        self.crop = None
        self.mask = None
        if effective_px == 341:
            # One image containing a 3 x 3 array.
            self.columns, self.rows, self.size, self.side = 1, 1, 1344, 448
            slots = [(x * 448, y * 448) for y in range(3) for x in range(3)]
        elif effective_px == 384:
            # The fifth circle fits in the space between the outer four.
            self.columns, self.rows, self.size, self.side = 2, 1, 960, 360
            slots = [(0, 0), (600, 0), (0, 600), (600, 600), (300, 300)]
            y, x = np.ogrid[:360, :360]
            self.mask = (((x - 179.5) ** 2 + (y - 179.5) ** 2 < 180**2) * 255).astype(
                "uint8"
            )
        elif effective_px == 512:
            self.columns, self.rows, self.size, self.side = 3, 1, 640, 320
            slots = [(0, 0), (320, 0), (0, 320), (320, 320)]
        elif effective_px == 640:
            # Center within a black border. One detector pass per camera.
            self.columns, self.rows, self.size, self.side = 3, 3, 480, 300
            slots = [(90, 90)]
        else:
            raise ValueError("Unsupported fisheye diameter")
        self.width = self.columns * self.size
        self.height = self.rows * self.size
        self.inputs = self.columns * self.rows
        self.regions = [
            (col * self.size + x, row * self.size + y)
            for row in range(self.rows)
            for col in range(self.columns)
            for x, y in slots
        ]
        if not 0 < n <= len(self.regions):
            raise ValueError(
                f"Layout {effective_px} supports up to {len(self.regions)} cameras per publisher"
            )
        self.regions = self.regions[:n]

    def split_jobs(self, lanes):
        """Let each job see just its own 5- or 4-camera image, sharing a clock."""
        if self.columns != 2 or len(lanes) != 2 or self.size != 960:
            raise ValueError("The two-job layout needs two squares")
        regions = dict(zip(self.names, self.regions, strict=True))
        for idx, lane in enumerate(lanes):
            group = copy(self)
            group.inputs = 1
            group.crop = idx
            group.names = lane.names
            group.regions = [
                (x % self.size + idx * self.size, y)
                for x, y in self.regions[: len(lane.names)]
            ]
            regions.update(zip(group.names, group.regions, strict=True))
            lane.layout = group
        self.regions = [regions[k] for k in self.names]

    def compose(self, images, qr):
        canvas = np.zeros((self.height, self.width, 3), np.uint8)
        s = self.side
        for (left, top), im in zip(self.regions, images, strict=True):
            if im is None:
                continue
            dest = canvas[top : top + s, left : left + s]
            if self.mask is None:
                cv.resize(im, (s, s), dst=dest)
            else:
                cv.copyTo(cv.resize(im, (s, s)), self.mask, dest)
        canvas[3:61, 3:61] = cv.resize(qr, (58, 58), interpolation=cv.INTER_NEAREST)[
            :, :, None
        ]
        return canvas

    def specification(self, model):
        from streams import specification
        from .cloudpose import pose_workflow

        spec = pose_workflow(specification(model, 1 if self.inputs == 1 else 2))
        for step in spec["steps"]:
            if step["name"] == "stamp":
                step.update(x_center=33, y_center=33, width=66, height=66)
            if step["name"] == "views":
                step.update(slice_width=self.size, slice_height=self.size)
        if self.crop is not None:
            spec["steps"].insert(
                2,
                dict(
                    name="pack",
                    type="roboflow_core/absolute_static_crop@v1",
                    images="$inputs.image",
                    x_center=(2 * self.crop + 1) * self.size // 2,
                    y_center=self.size // 2,
                    width=self.size,
                    height=self.size,
                ),
            )
            spec["steps"][-1]["images"] = "$steps.pack.crops"
        return spec

    def unpack(self, out):
        images = out if isinstance(out, list) else [out]
        if len(images) != self.inputs:
            raise ValueError("Unexpected number of pose outputs")
        # The service returns absolute publisher coordinates for all crop results.
        # Gate on the nearest disk center so padding and seams cannot create hits.
        side = self.side
        centers = np.asarray(self.regions) + side / 2
        groups = {name: [] for name in self.names}
        for tile in images:
            meta = tile["image"]
            if (meta["width"], meta["height"]) != (self.width, self.height):
                raise ValueError("Publisher was rescaled by the service")
            for p in tile["predictions"]:
                delta = centers - [p["x"], p["y"]]
                dist = (delta * delta).sum(axis=1)
                idx = int(np.argmin(dist))
                if not dist[idx] < (side / 2) ** 2:
                    continue
                left, top = self.regions[idx]
                hit = decode_pose(p, left, top, 1024 / side)
                if hit is not None:
                    groups[self.names[idx]].append(hit)
        return groups
