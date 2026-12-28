"""OSNet request scheduling with a real tracker and no cloud requests."""

import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from demo import arguments
from labtrack import LiveTracker
from labtrack.reid import EventReID
from labtrack.test_tracker import hits, rig
from live import Fusion


def observations(x, truck=False):
    group = hits(x, truck)
    for hit in group:
        hit.descriptor = None
    return group


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tracker = LiveTracker(rig())
        self.policy = EventReID()

    def observe(self, t, group, views=4, crops=4):
        selected = self.policy.select(self.tracker, group, t, views, crops)
        for batch in selected.values():
            for hit in batch:
                hit.descriptor = np.array([1.0, 0.0])
        self.tracker.update(group, t)
        self.policy.record(self.tracker, t)
        return [hit for batch in selected.values() for hit in batch]

    def test_one_view_per_person_and_refresh(self):
        group = observations(0) + observations(3, True)
        group[0].score -= 0.1
        chosen = self.observe(0.0, group)
        self.assertEqual(len(chosen), 1)
        self.assertIs(chosen[0], group[1])
        for i in range(1, 10):
            self.assertFalse(self.observe(i * 0.5, observations(0)))
        self.assertEqual(len(self.observe(5.0, observations(0))), 1)
        self.assertFalse(self.observe(5.5, observations(0)))
        self.assertEqual(len(self.observe(6.5, observations(0))), 1)
        self.assertFalse(self.observe(20.0, []))
        self.assertEqual(self.policy.last, {})

    def test_ambiguous_observations_before_refresh(self):
        self.observe(0.0, observations(0))
        self.observe(0.2, observations(0))
        self.assertEqual(
            len(self.observe(0.5, observations(-0.6) + observations(0.6))), 2
        )

    def test_crop_and_camera_budget(self):
        group = observations(0) + observations(2) + observations(4)
        self.assertEqual(len(self.observe(0.0, group, views=1, crops=1)), 1)
        seen = self.observe(
            0.2, observations(0) + observations(2) + observations(4), views=2, crops=1
        )
        self.assertEqual(len(seen), 2)
        self.assertEqual(len({h.camera for h in seen}), 2)

    @patch.dict("os.environ", ROBOFLOW_API_KEY="unused")
    def test_cpu_only_cloud_pose_counts_actual_crops(self):
        names = ["F00", "F01"]
        cameras = [dict(c, D=[0.0] * 4) for c in rig()]
        rgb = np.zeros((1024, 1024, 3), np.uint8)
        center = np.array([512.0, 512.0])
        result = (False, center, center, 0.96, np.tile(center, (17, 1)))
        cli = [
            "warehouse",
            "--cloud-pose",
            "--model-id",
            "model/1",
            "--live-backend",
            "cpu",
            "--no-viewer",
        ]
        for extra, expected in ((["--reid-policy", "periodic"], 4), ([], 1)):
            with (
                patch.object(sys, "argv", cli + extra),
                patch("live.LiveView"),
                tempfile.TemporaryDirectory() as root,
            ):
                opts = arguments()
                fusion = Fusion(opts, cameras, names, Path(root))
                try:
                    self.assertIsNone(fusion.pose)
                    self.assertIsNone(fusion.detector.contact)
                    self.assertEqual(
                        fusion.detector.reid.get_providers(), ["CPUExecutionProvider"]
                    )
                    for i in (0, 10):
                        fusion.update(
                            i,
                            {name: (i, rgb, [result]) for name in names},
                            time.monotonic(),
                            [],
                        )
                    self.assertEqual(fusion.reid_embeddings, expected)
                    self.assertEqual(fusion.reid_batches, 2 if extra else 1)
                    self.assertEqual(len(fusion.rows[-1]["tracks"]), 1)
                finally:
                    fusion.close()
