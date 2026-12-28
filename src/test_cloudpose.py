"""Regression tests for live, per-camera keypoint decoding."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from demo import arguments
from labinputs.cloudpose import observations, pose_workflow
from streams import Sender, row_specification, specification


def detection(vehicle, x, y):
    xy = [(x, y)] * (9 if vehicle else 17)
    if vehicle:
        xy[0] = x, y + 5
    else:
        xy[-2:] = [(x - 4, y + 6), (x + 4, y + 8)]
    return {
        "class": "forklift" if vehicle else "person",
        "confidence": 0.7,
        "x": x,
        "y": y,
        "keypoints": [
            {"class_id": i, "x": u, "y": v}
            for i, (u, v) in reversed(list(enumerate(xy)))
        ],
    }


class CloudPoseTests(unittest.TestCase):
    def test_model_is_required_and_local_fallback_disabled(self):
        with (
            patch.dict("os.environ", ROBOFLOW_API_KEY="test", POSE_MODEL_ID=""),
            patch.object(
                sys, "argv", ["warehouse", "--cloud-pose", "--model-id", "model/1"]
            ),
        ):
            self.assertEqual(arguments().detector, "rfdetr")
            for option in (
                ["--cloud-pose"],
                ["--cloud-pose", "--model-id", "model/1", "--detector", "split_hybrid"],
            ):
                sys.argv = ["warehouse"] + option
                with self.assertRaises(SystemExit), patch("sys.stderr"):
                    arguments()

    def test_workflow_uses_per_slice_skeletons(self):
        for spec, image in [
            (specification("demo/1"), "$inputs.image"),
            (row_specification("demo/1", 1, 4), "$steps.views.slices"),
        ]:
            pose_workflow(spec)
            self.assertEqual(spec["steps"][-1]["images"], image)
            self.assertIn("keypoint_detection", spec["steps"][-1]["type"])
            self.assertEqual(
                spec["outputs"][-1]["selector"], "$steps.detect.predictions"
            )

    def test_dual_model_assigns_classes_on_one_clock(self):
        spec = pose_workflow(row_specification("people/1", 1, 4), "forklifts/1")
        first, second = spec["steps"][-2:]
        self.assertEqual(first["images"], second["images"])
        self.assertEqual(second["model_id"], "forklifts/1")
        self.assertEqual(spec["outputs"][-1]["selector"], "$steps.lift.predictions")
        lane = Sender({"F00": None}, 1, cloud_pose=True)
        lane.forklift_model_id = "forklifts/1"
        lane.epoch = 1
        lane.recent[1] = {"F00": object()}

        def tile(x):
            return dict(
                image=dict(width=640, height=640),
                predictions=[detection(False, x, 320), detection(True, x, 320)],
            )

        out = dict(
            clock=dict(predictions=[dict(data="00000001")]),
            predictions=tile(300),
            forklift_predictions=tile(350),
        )
        lane.accept(dict(outputs=out))
        frame, _, items = lane.latest["F00"]
        self.assertEqual(frame, 0)
        self.assertEqual(
            [(bool(row[0]), round(row[1][0])) for row in items],
            [(False, 480), (True, 560)],
        )
        from labinputs.cloudpose import combine_classes

        with self.assertRaises(ValueError):
            combine_classes([tile(300), tile(400)], tile(350))
        with self.assertRaises(ValueError):
            combine_classes(
                tile(300), dict(image=dict(width=300, height=640), predictions=[])
            )

    def test_dual_requires_distinct_per_tile_models(self):
        with patch.dict("os.environ", ROBOFLOW_API_KEY="test"):
            for flags in (
                [],
                ["--cloud-pose", "--model-id", "b"],
                [
                    "--cloud-pose",
                    "--model-id",
                    "a",
                    "--pose-diameter",
                    "341",
                    "--sessions",
                    "4",
                ],
            ):
                with (
                    patch.object(
                        sys, "argv", ["warehouse", "--forklift-model-id", "b", *flags]
                    ),
                    patch("sys.stderr"),
                    self.assertRaises(SystemExit),
                ):
                    arguments()

    def test_second_row_contacts_and_keypoint_order(self):
        lane = Sender(
            {str(i): None for i in range(9)}, 1, paired=True, cloud_pose=True
        ).lanes[1]
        out = [
            dict(image=dict(width=1920, height=768), predictions=[]) for _ in range(4)
        ]
        out[2]["predictions"] = [detection(False, 960, 576), detection(True, 970, 576)]
        groups = lane.unpack(out)
        self.assertEqual([len(v) for v in groups.values()], [0, 0, 2, 0])
        person, lift = groups["7"]
        np.testing.assert_allclose(person[2], [512, 512 + 7 * 1024 / 384])
        np.testing.assert_allclose(
            lift[2], [512 + 10 * 1024 / 384, 512 + 5 * 1024 / 384]
        )
        rig = dict(
            K=[[326, 0, 512], [0, 326, 512], [0, 0, 1]],
            D=[0] * 4,
            H=np.eye(3),
            C=[0, 0, 5],
        )
        hits = observations("F07", rig, groups["7"], np.zeros((256, 256)))
        self.assertTrue(all(h.cloud and np.isfinite(h.xy).all() for h in hits))
        self.assertEqual([len(h.cloud_joints) for h in hits], [17, 9])
        with self.assertRaises(ValueError):
            lane.unpack(out[:3])
        out[2]["predictions"][0]["keypoints"].pop()
        with self.assertRaises(ValueError):
            lane.unpack(out)

    def test_dense_pose_last_camera_and_padding(self):
        for count, columns, side in [
            (10, 4, 384),
            (12, 4, 384),
            (13, 6, 320),
            (18, 6, 320),
        ]:
            with self.subTest(count=count):
                lane = Sender(dict.fromkeys(map(str, range(count))), 1, cloud_pose=True)
                tiles = [
                    dict(
                        image=dict(width=columns * side, height=3 * side),
                        predictions=[],
                    )
                    for _ in range(columns * 3)
                ]
                row, col = divmod(count - 1, columns)
                tiles[count - 1]["predictions"] = [
                    detection(False, (col + 0.5) * side, (row + 0.5) * side)
                ]
                groups = lane.unpack(tiles)
                self.assertEqual(len(groups), count)
                np.testing.assert_allclose(groups[str(count - 1)][0][1], [512, 512])
                with self.assertRaises(ValueError):
                    lane.unpack(tiles[:-1])

    def test_single_camera(self):
        lane = Sender({"F19": None}, 1, cloud_pose=True)
        out = {
            "image": {"width": 640, "height": 640},
            "predictions": [detection(False, 320, 320)],
        }
        np.testing.assert_allclose(lane.unpack(out)["F19"][0][1], [512, 512])

    def test_latency_recovery_keeps_alignment_and_final_frame(self):
        from live import catch_up

        self.assertEqual(catch_up(30, 1.36, 350, 3600), (30, True))
        self.assertEqual(catch_up(30, 1.43, 350, 3600), (30, False))
        self.assertEqual(catch_up(30, 1.56, 350, 3600), (34, False))
        self.assertEqual(catch_up(3598, 120.75, 350, 3600), (3598, False))
        self.assertEqual(catch_up(3600, 120.75, 350, 3600), (3600, True))

    def test_two_frame_windows_drop_empty_intervals(self):
        from live import pose_window

        with (
            patch.dict("os.environ", ROBOFLOW_API_KEY="test"),
            patch.object(
                sys,
                "argv",
                ["warehouse", "--cloud-pose", "--model-id", "a", "--pose-window", "2"],
            ),
        ):
            self.assertEqual(arguments().pose_window, 2)
        lane = Sender({"F00": None}, 1, cloud_pose=True)
        for i in (0, 1, 4):
            lane.results.append((i, {"F00": (i, None, [])}))
        self.assertEqual(pose_window([lane], 2, 2)[0], 1)
        self.assertIsNone(pose_window([lane], 4, 2))
        self.assertEqual(pose_window([lane], 6, 2)[0], 4)

    def test_fixed_windows_consume_once_and_discard_late_frames(self):
        from live import pose_window

        a, b = [Sender({k: None}, 2, cloud_pose=True) for k in ("F00", "F01")]
        for frame in (1, 8, 10, 23):
            a.results.append((frame, {"F00": (frame, None, [])}))
        b.results.append((6, {"F01": (6, None, [])}))
        frame, batch = pose_window([a, b], 10, 10)
        self.assertEqual(frame, 8)
        self.assertEqual([item[0] for item in batch.values()], [8, 6])
        b.results.append((9, {"F01": (9, None, [])}))
        frame, batch = pose_window([a, b], 20, 10)
        self.assertEqual(frame, 10)
        self.assertEqual(set(batch), {"F00"})
        self.assertEqual(pose_window([a, b], 30, 10)[0], 23)
        self.assertIsNone(pose_window([a, b], 40, 10))


class PoseReleaseTests(unittest.TestCase):
    def setUp(self):
        self.lanes = [Sender({f"F{i:02}": None}, 3, cloud_pose=True) for i in range(8)]
        for lane in self.lanes[:-1]:
            lane.results.append((27, {}))

    def decide(self, now, grace=125, since=None, width=5):
        from live import pose_release

        return pose_release(self.lanes, 30, width, now, 800, grace, since)

    def test_full_window_releases_early_after_source_close_only(self):
        self.lanes[-1].results.append((26, {}))
        self.assertFalse(self.decide(0.99)[0])
        self.assertTrue(self.decide(1.1)[0])
        self.assertFalse(self.decide(1.1, None)[0])
        self.assertTrue(self.decide(1.8, None)[0])
        self.assertTrue(all(len(lane.results) == 1 for lane in self.lanes))

    def test_advanced_group_cannot_add_a_late_observation(self):
        self.lanes[-1].results.append((24, {}))
        self.assertFalse(self.decide(1.2, 800)[0])
        self.lanes[-1].results.append((31, {}))
        self.assertTrue(self.decide(1.2, 800)[0])
        self.assertEqual(self.lanes[-1].results[-1][0], 31)

    def test_grace_deadline_and_late_arrival(self):
        ready, start = self.decide(1.25)
        self.assertFalse(ready)
        self.assertFalse(self.decide(1.37, since=start)[0])
        self.assertTrue(self.decide(1.375, since=start)[0])
        self.assertTrue(self.decide(1.25, 0)[0])
        self.assertTrue(self.decide(1.80, since=1.79)[0])
        self.lanes[-1].results.append((29, {}))
        self.assertTrue(self.decide(1.27, since=start)[0])

    def test_grace_requires_actual_observations(self):
        self.lanes[1].results.clear()
        self.lanes[1].results.append((31, {}))
        self.assertEqual(self.decide(1.2, 0), (False, None))
        self.lanes = self.lanes[-2:]
        self.assertEqual(self.decide(1.2, 0), (False, None))
        self.assertTrue(self.decide(1.8, 0)[0])

    def test_six_hz_catch_up_preserves_grid(self):
        from live import catch_up

        self.assertEqual(catch_up(30, 1.61, 600, 3600, 5), (30, True))
        self.assertEqual(catch_up(30, 1.85, 600, 3600, 5), (30, False))
        self.assertEqual(catch_up(30, 2.12, 600, 3600, 5), (40, False))
        self.assertEqual(catch_up(3575, 122, 600, 3600, 5), (3595, False))
        self.assertEqual(catch_up(3600, 122, 600, 3600, 5), (3600, True))

    def test_pose_grace_cli(self):
        args = [
            "warehouse",
            "--cloud-pose",
            "--model-id",
            "test/1",
            "--pose-window",
            "5",
            "--pose-wait-ms",
            "600",
        ]
        with (
            patch.dict("os.environ", ROBOFLOW_API_KEY="test"),
            patch.object(sys, "argv", args),
        ):
            self.assertIsNone(arguments().pose_grace_ms)
            args.extend(["--pose-grace-ms", "100"])
            self.assertEqual(arguments().pose_grace_ms, 100)
            for invalid in ["-1", "601"]:
                args[-1] = invalid
                with self.assertRaises(SystemExit):
                    arguments()
