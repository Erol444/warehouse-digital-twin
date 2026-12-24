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
            patch.dict("os.environ", ROBOFLOW_API_KEY="test"),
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
