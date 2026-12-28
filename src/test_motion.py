"""Regression checks for local IDs, raw-pose retention and display time."""

import sys
import unittest
from unittest.mock import patch

import numpy as np

from demo import arguments
from labinputs.cloudpose import pose_workflow, tracked_workflow
from labtrack.forecast import FloorForecast
from labtrack.test_tracker import rig, hits
from labtrack import LiveTracker
from streams import Sender, row_specification
from test_cloudpose import detection


def measurement(frame, x):
    return dict(frame=frame, tracks=[dict(kind="person", id=1, xy=[x, 0])])


class MotionTests(unittest.TestCase):
    def test_forecast_uses_only_observations(self):
        m = FloorForecast()
        m.observe(measurement(0, 0))
        m.observe(measurement(6, 1))
        self.assertFalse(m.at(0.2)[0]["is_predicted"])
        m.observe(dict(frame=9, tracks=[]))
        self.assertAlmostEqual(m.at(0.4)[0]["xy"][0], 2)
        self.assertAlmostEqual(m.at(1.5)[0]["xy"][0], 6)
        self.assertEqual(m.at(1.71), [])
        with self.assertRaises(ValueError):
            m.at(0.2)
        with self.assertRaises(ValueError):
            m.observe(measurement(0, 10))

    def test_options(self):
        with (
            patch.dict("os.environ", ROBOFLOW_API_KEY="test"),
            patch.object(
                sys,
                "argv",
                [
                    "warehouse",
                    "--cloud-tracker",
                    "--cloud-pose",
                    "--model-id",
                    "model/1",
                    "--forecast-hz",
                    "15",
                ],
            ),
        ):
            self.assertTrue(arguments().cloud_tracker)
            sys.argv.extend(["--inference-cap", "6", "--tracker-connector"])
            self.assertEqual(arguments().inference_cap, 6)
            sys.argv.append("--forklift-model-id")
            sys.argv.append("model/2")
            with self.assertRaises(SystemExit):
                arguments()

    def test_independent_vertical_crops(self):
        spec = tracked_workflow(
            pose_workflow(row_specification("host/1", 0, 2, column=2)), 5, 2, 0, 2, 384
        )
        steps = {s["name"]: s for s in spec["steps"]}
        self.assertNotIn("views", steps)
        for i in (0, 1):
            self.assertEqual(steps[f"view_{i}"]["y_center"], 192 + 384 * i)
            self.assertEqual(steps[f"view_{i}"]["x_center"], 960)
            self.assertEqual(steps[f"track_{i}"]["image"], f"$steps.view_{i}.crops")
            self.assertEqual(
                steps[f"track_{i}"]["detections"], f"$steps.pose_{i}.predictions"
            )

    def test_camera_local_ids_and_missing_tracks(self):
        sender = Sender({"F35": None, "F19": None}, 1, cloud_pose=True)
        sender.cloud_tracker = True
        sender.epoch = 1
        sender.recent[1] = {k: object() for k in sender.names}
        o = {"clock": dict(predictions=[dict(data="00000001")])}
        for i in (0, 1):
            p = dict(detection(False, 224 + i * 448, 224), detection_id="a")
            q = dict(detection(True, 260 + i * 448, 224), detection_id="b")
            o[f"raw_{i}"] = dict(image=dict(width=896, height=896), predictions=[p, q])
            o[f"camera_{i}"] = dict(predictions=[dict(p, tracker_id=i)])
        sender.accept({"outputs": o})
        for i, k in enumerate(sender.names):
            _, _, poses = sender.latest[k]
            self.assertEqual(poses[0][5], i)
            np.testing.assert_allclose(poses[0][1], [512, 512])
            self.assertEqual(len(poses[1]), 5)
        self.assertNotIn("tracker_id", o["raw_0"]["predictions"][0])

    def test_tracker_id_is_only_a_hint(self):
        tracker = LiveTracker(rig(), appearance=False)

        def marked(x, tid):
            group = hits(x)
            for h in group:
                h.local_id = tid
            return group

        tracker.update(marked(0, 1), 0)
        (original,) = tracker.update(marked(0, 1), 0.2)
        near, match = marked(-0.49, 2), marked(0.57, 1)
        tracker.update(near + match, 0.4)
        self.assertEqual(match[0].identity, original.identity)
        distant = marked(10, 1)
        tracker.update(distant, 0.6)
        self.assertNotEqual(distant[0].identity, original.identity)


class CompactTrackTests(unittest.TestCase):
    def test_compact_cli(self):
        args = [
            "warehouse",
            "--cloud-pose",
            "--model-id",
            "model/1",
            "--compact-pose",
            "--inference-cap",
            "6",
        ]
        with (
            patch.dict("os.environ", ROBOFLOW_API_KEY="test"),
            patch.object(sys, "argv", args),
        ):
            self.assertTrue(arguments().compact_pose)
            self.assertFalse(arguments().high_quality_uplink)
            with patch.object(
                sys, "argv", args + ["--high-quality-uplink", "--sessions", "8"]
            ):
                self.assertTrue(arguments().high_quality_uplink)
            with patch.object(
                sys, "argv", args + ["--high-quality-uplink", "--sessions", "4"]
            ):
                with self.assertRaises(SystemExit):
                    arguments()
            self.assertFalse(arguments().cloud_tracker)
            args.append("--cloud-tracker")
            self.assertTrue(arguments().cloud_tracker)
            args.extend(["--forklift-model-id", "model/2"])
            with self.assertRaises(SystemExit):
                arguments()

    def test_compact_output_selectors(self):
        from labinputs.cloudpose import compact_workflow

        spec = tracked_workflow(
            pose_workflow(row_specification("test/1", 1, 2)), 2, 2, 1, None, 384
        )
        compact_workflow(spec, 2)
        steps = {s["name"]: s for s in spec["steps"]}
        self.assertEqual(len(spec["outputs"]), 17)
        for i in (0, 1):
            for field, source in [
                ("keypoints_xy", "pose"),
                ("tracker_id", "track"),
                ("track_top_left", "track"),
            ]:
                step = steps[f"{field}_{i}"]
                self.assertTrue(step["data"].startswith(f"$steps.{source}_{i}."))
                self.assertEqual(
                    step["operations"][0]["property_name"], field.removeprefix("track_")
                )

    @staticmethod
    def columns():
        return dict(
            class_name_0=["person", "forklift", "person"],
            confidence_0=[0.7, 0.6, 0.5],
            top_left_0=[[140, 150], [160, 180], [120, 120]],
            bottom_right_0=[[161, 175], [180, 200], [130, 130]],
            keypoints_xy_0=[[[150, 160]] * 17, [[170, 190]] * 9, [[125, 125]] * 17],
            tracker_id_0=[42, 0],
            track_top_left_0=[[160, 180], [140, 150]],
            track_bottom_right_0=[[180, 200], [161, 175]],
        )

    def test_compact_vertical_crop_offsets_and_reordered_ids(self):
        from labinputs.cloudpose import compact_tiles, split_poses

        tiles = compact_tiles(self.columns(), 1, 5, 1, 2, 384, 2)
        group = split_poses(tiles, 5, ["F01"], 1, 384, column=2, sliced=False)["F01"]
        self.assertEqual([p[5] if len(p) > 5 else None for p in group], [0, 42, None])
        np.testing.assert_allclose(group[0][1], np.array([150.5, 162.5]) * 1024 / 384)
        np.testing.assert_allclose(group[1][2], np.array([170, 190]) * 1024 / 384)

    def test_compact_ambiguous_boxes_and_malformed_columns(self):
        from labinputs.cloudpose import compact_tiles

        c = self.columns()
        for k in ("top_left_0", "bottom_right_0"):
            c[k][2] = c[k][0]
        poses = compact_tiles(c, 1, 1, None, None, 640, 1)[0]["predictions"]
        self.assertEqual([p["tracker_id"] for p in poses], [None, 42, None])
        c["confidence_0"].pop()
        with self.assertRaises(ValueError):
            compact_tiles(c, 1, 1, None, None, 640, 1)

    def test_compact_empty_tile(self):
        from labinputs.cloudpose import compact_tiles

        columns = {k: [] for k in self.columns()}
        tiles = compact_tiles(columns, 1, 1, None, None, 640, 1)
        self.assertEqual(tiles[0]["predictions"], [])

    def test_compact_batch_includes_padding_and_restores_tile_offsets(self):
        from labinputs.cloudpose import compact_tiles, compact_workflow, POSE_FIELDS
        from streams import specification

        spec = compact_workflow(
            pose_workflow(specification("test/1", 2)), 2, tracked=False
        )
        self.assertEqual(len(spec["outputs"]), 6)
        self.assertEqual(
            sum(s["type"].endswith("detection_model@v2") for s in spec["steps"]), 1
        )
        columns = {k: [[], self.columns()[k + "_0"], [], []] for k in POSE_FIELDS}
        a, b = compact_tiles(columns, 2, 2, None, None, 448, 2, tracked=False)
        self.assertEqual(a["predictions"], [])
        self.assertEqual(b["predictions"][0]["x"], 598.5)
        self.assertIsNone(b["predictions"][0]["tracker_id"])
        columns["confidence"].pop()
        with self.assertRaises(ValueError):
            compact_tiles(columns, 2, 2, None, None, 448, 2, tracked=False)

    def test_compact_unbatched_camera(self):
        from labinputs.cloudpose import compact_tiles, POSE_FIELDS

        columns = {k: self.columns()[k + "_0"] for k in POSE_FIELDS}
        (tile,) = compact_tiles(columns, 1, 1, None, None, 640, 1, tracked=False)
        self.assertEqual(len(tile["predictions"]), 3)
        self.assertEqual(tile["predictions"][1]["keypoints"][0]["y"], 190)
