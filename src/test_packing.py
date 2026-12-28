import unittest
import sys
from unittest.mock import Mock, patch
import av
import cv2 as cv
import numpy as np
from labinputs.packing import PoseLayout
from test_cloudpose import detection
from streams import Sender


class PackingTests(unittest.TestCase):
    @patch.dict("os.environ", ROBOFLOW_API_KEY="test")
    def test_cli_limits(self):
        from demo import arguments

        cmd = [
            "warehouse",
            "--cloud-pose",
            "--model-id",
            "test/1",
            "--sessions",
            "4",
            "--live-backend",
            "cpu",
            "--reid-policy",
            "events",
        ]
        with patch.object(
            sys,
            "argv",
            cmd
            + ["--pose-diameter", "341", "--pose-window", "5", "--pose-wait-ms", "450"],
        ):
            opt = arguments()
            self.assertEqual(
                (opt.pose_wait_ms, opt.pose_window, opt.pose_diameter), (450, 5, 341)
            )
        with patch.object(sys, "argv", cmd):
            self.assertEqual(arguments().pose_wait_ms, 3000)
        for args in (
            ["--pose-wait-ms", "-1"],
            ["--pose-wait-ms", "10001"],
            ["--pose-window", "0", "--pose-wait-ms", "400"],
            ["--sessions", "8", "--pose-diameter", "512"],
            ["--sessions", "3", "--pose-diameter", "640"],
        ):
            with (
                patch.object(sys, "argv", cmd + args),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                arguments()

    def test_encode_and_decode(self):
        for px, n, images in (
            (341, 9, 1),
            (384, 9, 2),
            (512, 9, 3),
            (512, 12, 3),
            (640, 9, 9),
        ):
            with self.subTest(diameter=px, n=n):
                sources = {
                    f"F{i:02}": Mock(
                        read=Mock(
                            return_value=np.full((64, 64, 3), 18 * (i + 1), np.uint8)
                        )
                    )
                    for i in range(n)
                }
                s = Sender(sources, 2, cloud_pose=True)
                s.layout = layout = PoseLayout(px, s.names)
                self.assertEqual(round(layout.side * 1024 / layout.size), px)
                spec = layout.specification("test/1")
                self.assertEqual(
                    spec["steps"][-1]["images"],
                    "$inputs.image" if images == 1 else "$steps.views.slices",
                )
                packet, _ = s.prepare(11, True, 90000)
                (frame,) = av.CodecContext.create("h264", "r").decode(packet)
                pixels = frame.to_ndarray(format="bgr24")
                self.assertEqual(
                    cv.QRCodeDetector().detectAndDecode(pixels[:66, :66])[0], "00000012"
                )
                tiles = [
                    dict(
                        image=dict(width=layout.width, height=layout.height),
                        predictions=[],
                    )
                    for _ in range(images)
                ]
                for i, (left, top) in enumerate(layout.regions):
                    u, v = left + layout.side // 2, top + layout.side // 2
                    self.assertAlmostEqual(pixels[v, u].mean(), 18 * (i + 1), delta=5)
                    tiles[(v // layout.size) * layout.columns + u // layout.size][
                        "predictions"
                    ].append(detection(i % 2, u, v))
                tiles[0]["predictions"].append(detection(True, 1, 1))
                out = s.unpack(tiles if images > 1 else tiles[0])
                for i, hits in enumerate(out.values()):
                    self.assertEqual(len(hits), 1)
                    self.assertEqual(hits[0][0], bool(i % 2))
                    np.testing.assert_allclose(hits[0][1], [512, 512])
                    np.testing.assert_allclose(
                        hits[0][2],
                        [512, 512 + (5 if i % 2 else 7) * 1024 / layout.side],
                    )
                with self.assertRaises(ValueError):
                    s.unpack(tiles[:-1])

    def test_overflow(self):
        with self.assertRaises(ValueError):
            PoseLayout(384, list(range(11)))

    def test_dual_square_crops(self):
        for n in range(2, 11):
            s = Sender(
                {str(i): None for i in range(n)}, 2, cloud_pose=True, paired=True
            )
            s.layout = PoseLayout(384, s.names)
            s.layout.split_jobs(s.lanes)
            positions = dict(zip(s.names, s.layout.regions))
            for i, lane in enumerate(s.lanes):
                spec = lane.layout.specification("demo/1")
                self.assertEqual(spec["steps"][2]["x_center"], 480 + 960 * i)
                self.assertEqual(spec["steps"][-1]["images"], "$steps.pack.crops")
                preds = []
                for name in lane.names:
                    x, y = positions[name]
                    self.assertEqual(x // 960, i)
                    preds.append(detection(True, x + 180, y + 180))
                groups = lane.unpack(
                    dict(image=dict(width=1920, height=960), predictions=preds)
                )
                self.assertEqual(list(groups), lane.names)
                for group in groups.values():
                    np.testing.assert_allclose(group[0][1], [512, 512])
