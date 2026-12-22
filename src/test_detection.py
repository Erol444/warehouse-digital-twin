import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

import deploy
from cloud import workflow
from rf import box_hits
from tracking import Detector


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.cam = {
            "K": [[326, 0, 512], [0, 326, 512], [0, 0, 1]],
            "C": [0, 0, 8],
            "H": np.diag([8, -8, 1]),
        }
        self.img = np.zeros((1024, 1024, 3), np.uint8)
        self.predictions = [
            {
                "class": kind,
                "x": x,
                "y": 512,
                "width": 64,
                "height": 42,
                "confidence": 0.96,
            }
            for kind, x in [("person", 412), ("forklift", 712)]
        ]

    def test_two_classes_without_contact_model(self):
        detector = Detector("rfdetr")
        self.assertIsNone(detector.contact)
        hits = detector.detect("F10", self.cam, self.img, self.predictions)
        self.assertEqual([h.vehicle for h in hits], [False, True])
        self.assertEqual(hits[0].descriptor.shape, (512,))
        self.assertIsNone(hits[1].descriptor)
        self.assertTrue(all(h.cloud for h in hits))
        np.testing.assert_allclose(hits[1].xy, [0.84 * 8 * np.tan(200 / 326), 0])

    def test_filter_and_suppress(self):
        duplicate = dict(self.predictions[1], x=713, confidence=0.88)
        extra = [
            dict(duplicate, x=998),
            dict(duplicate, x=598, confidence=0.01),
            dict(duplicate, x=543, **{"class": "truck"}),
        ]
        hits = box_hits("F10", self.cam, self.predictions + [duplicate] + extra)
        self.assertEqual(len(hits), 2)

    def test_cnn_skips_remote(self):
        d = Detector("cnn")
        d.contact = MagicMock()
        with patch.object(d, "contacts", return_value=[]):
            self.assertEqual(d.detect("F10", self.cam, self.img, self.predictions), [])

    def test_hybrid_no_duplicates(self):
        d = Detector("hybrid")
        local = box_hits("F10", self.cam, self.predictions[:1])
        local[0].cloud = False
        local[0].xy = np.array([-0.5, 0.1])
        with patch.object(d, "contacts", return_value=local):
            hits = d.detect("F10", self.cam, self.img, self.predictions)
        self.assertEqual(len(hits), 2)
        self.assertTrue(hits[0].cloud)
        np.testing.assert_allclose(hits[0].xy, [-0.5, 0.1])

    def test_workflow_uses_named_deployment(self):
        step = workflow("test/model")["steps"][1]
        self.assertEqual(step["model_id"], "test/model")
        self.assertEqual(step["confidence"], 0.1)

    def test_checksum_failure(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("deploy.requests.get") as get,
        ):
            get.return_value.__enter__.return_value.iter_content.return_value = [
                b"incomplete"
            ]
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                deploy.release_file(Path(folder), "weights.zip", "0" * 64)
            self.assertEqual(list(Path(folder).iterdir()), [])

    @patch("deploy.time.sleep")
    @patch("deploy.Cloud")
    def test_install_waits_for_conversion(self, cloud, sleep):
        api = cloud.return_value
        project = dict(
            name=deploy.NAME,
            type="object-detection",
            id="example/fisheye",
            public=False,
        )
        model = dict(name=deploy.MODEL, url="example/two-class")
        api.call.side_effect = [
            dict(workspace=dict(projects=[])),
            dict(project=project),
            [],
            [dict(model, train={})],
            [dict(model, train=dict(status="finished"))],
        ]
        with (
            patch("deploy.release_file", return_value=Path("file.zip")),
            patch("deploy.upload") as upload,
        ):
            self.assertEqual(deploy.provision("run", True), model["url"])
            upload.assert_called_once_with(api, "fisheye", Path("file.zip"))
            sleep.assert_called_once()


class ViewerTests(unittest.TestCase):
    def test_crowded_labels(self):
        from types import SimpleNamespace
        from viewer import label_groups

        a, b, c = [
            SimpleNamespace(identity=i, vehicle=i == 2, pixel=np.array([x, 300.0]))
            for i, x in enumerate((25, 500, 511))
        ]
        groups = label_groups([a, b, c], {})
        self.assertEqual([h.identity for h, _, _ in groups[True]], [2, 0])
        self.assertEqual([h.identity for h, _, _ in groups[False]], [1])

    @patch("sys.argv", ["demo.py", "--example", "--start", "0", "--seconds", "120"])
    @patch.dict("os.environ", {}, clear=True)
    def test_cloud_example_needs_no_key(self):
        import demo

        args = demo.arguments()
        self.assertTrue(args.example)
        self.assertEqual(args.hz, 3)
