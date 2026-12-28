"""Headless validation of the paired WHIP encoder without a cloud account."""

import unittest
from fractions import Fraction
from unittest.mock import Mock

import av
import cv2 as cv
import numpy as np

from streams import RATE, Sender, compose
from uplink import configure


class TestUplink(unittest.TestCase):
    def test_compact_publisher_restarts_at_live_boundary(self):
        sources = {f"F{i:02d}": Mock() for i in range(10)}
        for source in sources.values():
            source.read.return_value = np.zeros((384, 384, 3), dtype=np.uint8)
        sender = Sender(sources, 1, paired=True, cloud_pose=True)
        for lane in sender.lanes:
            lane.compact_pose = True
        sender.prepare(0, False, 0)
        for source in sources.values():
            source.read.assert_not_called()
        packet, _ = sender.prepare(0, True, 3000)
        self.assertTrue(packet.is_keyframe)
        self.assertEqual(sender.encoder.max_bit_rate, 850_000)
        self.assertEqual(packet.pts, 3000)
        sender.prepare(RATE, False, 6000)
        for source in sources.values():
            source.read.assert_called_once_with(0)

    def test_clock_survives_rate_limited_encoding(self):
        for high_quality in (False, True):
            with self.subTest(high_quality=high_quality):
                self.check_clock(high_quality)

    def check_clock(self, high_quality):
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 1920, 768
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, 90000)
        encoder.framerate = Fraction(RATE, 1)
        encoder.thread_count = 3
        protect_clock = configure(encoder, high_quality=high_quality)
        encoder.open()
        self.assertFalse(encoder.options, "Unused libx264 options")
        self.assertEqual(encoder.max_bit_rate, 1_900_000 if high_quality else 850_000)
        decoder = av.CodecContext.create("h264", "r")
        decoder.thread_count = 1
        qr = cv.QRCodeDetector()
        # A detailed tile competes for bandwidth with the frame marker.
        rng = np.random.default_rng(91)
        tile = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        tile[:24, :24] = 0
        for i, number in enumerate((0, 1, 2, 300, 3600)):
            canvas = compose([tile] * 10, 5, number, paired=True)
            frame = av.VideoFrame.from_numpy_buffer(canvas, format="bgr24")
            frame.pts, frame.time_base = i * 3000, encoder.time_base
            guarded = protect_clock(frame)
            self.assertEqual(guarded.pts, frame.pts)
            self.assertEqual(guarded.time_base, frame.time_base)
            self.assertEqual(guarded.format.name, "yuv420p")
            (packet,) = encoder.encode(guarded)
            (decoded,) = decoder.decode(packet)
            crop = decoded.to_ndarray(format="yuv420p")[:66, :66]
            crop = cv.resize(crop, (198, 198), interpolation=cv.INTER_NEAREST)
            self.assertEqual(qr.detectAndDecode(crop)[0], f"{number:08d}")
        self.assertFalse(encoder.encode(None))
