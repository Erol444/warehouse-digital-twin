"""Compare single-image detector latency on two full-length camera feeds."""

import json
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2 as cv
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud import read_frames
from deploy import release_file
from prepare import RUN
from rf import ONNX_SHA256


def main():
    cv.setNumThreads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    files = {
        "cnn": Path(__file__).resolve().parents[2] / "assets/contact.onnx",
        "rfdetr": release_file(RUN, "fisheye-rfdetr.onnx", ONNX_SHA256),
    }
    sessions = {
        name: ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        for name, path in files.items()
    }
    durations = {key: [] for key in files}

    def measure(name, frame):
        start = perf_counter_ns()
        small = cv.resize(frame, (384, 384), interpolation=cv.INTER_AREA)
        if name == "cnn":
            normalized = (small.astype("f") - 120) / 62
            inputs = {"frame": normalized.transpose(2, 0, 1)[None]}
        else:
            inputs = {"rgb": cv.cvtColor(small, cv.COLOR_BGR2RGB)[None]}
        sessions[name].run(None, inputs)
        return (perf_counter_ns() - start) / 1e6

    for camera in ("F19", "F35"):
        for i, (_, frame) in enumerate(
            read_frames(RUN, camera, list(range(0, 3600, 10)))
        ):
            if i == 0:
                for _ in range(8):
                    for name in files:
                        measure(name, frame)
            # Alternate the order on adjacent samples.
            for name in list(files) if i % 2 else list(reversed(files)):
                durations[name].append(measure(name, frame))
    stats = {}
    for name, d in durations.items():
        assert len(d) == 720
        median, tail = np.percentile(d, [50, 95])
        stats[name] = dict(
            samples=len(d),
            median_ms=round(float(median), 2),
            p95_ms=round(float(tail), 2),
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
