"""Run local detections over an entire recorded shift or predecoded samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

from frames import SIZE, CLASSES, NATIVE_SIZE


def inputs(path, hz):
    stride = 30 // hz
    if path.suffix == ".npy":
        frames = np.load(path, mmap_mode="r")
        if frames.dtype != np.uint8 or len(frames) != 120 * hz:
            raise ValueError(f"Invalid cached sample count or type at {path}")
        if frames.shape[1:] == (SIZE, SIZE, 3):
            return frames.copy()
        if frames.shape[1:] != (NATIVE_SIZE, NATIVE_SIZE, 3):
            raise ValueError(f"Unknown frame size at {path}")
        return np.stack(
            [
                cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1]
                for frame in frames
            ]
        )
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    rows = []
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
            raise ValueError(f"Expected 30 fps source at {path}")
        for i in range(3600):
            if not cap.grab():
                raise ValueError(f"Cannot decode frame {i} of {path}")
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame.shape != (NATIVE_SIZE, NATIVE_SIZE, 3):
                    raise ValueError(
                        f"Expected square 1024 px frame at {path}, frame {i}"
                    )
                rows.append(
                    cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[
                        ..., ::-1
                    ]
                )
    finally:
        cap.release()
    return np.stack(rows)


def predictor(path):
    if path.suffix == ".onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        return lambda rgb: np.concatenate(
            [session.run(None, {"rgb": a[None]})[0] for a in rgb]
        )
    import torch
    from rfdetr import RFDETRNano
    from train import normalize

    torch.set_num_threads(2)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = (
        RFDETRNano(
            num_classes=2,
            resolution=SIZE,
            device=device,
            pretrain_weights=str(path.resolve()),
        )
        .model.model.eval()
        .to(device)
    )

    @torch.inference_mode()
    def forward(rgb):
        out = []
        for batch in torch.from_numpy(rgb).split(24):
            y = model(normalize(batch.to(device)))
            score, cls = y["pred_logits"][..., :2].sigmoid().max(-1, keepdim=True)
            out.append(
                torch.cat([y["pred_boxes"] * NATIVE_SIZE, score, cls.float()], -1)
                .cpu()
                .numpy()
            )
        return np.concatenate(out)

    return forward


def convert(pred, name, hz):
    return {
        f"{name}-{i * (30 // hz):04}": [
            {
                "class": CLASSES[int(c)],
                "x": float(x),
                "y": float(y),
                "width": float(w),
                "height": float(h),
                "confidence": float(s),
            }
            for x, y, w, h, s, c in row[row[:, 4] >= 0.10]
        ]
        for i, row in enumerate(pred)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("outputs/best.pth"))
    parser.add_argument("--videos", type=Path, default=Path("../run/videos"))
    parser.add_argument("--hz", type=int, choices=[1, 3], default=1)
    parser.add_argument("--output", type=Path, default=Path("outputs/local.json"))
    parser.add_argument(
        "--samples",
        type=Path,
        help="Read cached .npy samples by camera instead of decoding video, either 1024 BGR or 384 RGB.",
    )
    parser.add_argument(
        "--per-camera",
        type=Path,
        help="Also save individual camera JSON files in this directory.",
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run = predictor(args.model)
    start = time.monotonic()
    if args.samples:
        files = sorted(args.samples.glob("F[0-9][0-9].npy"))
    else:
        files = sorted(args.videos.glob("F[0-9][0-9].mp4"))
    if not files:
        parser.error(
            "No camera files found. Set --videos to the directory containing F00.mp4 etc."
        )
    pending = {}
    out = {}
    with ThreadPoolExecutor(2) as pool:
        for i, path in enumerate(files):
            for other in files[i : i + 3]:
                if other not in pending:
                    pending[other] = pool.submit(inputs, other, args.hz)
            frames = pending.pop(path).result()
            rows = convert(run(frames), path.stem, args.hz)
            out.update(rows)
            if args.per_camera:
                args.per_camera.mkdir(parents=True, exist_ok=True)
                tmp = args.per_camera / (path.stem + ".tmp")
                tmp.write_text(json.dumps(rows))
                tmp.replace(args.per_camera / (path.stem + ".json"))
            print(path.stem, len(out), round(time.monotonic() - start, 2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
