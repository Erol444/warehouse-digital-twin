"""Benchmark public warehouse ONNX graphs with resident inputs and outputs.

Run python training/measure.py --device cuda from the repository root.
CUDA requires PyTorch and onnxruntime-gpu with compatible CUDA libraries.
Time each model call separately, excluding crop preparation and I/O transfers.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import time
import zipfile

import cv2 as cv
import numpy as np
import requests
from scipy.special import expit

from predict_pose import crop, normalize

RELEASE = "https://github.com/Erol444/warehouse-digital-twin/releases/download"
FILES = {
    "live-keypoints.zip": (
        "v5.0.0",
        "77be8985646ef6596fa2f687c28d3f162bbebbb96d1711bfa214f8fd702733e0",
    ),
    "warehouse-fisheye-keypoints-576-onnx.zip": (
        "v5.0.0",
        "34623c1db5c5982047c3f0c5e6976b586f457ad4d471faba7de98add610c7add",
    ),
    "warehouse-fisheye-keypoints-768-onnx.zip": (
        "v5.0.0",
        "4cd82df3929cb8ecc9ab15e4cbad276c87a00fdef5d1aaeace90318b972a2597",
    ),
    "warehouse-fisheye-pose-onnx.zip": (
        "v4.0.0",
        "89d05c73c43a0bc536ebb3c4559113efe5eb98d8045a6f56bfed30c54786d605",
    ),
}
VIDEOS = "https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360/resolve/142ae0fb4e21db6dbd0fda4dcfea1ac19a1db84c/videos"


def fetch(dst, url, sha):
    if dst.is_file():
        if hashlib.sha256(dst.read_bytes()).hexdigest() == sha:
            return
        raise ValueError(f"Unexpected checksum for {dst}. Use a clean --root.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(10, 90)) as r:
                r.raise_for_status()
                tmp = dst.with_suffix(".part")
                with tmp.open("wb") as w:
                    for chunk in r.iter_content(1024 * 1024):
                        w.write(chunk)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
                raise ValueError("SHA256 mismatch")
            tmp.replace(dst)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Failed to retrieve {dst.name}") from None
            time.sleep(2**attempt)


def prepare(root, limit):
    for name, (tag, sha) in FILES.items():
        fetch(root / name, f"{RELEASE}/{tag}/{name}", sha)
        if name.endswith("onnx.zip"):
            with zipfile.ZipFile(root / name) as z:
                for fn in z.namelist():
                    if fn.endswith(("weights.onnx", "inference_config.json")):
                        z.extract(fn, root / name[:-4])
    with zipfile.ZipFile(root / "live-keypoints.zip") as z:
        keys = sorted(
            set.intersection(
                *(
                    set(json.loads(z.read(f"poses/{n}.json")))
                    for n in ("single8", "higher8", "control8")
                )
            )
        )
        hashes = json.loads(z.read("higher8/input-hashes.json"))
    if len(keys) != 228:
        raise ValueError("Unexpected overlap")
    np.random.default_rng(42).shuffle(keys)
    if limit:
        keys = keys[:limit]
    cameras = sorted({k.split("/")[0] for k in keys})

    def load(cam):
        path = root / "videos" / f"{cam}.mp4"
        fetch(path, f"{VIDEOS}/{path.name}", hashes[cam])
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        images = {}
        try:
            for k in sorted(
                (k for k in keys if k.startswith(cam + "/")),
                key=lambda k: int(k.split("/")[1]),
            ):
                idx = int(k.split("/")[1])
                if not cap.set(cv.CAP_PROP_POS_FRAMES, idx):
                    raise ValueError(k)
                ok, im = cap.read()
                if (
                    not ok
                    or int(cap.get(cv.CAP_PROP_POS_FRAMES)) != idx + 1
                    or im.shape != (1024, 1024, 3)
                ):
                    raise ValueError(k)
                images[k] = cv.cvtColor(im, cv.COLOR_BGR2RGB)
        finally:
            cap.release()
        print("Read", cam, len(images), flush=True)
        return images

    with ThreadPoolExecutor(4) as pool:
        frames = {k: v for result in pool.map(load, cameras) for k, v in result.items()}
    return [(k, frames[k]) for k in keys]


class Graph:
    def __init__(self, folder, device):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        providers = (
            [("CUDAExecutionProvider", {"use_tf32": "0"})]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(
            str(folder / "weights.onnx"), opts, providers=providers
        )
        self.session.disable_fallback()
        if device == "cuda":
            if self.session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA requested but unavailable")
            if self.session.get_provider_options()["CUDAExecutionProvider"].get(
                "use_tf32"
            ) not in ("0", "false", "False"):
                raise RuntimeError("Cannot verify FP32 mode")
        self.device = device
        self.warmed = set()
        self.outputs = [o.name for o in self.session.get_outputs()]

    def __call__(self, arrays):
        import onnxruntime as ort

        io = self.session.io_binding()
        inputs = {
            k: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(v), self.device, 0)
            for k, v in arrays.items()
        }
        for k, v in inputs.items():
            io.bind_ortvalue_input(k, v)
        for k in self.outputs:
            io.bind_output(k, self.device)
        io.synchronize_inputs()
        shape = tuple(v.shape for v in arrays.values())
        if shape not in self.warmed:
            for _ in range(3):
                self.session.run_with_iobinding(io)
                io.synchronize_outputs()
            self.warmed.add(shape)
        # The timed interval includes dispatch and synchronized graph execution.
        # Keep preprocessing and host copies outside it for every model.
        start = time.perf_counter_ns()
        self.session.run_with_iobinding(io)
        io.synchronize_outputs()
        ms = (time.perf_counter_ns() - start) / 1e6
        result = dict(zip(self.outputs, io.copy_outputs_to_cpu()))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("Nonfinite model output")
        return ms, result


def report(values):
    values = np.array(values)
    return dict(
        n=len(values),
        p50_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        mean_ms=float(values.mean()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--output", type=Path, default=Path("timing.json"))
    args = p.parse_args()
    if args.limit < 0 or args.warmup < 0:
        p.error("Use nonnegative values for --limit and --warmup")
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    if args.device == "cuda":
        import torch

        print(torch.cuda.get_device_name(0), flush=True)
    import onnxruntime as ort

    frames = prepare(args.root, args.limit)
    root = args.root / "warehouse-fisheye-pose-onnx"
    meta = json.loads((root / "keypointHead/inference_config.json").read_text())
    ids = {k["id"] for k in meta["top_down"]["keypoint_classes"]}
    graphs = {
        s: Graph(args.root / f"warehouse-fisheye-keypoints-{s}-onnx", args.device)
        for s in (576, 768)
    }
    detector = Graph(root / "detector", args.device)
    pose = Graph(root / "keypointHead", args.device)
    results = []
    for i in range(-args.warmup, len(frames)):
        key, im = frames[i % len(frames)]
        row = {"key": key}
        for size in np.roll([576, 768, 1024], i % 3):
            x = normalize(im if size == 1024 else cv.resize(im, (size, size)))[None]
            if size != 1024:
                ms, out = graphs[size]({"input": x})
                if "keypoints" not in out:
                    raise ValueError("Unexpected single-stage export")
                row[str(size)] = ms
                continue
            det_ms, out = detector({"input": x})
            boxes = out["dets"][0]
            scores = expit(out["labels"][0])
            crops = []
            for j, c in zip(*np.where(scores >= 0.25)):
                if c not in ids:
                    continue
                cx, cy, w, h = boxes[j] * 1024
                box = (
                    np.round([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                    .clip(0, 1024)
                    .astype("f")
                )
                if np.all(box[2:] > box[:2]):
                    crops.append(crop(im, box))
            passes = []
            for j in range(0, len(crops), 16):
                batch = crops[j : j + 16]
                ms, res = pose(
                    {
                        "pixels": np.stack([b[0] for b in batch]),
                        "s_norm": np.array([b[1] for b in batch], "f"),
                    }
                )
                if len(res["keypoints"]) != len(batch):
                    raise ValueError("Head batch mismatch")
                passes.append(ms)
            row.update(
                detector=det_ms,
                head=sum(passes),
                two_stage=det_ms + sum(passes),
                crops=len(crops),
                batches=len(passes),
            )
        if i >= 0:
            results.append(row)
        if i % 30 == 0:
            print(i, key, row["crops"], flush=True)
    summary = {
        k: report([r[k] for r in results])
        for k in ("576", "768", "detector", "head", "two_stage")
    }
    summary.update(
        device=torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
        runtime=ort.__version__,
        precision="FP32",
        cuda=torch.version.cuda if args.device == "cuda" else None,
        torch_version=str(torch.__version__) if args.device == "cuda" else None,
        cameras=len({key.split("/")[0] for key, _ in frames}),
        warmup=args.warmup,
        mean_crops=float(np.mean([r["crops"] for r in results])),
        max_crops=max(r["crops"] for r in results),
    )
    args.output.write_text(
        json.dumps({"summary": summary, "frames": results}, indent=2)
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
