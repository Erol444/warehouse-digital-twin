"""ONNX sessions and verified RF-Pose backbone cache."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import onnxruntime as ort
import requests

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "assets" / "pose"
CACHE = ROOT / "run" / "pose"
BASE = "rfpose-vits-coco-v2.ckpt"
URL = "https://storage.googleapis.com/rfpose/" + BASE
SHA256 = "86f1ed2e785713e91c00d9f00213b8e16e023b0258d8d110abb225182abfb941"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_backbone():
    """The ONNX graph addresses exact binary ranges inside this checkpoint."""
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / BASE
    if target.is_file() and digest(target) == SHA256:
        return
    print("Fetching the RF-Pose ViT-S backbone (260 MB) from Roboflow.", flush=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as f:
        tmp = Path(f.name)
    try:
        with (
            requests.get(URL, stream=True, timeout=(10, 90)) as response,
            tmp.open("wb") as f,
        ):
            response.raise_for_status()
            for chunk in response.iter_content(1024**2):
                f.write(chunk)
        if digest(tmp) != SHA256:
            raise ValueError("RF-Pose checkpoint checksum failed. File discarded.")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def model(name):
    """Resolve the frozen backbone relative to the local person graph."""
    path = MODELS / (name + ".onnx")
    if name == "person":
        cache_backbone()
        data = path.read_bytes()
        path = CACHE / path.name
        if not path.exists() or digest(path) != hashlib.sha256(data).hexdigest():
            with NamedTemporaryFile(dir=CACHE, delete=False) as f:
                f.write(data)
            os.replace(f.name, path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
