"""Download the pinned public shift, solve for cameras and rebuild the warehouse."""

import concurrent.futures as futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2 as cv
import requests

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "run"
SOLVER = ROOT / "src" / "solver"
REVISION = "142ae0fb4e21db6dbd0fda4dcfea1ac19a1db84c"
URL = f"https://huggingface.co/datasets/erik-kokalj/warehouse-fisheye-360/resolve/{REVISION}"
CAMERAS = [f"F{i:02}" for i in range(36)]


def download(row):
    sha, name = row.split()
    target = RUN / name
    tmp = target.with_suffix(".part")
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == sha:
        return
    for attempt in range(4):
        try:
            with requests.get(
                f"{URL}/{name}", stream=True, timeout=(15, 90)
            ) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(1024**2):
                        f.write(chunk)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
                raise ValueError("SHA-256 mismatch")
            tmp.replace(target)
            print("Verified", name, flush=True)
            return
        except (ValueError, requests.RequestException):
            if attempt == 3:
                raise RuntimeError(
                    f"Cannot fetch {name} from Hugging Face. Check network and retry."
                ) from None
            time.sleep(2**attempt)


def fetch():
    (RUN / "videos").mkdir(parents=True, exist_ok=True)
    with futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(download, (ROOT / "assets" / "SHA256SUMS").read_text().splitlines()))


def calibration_current(root):
    """Older cache formats and different lens/profile selections require a rebuild."""
    from solver.profiles import NAME, FOCAL

    stamp = root / "calibration.json"
    if not stamp.is_file():
        return False
    return json.loads(stamp.read_text()) == [NAME, FOCAL]


def solve():
    (RUN / "calibration.json").unlink(missing_ok=True)
    for d in ("images", "work"):
        (RUN / d).mkdir(exist_ok=True, parents=True)
    for cam in CAMERAS:
        cap = cv.VideoCapture(str(RUN / "videos" / f"{cam}.mp4"))
        ok, img = cap.read()
        cap.release()
        if not ok or img.shape[:2] != (1024, 1024):
            raise RuntimeError(f"Bad input {cam}")
        if not cv.imwrite(str(RUN / "images" / f"{cam}.png"), img):
            raise OSError("Cannot save still")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="3",
        OMP_NUM_THREADS="3",
        VECLIB_MAXIMUM_THREADS="3",
    )
    for name in ("optics", "s03_upright", "s04_calib", "align"):
        print("Running", name, flush=True)
        subprocess.run(
            [sys.executable, "-u", str(SOLVER / f"{name}.py")],
            cwd=RUN,
            check=True,
            env=env,
        )


def blender():
    exe = os.environ.get("BLENDER") or shutil.which("blender")
    if not exe and Path("/Applications/Blender.app/Contents/MacOS/Blender").is_file():
        exe = "/Applications/Blender.app/Contents/MacOS/Blender"
    if not exe:
        raise RuntimeError("Install Blender 5.1 or set BLENDER to its executable path.")
    return exe


def build():
    subprocess.run(
        [
            blender(),
            "-b",
            "--factory-startup",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "-P",
            str(SOLVER / "s10_build.py"),
        ],
        cwd=RUN,
        check=True,
    )

    from solver.profiles import NAME, FOCAL

    (RUN / "calibration.json").write_text(json.dumps([NAME, FOCAL]))


if __name__ == "__main__":
    blender()
    fetch()
    solve()
    build()
