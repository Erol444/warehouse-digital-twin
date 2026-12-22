"""Fetch the original Camera Lab detector observations, without tracks or labels."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import requests

ZIP = "camera-lab-30hz.zip"
URL = (
    "https://github.com/Erol444/warehouse-digital-twin/releases/download/v3.0.0/" + ZIP
)
SHA256 = "e23978a4a3808e8f70da0498f90ea0a404928dcd551c3916725cd2dbb9bd2550"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(run):
    """Return the verified reference cache directory. Never call this for live input."""
    run = Path(run)
    root = run / "lab-30hz"
    entries = ["manifest.json", "estimates.json"]
    for i in range(36):
        entries.extend(
            [f"hits/F{i:02}.json", f"motion/F{i:02}.npy", f"reid/F{i:02}.npz"]
        )
    marker = root / ".sha256"
    if (
        marker.is_file()
        and marker.read_text() == SHA256
        and all((root / rel).is_file() for rel in entries)
    ):
        return root

    run.mkdir(parents=True, exist_ok=True)
    path = run / ZIP
    if not path.is_file() or digest(path) != SHA256:
        with TemporaryDirectory(dir=run) as folder:
            tmp = Path(folder) / ZIP
            with requests.get(URL, stream=True, timeout=(15, 120)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for block in r.iter_content(1024**2):
                        f.write(block)
            if digest(tmp) != SHA256:
                raise ValueError(f"Wrong SHA-256 for {ZIP}")
            tmp.replace(path)

    with TemporaryDirectory(dir=run) as tmp, ZipFile(path) as archive:
        # Extract only our own relative paths. Never trust archive filenames.
        for rel in entries:
            out = Path(tmp) / rel
            out.parent.mkdir(exist_ok=True)
            with archive.open(rel) as source, out.open("wb") as target:
                shutil.copyfileobj(source, target)
        root.mkdir(exist_ok=True)
        marker.unlink(missing_ok=True)
        for rel in entries:
            (root / rel).parent.mkdir(exist_ok=True)
            (Path(tmp) / rel).replace(root / rel)
        marker.write_text(SHA256)
    return root
