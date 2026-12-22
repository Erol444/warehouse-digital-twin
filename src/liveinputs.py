"""Read calibrated raw circular fisheyes over RTSP/TCP, one worker per camera."""

import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit

import av
import cv2 as cv
import numpy as np

from labinputs import normalize_fisheye


def _array(config, key, shape):
    value = np.asarray(config.get(key), float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {key} with shape {shape}")
    return value


def _calibration(config):
    size = _array(config, "size", (2,))
    if np.any(size % 1) or np.min(size) < 1:
        raise ValueError("Expected the decoded frame width and height")
    diameter = float(config.get("diameter", min(size)))
    if not 0 < diameter <= min(size):
        raise ValueError("Expected the raw fisheye diameter in source pixels")
    k = _array(config, "K", (3, 3))
    d = _array(config, "D", (4,))
    c = _array(config, "C", (3,))
    if c[2] <= 0 or min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Expected positive camera height and calibrated fisheye K")
    if ("points" in config) == ("H" in config):
        raise ValueError("Supply H or at least four [u,v,X,Y] floor correspondences")
    if "points" in config:
        points = np.asarray(config["points"], float)
        if (
            points.ndim != 2
            or points.shape[1] != 4
            or len(points) < 4
            or not np.isfinite(points).all()
        ):
            raise ValueError("Expected four or more finite [u,v,X,Y] rows")
        uv = np.ascontiguousarray(points[:, :2]).reshape(-1, 1, 2)
        rays = cv.fisheye.undistortPoints(uv, k, d).reshape(-1, 2)
        if not np.isfinite(rays).all() or np.max(np.abs(rays)) > 1e4:
            raise ValueError("Control points must be inside the usable fisheye")
        h, _ = cv.findHomography(rays, np.ascontiguousarray(points[:, 2:]), 0)
    else:
        h = _array(config, "H", (3, 3))
    if h is None or not np.isfinite(h).all() or np.linalg.matrix_rank(h) != 3:
        raise ValueError("Degenerate floor calibration. Use well-spread floor points")
    raw = dict(
        cam=config["cam"],
        C=c.tolist(),
        D=d.tolist(),
        H=h.tolist(),
        K=k.tolist(),
        lens="fisheye",
    )
    # Normalize intrinsics once. D and H are expressed in normalized rays.
    k[:2, :2] *= 1024 / diameter
    k[:2, 2] = 512
    return dict(raw, K=k.tolist()), raw, tuple(size.astype(int)), diameter


class _Reader:
    def __init__(self, name, url, verify, raw, size, diameter):
        self._stop = threading.Event()
        self._latest = None
        self.status = "connecting"
        self._worker = threading.Thread(
            target=self._decode,
            name=f"fisheye-{name}",
            daemon=True,
            args=(url, verify, raw, size, diameter),
        )
        self._worker.start()

    def _decode(self, url, verify, raw, size, diameter):
        options = {
            "rtsp_transport": "tcp",
            "analyzeduration": "200000",
            "probesize": "65536",
        }
        if urlsplit(url).scheme == "rtsps":
            options["tls_verify"] = "1" if verify else "0"
        while not self._stop.is_set():
            try:
                with av.open(
                    url, format="rtsp", options=options, timeout=(5.0, 2.0)
                ) as stream:
                    for frame in stream.decode(video=0):
                        if self._stop.is_set():
                            break
                        if (frame.width, frame.height) != size:
                            self.status = "resolution differs from calibration"
                            return
                        image, _ = normalize_fisheye(
                            frame.to_ndarray(format="bgr24"), raw, diameter=diameter
                        )
                        self._latest = time.monotonic(), image
                        self.status = "receiving"
            except Exception as exc:
                # FFmpeg exception text may contain credentials and URL path tokens.
                self.status = f"reconnecting ({type(exc).__name__})"
            finally:
                self._latest = None
            self._stop.wait(1.0)

    def read(self, index):
        """Return the newest frame immediately, or None while disconnected."""
        latest = self._latest
        if self._stop.is_set() or latest is None or time.monotonic() - latest[0] > 2.0:
            return None
        return latest[1]

    def close(self):
        self._stop.set()
        self._worker.join(timeout=5.5)
        self._latest = None
        self.status = "closed"


def open_site(path):
    """Validate all camera metadata before starting any network connections."""
    data = json.loads(Path(path).read_text())
    cameras = data.get("cameras") if isinstance(data, dict) else None
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("Expected a nonempty cameras list")
    rig, settings, readers = [], {}, {}
    for config in cameras:
        number = config.get("cam")
        if type(number) is not int or not 0 <= number <= 99:
            raise ValueError("Use camera numbers 0 through 99")
        name = f"F{number:02}"
        if name in settings:
            raise ValueError(f"Duplicate camera {name}")
        env = config.get("url_env", "")
        if not isinstance(env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
            raise ValueError(f"Set {name} url_env to an environment variable name")
        url = os.getenv(env, "").strip()
        try:
            parts = urlsplit(url)
            valid = (
                parts.scheme in ("rtsp", "rtsps") and parts.hostname and parts.port != 0
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"{name} needs an RTSP or RTSPS URL in {env}")
        verify = config.get("tls_verify", True)
        if type(verify) is not bool:
            raise ValueError("tls_verify must be a boolean")
        cam, raw, size, diameter = _calibration(config)
        rig.append(cam)
        settings[name] = (url, verify, raw, size, diameter)
    try:
        for name, params in settings.items():
            readers[name] = _Reader(name, *params)
    except BaseException:
        for reader in readers.values():
            reader.close()
        raise
    return rig, readers
