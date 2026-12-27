"""Publish the timestamped warehouse grids through private loopback RTSP sources."""

import asyncio
import io
import os
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from urllib.parse import quote

import av

from prepare import RUN


def required_binary(name):
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Install {name} and put it on PATH for Cloud Tracking or 18/36 sessions"
        )
    return str(Path(path).absolute())


def identity(data):
    """Reuse one connector registration and its named camera sources across runs."""
    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = data / "suffix"
    try:
        with path.open("x") as f:
            f.write(secrets.token_hex(4))
    except FileExistsError:
        pass
    suffix = path.read_text().strip()
    if not re.fullmatch("[0-9a-f]{8}", suffix):
        raise ValueError("Invalid warehouse connector identity suffix")
    return f"shift03-{suffix}"


@contextmanager
def process(args, env):
    # Stop the connector's own FFmpeg children as well on POSIX.
    proc = subprocess.Popen(
        args,
        env=env,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except ProcessLookupError:
                pass
            finally:
                proc.wait()


@contextmanager
def relay(names, env):
    """Start MediaMTX with just one TCP socket on IPv4 loopback."""
    binary = required_binary("mediamtx")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
    with tempfile.TemporaryDirectory(prefix="warehouse-rtsp-") as temp:
        conf = Path(temp) / "mediamtx.yml"
        conf.write_text(f"""logLevel: error
api: no
metrics: no
pprof: no
playback: no
rtsp: yes
rtspTransports: [tcp]
rtspAddress: {host}:{port}
rtmp: no
hls: no
webrtc: no
srt: no
moq: no
paths:
  all_others:
""")
        with process([binary, str(conf)], env) as proc:
            until = time.monotonic() + 5
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(
                        "MediaMTX failed to start. Check the installed version."
                    )
                try:
                    with socket.create_connection((host, port), 0.15):
                        break
                except OSError:
                    if time.monotonic() > until:
                        raise RuntimeError("MediaMTX did not start within five seconds")
                    time.sleep(0.03)
            yield [
                f"rtsp://{host}:{port}/stream{i:02d}_{name}"
                for i, name in enumerate(names)
            ]


async def pump(sender, url):
    """Remux the existing Annex B packets with their 90 kHz clock. Never re-encode."""
    packet = await sender.recv()
    # The first IDR carries SPS and PPS for the correct stream dimensions in the SDP.
    with av.open(io.BytesIO(bytes(packet)), format="h264", mode="r") as src:
        opts = {"rtsp_transport": "tcp", "flush_packets": "1"}
        with av.open(url, mode="w", format="rtsp", options=opts, timeout=3) as dst:
            stream = dst.add_stream_from_template(src.streams.video[0])
            while True:
                packet.stream = stream
                dst.mux_one(packet)
                packet = await sender.recv()


def connector_args(binary, data, slug, names, urls):
    args = [
        binary,
        "--no-ui",
        "--no-browser",
        "--no-thumbnails",
        "--net-discovery=false",
        "--data-dir",
        str(data),
        "--id",
        slug,
        "--name",
        "Shift 03 benchmark",
    ]
    for name, url in zip(names, urls, strict=True):
        if not url.startswith("rtsp://127.0.0.1:"):
            raise ValueError("Only local warehouse streams may be registered")
        args.extend(["--rtsp", f"{name}={url}"])
    return args


async def identify(api, names):
    """Wait for all source registrations before requesting any paid previews."""
    for _ in range(27):
        sources = (await asyncio.to_thread(api.call, "GET", "/video-sources/v1"))[
            "sources"
        ]
        ids = {}
        for src in sources:
            name = src["name"]
            if name in names and src["status"] in ("connected", "ready", "online"):
                if name in ids:
                    raise RuntimeError("Duplicate connected warehouse sources")
                ids[name] = quote(src["id"], safe="")
        if len(ids) == len(names):
            return [ids[name] for name in names]
        await asyncio.sleep(1.25)
    raise RuntimeError("Warehouse connector sources did not become ready")


async def watch(proc):
    while proc.poll() is None:
        await asyncio.sleep(0.5)
    raise RuntimeError("Roboflow connector stopped unexpectedly")


@asynccontextmanager
async def registered_sources(api, senders):
    """Keep local transport alive until the last registered-source preview closes."""
    binary = required_binary("rfv-connector")
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise RuntimeError("Set ROBOFLOW_API_KEY before launching the connector")
    data = RUN / "connector"
    slug = identity(data)
    names = [f"{slug}-{i}" for i in range(len(senders))]
    env = {
        k: os.environ[k]
        for k in ("PATH", "HOME", "TMPDIR", "SYSTEMROOT")
        if k in os.environ
    }
    with relay(names, env) as urls:
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(pump(s, url))
                for s, url in zip(senders, urls, strict=True)
            ]
            try:
                await asyncio.sleep(1)
                args = connector_args(binary, data, slug, names, urls)
                with process(args, dict(env, ROBOFLOW_API_KEY=key)) as proc:
                    tasks.append(group.create_task(watch(proc)))
                    yield await identify(api, names)
            finally:
                for task in tasks:
                    task.cancel()
