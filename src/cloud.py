"""Roboflow Cloud Streaming. Previews and opt-in bounded benchmark jobs."""

import asyncio
import contextlib
import os
import time
import uuid
from urllib.parse import quote

import cv2 as cv
import requests
from aiortc import (
    RTCRtpSender,
    RTCSessionDescription,
)


class Cloud:
    def __init__(self):
        self.headers = {"Authorization": "Bearer " + os.environ["ROBOFLOW_API_KEY"]}
        self.prefix = ""
        ws = self.call("GET", "/")["workspace"]
        self.prefix = "/" + quote(ws, safe="")

    def call(self, method, path, body=None, *, params=None):
        headers = self.headers.copy()
        if method == "POST":
            headers["Idempotency-Key"] = str(uuid.uuid4())
        # Only repeat reads or preview renewals. Never start a second job
        # after an ambiguous response to a create request.
        retryable = method == "GET" or path.endswith(
            ("/hold-preview", "/results/subscribe")
        )
        for attempt in range(3):
            try:
                r = requests.request(
                    method,
                    "https://api.roboflow.com" + self.prefix + path,
                    headers=headers,
                    json=body,
                    params=params,
                    timeout=(5, 16),
                )
                if (
                    not retryable
                    or r.status_code not in (502, 503, 504)
                    or attempt == 2
                ):
                    break
            except (requests.Timeout, requests.ConnectionError):
                if not retryable or attempt == 2:
                    raise RuntimeError(
                        "Could not reach Roboflow. Check your connection."
                    ) from None
            time.sleep(1 + attempt)
        if not r.ok:
            msg = (
                "Check the API key and its workspace permissions."
                if r.status_code in (401, 403)
                else "Check the project or Cloud Streaming dashboard."
            )
            raise RuntimeError(
                f"Roboflow {path.split('/')[-1]} returned {r.status_code}: {msg}"
            )
        return r.json()

    @contextlib.contextmanager
    def source(self):
        info = self.call(
            "POST", "/video-sources/v1/temporary", {"name": "Warehouse twin preview"}
        )
        sid = quote(info["sourceId"], safe="")
        try:
            yield sid, info["whipUrl"]
        finally:
            self.stop("/video-sources/v1/" + sid + "/stop-session")

    def stop(self, path):
        for attempt in range(3):
            try:
                self.call("POST", path, {})
                return
            except (RuntimeError, requests.RequestException):
                if attempt == 2:
                    raise
                time.sleep(1)

    @contextlib.contextmanager
    def job(self, sid, spec, *, fps=30, size="s", guard=None):
        if guard is not None:
            guard.check()
        placement = getattr(self, "placement", {})
        job = self.call(
            "POST",
            f"/video-sources/v1/{sid}/jobs",
            dict(
                workflowSpecification=spec,
                mode="stream",
                purpose="preview" if guard is None else "deployment",
                processorSize=f"gpu-{size}-v1",
                recoveryPolicy="none",
                maxFps=min(fps, getattr(self, "inference_cap", fps)),
                **(
                    {"cell": placement[sid]}
                    if guard is not None and sid in placement
                    else {}
                ),
                **(
                    {"captureBufferSize": 1}
                    if any(
                        "keypoint_detection_model" in step["type"]
                        for step in spec["steps"]
                    )
                    else {}
                ),
            ),
        )["job"]
        path = "/video-jobs/v1/" + quote(job["id"], safe="")
        try:
            if guard is not None:
                guard.send("add", job["id"])
            price = job.get("processingPrice", {}).get("creditsPerHour")
            if (
                price is not None
                and float(price) > {"s": 0.1, "m": 0.2, "l": 0.4}[size]
            ):
                raise RuntimeError(
                    "Cloud Streaming rate exceeds the standard hourly rate"
                )
            yield path
        finally:
            self.stop(path + "/cancel")
            if guard is not None:
                guard.send("remove", job["id"])


def workflow(model_id):
    return dict(
        version="1.0",
        inputs=[dict(type="InferenceImage", name="image")],
        steps=[
            dict(
                name="clock",
                type="roboflow_core/qr_code_detector@v1",
                images="$inputs.image",
            ),
            dict(
                type="roboflow_core/roboflow_object_detection_model@v2",
                name="detect",
                image="$inputs.image",
                model_id=model_id,
                confidence=0.10,
            ),
        ],
        outputs=[
            dict(type="JsonField", name="clock", selector="$steps.clock.predictions"),
            dict(
                type="JsonField",
                name="predictions",
                selector="$steps.detect.predictions",
            ),
        ],
    )


async def connect(pc, url, track, stack):
    tr = pc.addTransceiver(track, direction="sendonly")
    tr.setCodecPreferences(
        [
            c
            for c in RTCRtpSender.getCapabilities("video").codecs
            if c.mimeType == "video/H264"
        ]
    )
    await pc.setLocalDescription(await pc.createOffer())
    try:
        r = await asyncio.to_thread(
            requests.post,
            url,
            data=pc.localDescription.sdp,
            headers={"Content-Type": "application/sdp"},
            timeout=12,
        )
        r.raise_for_status()
    except requests.RequestException:
        raise RuntimeError("WHIP signaling failed") from None
    from ice_tcp import tcp_answer

    probe = getattr(track, "probe", None)
    if probe is not None:
        probe.candidates = sorted(
            {
                line.split()[2].lower()
                for line in r.text.splitlines()
                if line.startswith("a=candidate:")
                and len(line.split()) > 2
                and line.split()[2].lower() in ("tcp", "udp")
            }
        )
    try:
        answer = await stack.enter_async_context(tcp_answer(r.text, probe))
    except (RuntimeError, OSError):
        if probe is not None:
            probe.transport = "native"
        answer = r.text  # Native ICE-UDP when passive TCP is unavailable.
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer, type="answer"))
    for _ in range(150):
        if pc.connectionState == "connected" and track.count >= 5:
            return
        if pc.connectionState == "failed":
            break
        await asyncio.sleep(0.1)
    raise RuntimeError(
        "WHIP media connection failed. Check outbound ICE-TCP and retry."
    )


def read_frames(run, cam, indices):
    cap = cv.VideoCapture(
        str(run / "videos" / f"{cam}.mp4"), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2]
    )
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, indices[0])
        pos = indices[0]
        for j in indices:
            while pos < j:
                if not cap.grab():
                    raise ValueError(f"Cannot skip to {cam} {j}")
                pos += 1
            ok, img = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {cam} {j}")
            yield j, img
            pos += 1
    finally:
        cap.release()
