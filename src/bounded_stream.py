"""Independent deadline and parent-exit cleanup for opt-in benchmark jobs."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import quote


STARTUP = 1350
STALL = 30


def pending(sock, deadline):
    """EOF means the publisher exited. Only this run has the other socket."""
    jobs = set()
    heartbeat = time.monotonic() + STALL
    with sock.makefile("rb") as messages:
        sock.sendall(b"1")
        while (remaining := min(heartbeat, deadline) - time.monotonic()) > 0:
            sock.settimeout(remaining)
            try:
                line = messages.readline()
            except (TimeoutError, ConnectionError):
                break
            if not line or not line.endswith(b"\n"):
                break
            action, value = json.loads(line)
            if action == "add":
                jobs.add(value)
            elif action == "remove":
                jobs.discard(value)
            elif action == "deadline":
                deadline = value
            elif action == "heartbeat":
                heartbeat = time.monotonic() + STALL
    return jobs


def cancel_remaining(jobs):
    """Never enumerate or stop unrelated jobs, including jobs on the same sources."""
    if not jobs:
        return
    from cloud import Cloud

    for attempt in range(4):
        try:
            api = Cloud()
            with ThreadPoolExecutor(12) as pool:
                calls = {
                    job: pool.submit(
                        api.stop, "/video-jobs/v1/" + quote(job, safe="") + "/cancel"
                    )
                    for job in jobs
                }
                jobs = {job for job, future in calls.items() if future.exception()}
            if not jobs:
                return
        except RuntimeError:
            pass
        if attempt < 3:
            time.sleep(2)
    raise RuntimeError("Check Cloud Streaming for remaining benchmark jobs")


class Guard:
    def __init__(self, proc, sock, seconds, deadline):
        self.proc = proc
        self.sock = sock
        self.seconds = seconds
        self.deadline = deadline
        self.lock = threading.Lock()

    def check(self):
        if self.proc.poll() is not None or time.monotonic() >= self.deadline:
            raise RuntimeError("Benchmark cancellation guard exited or timed out")

    def send(self, action, value):
        with self.lock:
            try:
                self.check()
                self.sock.sendall(json.dumps([action, value]).encode() + b"\n")
            except (OSError, RuntimeError):
                # A successful API cancellation can overlap fallback cleanup.
                # Never suppress errors while registering or extending a job.
                if action != "remove":
                    raise

    async def keep_alive(self):
        import asyncio

        while True:
            self.send("heartbeat", None)
            await asyncio.sleep(3)

    def measuring(self, epoch, wait=0):
        # Include the final pose window's drain and a short cancellation grace.
        self.deadline = epoch + self.seconds + max(6, wait + 3)
        self.send("deadline", self.deadline)


@contextmanager
def watchdog(seconds):
    # No token or job ID on the command line. Child survives terminal signals.
    deadline = time.monotonic() + STARTUP + 25
    parent, child = socket.socketpair()
    with parent, child:
        proc = subprocess.Popen(
            [sys.executable, __file__, str(deadline)],
            stdin=child,
            start_new_session=True,
        )
        child.close()
        parent.settimeout(5)
        if parent.recv(1) != b"1":
            raise RuntimeError("Could not start the benchmark cancellation guard")
        try:
            yield Guard(proc, parent, seconds, deadline)
        finally:
            parent.close()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                # Cancellation retries must outlive the publisher on network failure.
                print(
                    "Background cleanup still active. Check Cloud Streaming.",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    with socket.socket(fileno=0) as pipe:
        outstanding = pending(pipe, float(sys.argv[1]))
    cancel_remaining(outstanding)
