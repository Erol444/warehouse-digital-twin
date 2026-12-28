"""Use a WHIP server's passive ICE-TCP candidate with aiortc's UDP transport.
Only media for this peer connection enters the local RFC 4571 framing adapter.
"""

import asyncio
import contextlib
import ipaddress


class Framing(asyncio.DatagramProtocol):
    def connection_made(self, transport):
        self.transport = transport
        self.addr = None
        self.probe = None

    def datagram_received(self, data, addr):
        if self.addr is None:
            self.addr = addr
        if self.addr == addr:
            self.writer.write(len(data).to_bytes(2, "big") + data)
            if self.probe is not None:
                self.probe.sent(data, self.writer)

    async def read(self, reader):
        while True:
            n = int.from_bytes(await reader.readexactly(2), "big")
            data = await reader.readexactly(n)
            if n and self.addr:
                self.transport.sendto(data, self.addr)


@contextlib.asynccontextmanager
async def tcp_answer(sdp, probe=None):
    candidates = [
        line.split()
        for line in sdp.splitlines()
        if line.startswith("a=candidate:") and "tcptype passive" in line
    ]
    c = next(
        (c for c in candidates if c[1] == "1" and ipaddress.ip_address(c[4]).is_global),
        None,
    )
    if not c:
        raise RuntimeError("No passive ICE-TCP candidate")
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(c[4], int(c[5])), timeout=6
    )
    loop = asyncio.get_running_loop()
    transport, framing = await loop.create_datagram_endpoint(
        Framing, local_addr=("127.0.0.1", 0)
    )
    framing.writer = writer
    if probe is not None:
        framing.probe = probe
        probe.transport = "tcp"
        probe.task = asyncio.create_task(probe.poll(writer))
    task = asyncio.create_task(framing.read(reader))
    try:
        port = transport.get_extra_info("sockname")[1]
        lines = [
            line for line in sdp.splitlines() if not line.startswith("a=candidate:")
        ]
        lines.insert(
            lines.index("a=end-of-candidates")
            if "a=end-of-candidates" in lines
            else len(lines),
            f"a=candidate:1 1 udp {c[3]} {transport.get_extra_info('sockname')[0]} {port} typ host",
        )
        yield "\r\n".join(lines) + "\r\n"
    finally:
        if probe is not None:
            probe.task.cancel()
            await asyncio.gather(probe.task, return_exceptions=True)
        task.cancel()
        with contextlib.suppress(
            asyncio.CancelledError, asyncio.IncompleteReadError, ConnectionError
        ):
            await task
        writer.close()
        transport.close()
