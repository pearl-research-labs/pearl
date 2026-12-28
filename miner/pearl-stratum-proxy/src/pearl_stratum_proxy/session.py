"""One connected gateway."""

import asyncio
from typing import Any

from miner_utils import get_logger

from pearl_stratum_proxy import metrics
from pearl_stratum_proxy.protocol import encode_line

logger = get_logger(__name__)

# A gateway that leaves this much unread is wedged; drop it rather than buffer forever.
MAX_WRITE_BUFFER = 1 << 20


class Session:
    def __init__(self, writer: asyncio.StreamWriter) -> None:
        self.writer = writer
        self.peer = writer.get_extra_info("peername")
        self.host = self.peer[0] if self.peer else ""
        self.worker = "unknown"
        self.subscribed = False
        self.authorized = False
        self.invalid_messages = 0
        self.closed = False

    def write(self, data: bytes) -> None:
        if self.closed:
            return
        self.writer.write(data)
        if self.writer.transport.get_write_buffer_size() > MAX_WRITE_BUFFER:
            self.close(metrics.DROP_WEDGED)

    def reply(self, msg_id: Any, result: Any = None, error: Any = None) -> None:
        self.write(encode_line({"id": msg_id, "result": result, "error": error}))

    def close(self, reason: str = "") -> None:
        """Close once; a reason counts it as a proxy-initiated drop."""
        if self.closed:
            return
        self.closed = True
        if reason:
            logger.warning(f"Dropping gateway {self.peer} ({self.worker}): {reason}")
            metrics.SESSIONS_DROPPED.inc(self.worker, reason)
        if self.writer.transport.get_write_buffer_size():
            self.writer.transport.abort()  # A wedged peer never drains; don't wait for it.
        self.writer.close()
