"""JSON-RPC client for talking to pearl-gateway over UDS or TCP."""

from __future__ import annotations

import errno
import functools
import json
import os
import selectors
import socket
import threading
import time
from contextlib import AbstractContextManager, suppress
from types import TracebackType
from typing import Any

from miner_utils import get_logger
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import STATE_WINDOW_DEPTH, MiningJob
from pearl_gateway.config import MinerRpcConfig
from pearl_mining import BlockHeader, IncompleteBlockHeader, PlainProofV4

from .protocol import bits_to_target

_LOGGER = get_logger(__name__)
_CONNECT_POLL_INTERVAL_SECONDS = 0.05
# How long opening a gateway connection may take: a local or LAN gateway accepts at once.
_CONNECT_TIMEOUT_SECONDS = 2.0
_RECV_BYTES = 1 << 16
# How long one gateway request and its whole reply may take. A poll's deadline stays under the manager's
# stale-job threshold (3 s), so a gateway that accepts requests but never answers
# retires the job like an unreachable one. The gateway queues a proof before replying.
_POLL_RPC_TIMEOUT_SECONDS = 2.0
_SUBMIT_RPC_TIMEOUT_SECONDS = 30.0

# Valid 76-byte header + linked parent for MINER_NO_GATEWAY offline runs. Target 1, so
# offline mining never wins: an offline run cannot submit, and each win would still open
# a proof on the host and slow serving (a tile's lottery threshold is the target times
# its rows, columns and k, so even 0x1D00FFFF let GLM-5.3 win tens of times a second).
_DUMMY_NBITS = 0x03000001


@functools.cache
def _dummy_block(height: int) -> BlockHeader:
    """Block ``height`` of the offline chain; each extends the one before it."""
    prev = b"\xde\xad\xba\xbe" * 8 if height == 0 else _dummy_block(height - 1).block_hash()
    return BlockHeader(
        IncompleteBlockHeader(
            version=1,
            prev_block=prev,
            merkle_root=b"\x00" * 32,
            timestamp=height,
            nbits=_DUMMY_NBITS,
        ),
        bytes(32),
    )


def _dummy_job(epoch: int) -> MiningJob:
    """The offline job for ``epoch``: it builds on block ``epoch`` of one growing chain and,
    as on a live chain, carries its recent ancestors, so a B keyed to one of them stays
    valid for a few job changes and the next B can be prepared ahead."""
    parent = _dummy_block(epoch)
    header = IncompleteBlockHeader(
        version=1,
        prev_block=bytes(parent.block_hash()),
        merkle_root=b"\x00" * 32,
        timestamp=epoch,
        nbits=_DUMMY_NBITS,
    )
    ancestors = [
        bytes(_dummy_block(h).to_bytes())
        for h in range(epoch, max(epoch - STATE_WINDOW_DEPTH, -1), -1)
    ]
    return MiningJob(
        bytes(header.to_bytes()),
        bits_to_target(_DUMMY_NBITS),
        CertificateVersion.PLAIN_FP8,
        ancestors,
    )


class JSONRPCClient:
    """Newline-delimited JSON-RPC 2.0 client over UDS or TCP."""

    def __init__(
        self,
        gateway_params: MinerRpcConfig,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._socket = self._connect_socket(gateway_params, stop_event)
        self._received = b""
        self._request_id = 0

    def _connect_socket(
        self,
        gateway_params: MinerRpcConfig,
        stop_event: threading.Event | None = None,
    ) -> socket.socket:
        if stop_event is not None and stop_event.is_set():
            raise ConnectionAbortedError("Connection aborted")
        sock: socket.socket | None = None
        try:
            if gateway_params.transport == "tcp":
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._connect_tcp(sock, (gateway_params.host, gateway_params.port), stop_event)
                _LOGGER.info(f"Connected to {gateway_params.host}:{gateway_params.port}")
            else:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(_CONNECT_TIMEOUT_SECONDS)
                sock.connect(gateway_params.socket_path)
                sock.settimeout(None)
                _LOGGER.info(f"Connected to {gateway_params.socket_path}")
        except Exception as e:
            if sock is not None:
                with suppress(OSError):
                    sock.close()
            _LOGGER.debug(f"Failed to connect: {e}")
            raise
        return sock

    @staticmethod
    def _connect_tcp(
        sock: socket.socket,
        address: tuple[str, int],
        stop_event: threading.Event | None,
    ) -> None:
        deadline = time.monotonic() + _CONNECT_TIMEOUT_SECONDS
        sock.setblocking(False)
        try:
            err = sock.connect_ex(address)
            if err in (errno.EINPROGRESS, errno.EWOULDBLOCK, errno.EALREADY):
                with selectors.DefaultSelector() as selector:
                    selector.register(sock, selectors.EVENT_WRITE)
                    while True:
                        if stop_event is not None and stop_event.is_set():
                            raise ConnectionAbortedError("Connection aborted")
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"connecting to {address[0]}:{address[1]} took over "
                                f"{_CONNECT_TIMEOUT_SECONDS:g}s"
                            )
                        if selector.select(timeout=_CONNECT_POLL_INTERVAL_SECONDS):
                            err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                            break
            if err != 0:
                raise OSError(err, os.strerror(err))
        finally:
            sock.setblocking(True)

    def close(self) -> None:
        # Shut down first so any blocked read in another thread wakes immediately.
        with suppress(OSError):
            self._socket.shutdown(socket.SHUT_RDWR)
        self._socket.close()

    def call(self, method: str, params: Any = None, *, timeout: float | None = None) -> Any:
        """Send one request and return its result, taking at most ``timeout`` seconds for the
        whole exchange (None: no limit). A timeout closes the connection."""
        self._request_id += 1
        request = {
            "jsonrpc": "2.0",
            "method": method,
            "id": self._request_id,
            "params": params if params is not None else {},
        }
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            self._socket.settimeout(_remaining(deadline))
            self._socket.sendall(json.dumps(request).encode() + b"\n")
            line = self._read_line(deadline)
        except TimeoutError:
            # A reply may be half read: drop the connection rather than resync it.
            self.close()
            raise TimeoutError(f"gateway did not answer {method} within {timeout:g}s") from None
        if not line:
            raise ConnectionError("Connection closed by remote host")
        response = json.loads(line.strip())
        if "error" in response:
            error = response["error"]
            raise Exception(f"JSON-RPC error {error.get('code')}: {error.get('message')}")
        if response.get("id") != self._request_id:
            raise Exception(
                f"Response ID mismatch: expected {self._request_id}, got {response.get('id')}"
            )
        return response.get("result")

    def _read_line(self, deadline: float | None) -> bytes:
        """The next reply line (empty once the gateway closed the connection), by ``deadline``
        however the reply is fragmented."""
        while (end := self._received.find(b"\n")) < 0:
            self._socket.settimeout(_remaining(deadline))
            chunk = self._socket.recv(_RECV_BYTES)
            if not chunk:
                return b""
            self._received += chunk
        line, self._received = self._received[: end + 1], self._received[end + 1 :]
        return line


def _remaining(deadline: float | None) -> float | None:
    """Seconds left until ``deadline`` (None: no deadline); TimeoutError once it passed."""
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


class MiningClient(AbstractContextManager):
    """Persistent gateway connection for job polling and proof submission."""

    def __init__(
        self,
        miner_rpc_config: MinerRpcConfig,
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.client = JSONRPCClient(miner_rpc_config, stop_event=stop_event)

    def get_mining_info(self) -> MiningJob:
        return MiningJob.from_dict(
            self.client.call("getMiningInfo", timeout=_POLL_RPC_TIMEOUT_SECONDS)
        )

    def submit_plain_proof(self, plain_proof: PlainProofV4, mining_job: MiningJob) -> None:
        self.client.call(
            "submitPlainProof",
            {"plain_proof": plain_proof.to_base64(), "mining_job": mining_job.to_dict()},
            timeout=_SUBMIT_RPC_TIMEOUT_SECONDS,
        )

    def increment_inner_hash_counter(self, amount: int) -> None:
        """Report inner hashes performed since the last report."""
        self.client.call(
            "incrementInnerHashCounter", {"amount": amount}, timeout=_POLL_RPC_TIMEOUT_SECONDS
        )

    def close(self) -> None:
        self.client.close()

    def __exit__(
        self,
        type_: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class DummyMiningClient(MiningClient):
    """Offline client for ``MINER_NO_GATEWAY=true`` runs.

    With ``rotate_s`` > 0 the job moves to a new parent block every ``rotate_s`` seconds,
    as a gateway's would when the chain advances; otherwise the job never changes.
    """

    def __init__(self, rotate_s: float = 0.0) -> None:
        self._rotate_s = rotate_s
        self._start = time.monotonic()

    def get_mining_info(self) -> MiningJob:
        epoch = int((time.monotonic() - self._start) // self._rotate_s) if self._rotate_s > 0 else 0
        return _dummy_job(epoch)

    def submit_plain_proof(self, plain_proof: PlainProofV4, mining_job: MiningJob) -> None:
        raise RuntimeError("DummyMiningClient does not submit proofs")

    def increment_inner_hash_counter(self, amount: int) -> None:
        pass  # No gateway to report to.

    def close(self) -> None:
        pass
