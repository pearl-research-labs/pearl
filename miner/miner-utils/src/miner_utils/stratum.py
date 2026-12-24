"""Stratum v1 client side shared by pearl-gateway (pool mode) and pearl-stratum-proxy.

- URL dialect: stratum+ssl:// and stratum+tls:// mean TLS, stratum+tcp:// and
  stratum:// mean plaintext; the port defaults to 3333.
- AsyncJSONRPCClient multiplexes requests/responses over one stream.
- AsyncStratumConnection owns connect (TLS or TCP), reconnect with backoff, and
  the listen loop that routes responses to pending calls and notifications to
  the owner.
"""

import asyncio
import contextlib
import json
import ssl
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from miner_utils.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_STRATUM_PORT = 3333

METHOD_SUBSCRIBE = "mining.subscribe"
METHOD_AUTHORIZE = "mining.authorize"
METHOD_SUBMIT = "mining.submit"
METHOD_NOTIFY = "mining.notify"
METHOD_SET_DIFFICULTY = "mining.set_difficulty"

# Pearl pools read a start share difficulty from the authorize password as a
# ";"-separated "d=N" part.
_DIFFICULTY_PREFIX = "d="

# The pool's generic Stratum error code.
_ERR_OTHER = 20


def with_difficulty(password: str, difficulty: int | None) -> str:
    """Append ``d=N`` to a Stratum password; unchanged when difficulty is None."""
    if difficulty is None:
        return password
    return ";".join(p for p in (password, f"{_DIFFICULTY_PREFIX}{difficulty}") if p)


def strip_difficulty(password: str) -> str:
    """The password without its ``d=N`` part."""
    return ";".join(p for p in password.split(";") if not p.startswith(_DIFFICULTY_PREFIX))


def stratum_host(url: str) -> str | None:
    """The endpoint's hostname, or None when the URL has no host."""
    return urlsplit(url).hostname


def stratum_port(url: str) -> int:
    return urlsplit(url).port or DEFAULT_STRATUM_PORT


_TLS_SCHEMES = frozenset({"stratum+ssl", "stratum+tls"})
_PLAINTEXT_SCHEMES = frozenset({"stratum+tcp", "stratum"})


def stratum_uses_tls(url: str) -> bool:
    """Raises ValueError on an unknown scheme: a typo such as ``stratums://``
    must not silently mean plaintext."""
    scheme = urlsplit(url).scheme
    if scheme not in _TLS_SCHEMES | _PLAINTEXT_SCHEMES:
        raise ValueError(
            f"Unknown Stratum URL scheme {scheme!r}: use stratum+ssl:// or stratum+tls:// "
            "for TLS, stratum+tcp:// or stratum:// for plaintext"
        )
    return scheme in _TLS_SCHEMES


def bits_to_target(bits: int) -> int:
    """Decode compact nbits: target = mantissa * 2**(8*(exponent-3))."""
    exponent = (bits >> 24) & 0xFF
    mantissa = bits & 0xFFFFFF
    if exponent < 3:
        return mantissa >> (8 * (3 - exponent))
    return mantissa * (1 << (8 * (exponent - 3)))


class PoolConfig(BaseSettings):
    """Pool Stratum connection configuration (pool mode).

    Setting POOL_STRATUM_URL switches the gateway from solo to pool mode.

    Environment variables override defaults:
    - POOL_STRATUM_URL (e.g. stratum+ssl://host:3443)
    - POOL_MINING_ADDRESS (the address the pool pays; the gateway falls back to PEARLD_MINING_ADDRESS)
    - POOL_WORKER (required)
    - POOL_PASSWORD
    - POOL_RECONNECT_DELAY_SECONDS
    - POOL_MAX_RECONNECT_DELAY_SECONDS
    - POOL_DIFFICULTY
    """

    model_config = SettingsConfigDict(env_prefix="POOL_")

    stratum_url: str
    mining_address: str | None = None
    # Names this rig on the pool and in proxy metrics; no default, so rigs never collide.
    worker: str
    password: str = "x"
    reconnect_delay_seconds: int = Field(default=1, gt=0)
    max_reconnect_delay_seconds: int = Field(default=60, gt=0)
    # Start share difficulty, a whole number in the pool's unit, sent as d=N in the password.
    difficulty: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_stratum_url(self) -> "PoolConfig":
        if stratum_host(self.stratum_url) is None:
            raise ValueError("POOL_STRATUM_URL must include a host, e.g. stratum+ssl://host:3333")
        stratum_uses_tls(self.stratum_url)  # Fail at load, not at connect.
        if self.max_reconnect_delay_seconds < self.reconnect_delay_seconds:
            raise ValueError(
                "POOL_MAX_RECONNECT_DELAY_SECONDS must be >= POOL_RECONNECT_DELAY_SECONDS"
            )
        return self

    @property
    def authorize_password(self) -> str:
        """POOL_PASSWORD, with POOL_DIFFICULTY appended as ``d=N``."""
        return with_difficulty(self.password, self.difficulty)

    @property
    def stratum_host(self) -> str:
        return stratum_host(self.stratum_url)  # type: ignore[return-value]

    @property
    def stratum_port(self) -> int:
        return stratum_port(self.stratum_url)

    @property
    def stratum_tls(self) -> bool:
        return stratum_uses_tls(self.stratum_url)


# The extranonce lives in the coinbase scriptSig (≤100 bytes alongside the
# height push and pool flags), so 32 is already generous. A larger value is
# either a buggy or hostile pool; clamping to 0 disables the feature rather
# than letting it force huge allocations downstream.
MAX_EXTRANONCE2_SIZE = 32


def parse_extranonce2_size(value: Any) -> int:
    """Return a safe extranonce2 byte size, or 0 (feature off) for anything
    out of range. JSON ints arrive as Python ``int``; anything else means the
    pool is broken, so treat it as feature-off rather than guessing."""
    # type() is intentional: bool/float/str are all "broken pool" → 0.
    if type(value) is not int:
        return 0
    if not 0 <= value <= MAX_EXTRANONCE2_SIZE:
        logger.warning(
            f"Pool advertised extranonce2_size={value}, ignoring "
            f"(valid range 0..{MAX_EXTRANONCE2_SIZE})"
        )
        return 0
    return value


def parse_subscribe_result(result: Any) -> tuple[bytes, int]:
    """[[subscriptions...], extranonce1, extranonce2_size?] -> (extranonce1, extranonce2_size)."""
    extranonce1 = bytes.fromhex(result[1])
    size = parse_extranonce2_size(result[2]) if len(result) > 2 and result[2] is not None else 0
    return extranonce1, size


def build_request(request_id: int, method: str, params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "method": method, "id": request_id, "params": params}


class JSONRPCError(Exception):
    def __init__(self, error: Any) -> None:
        self.error = error
        self.code: Any = None
        if isinstance(error, dict):
            code = error.get("code")
            message = error.get("message", str(error))
        elif isinstance(error, list | tuple):
            code = error[0] if len(error) > 0 else None
            message = error[1] if len(error) > 1 else str(error)
        else:
            code = None
            message = str(error)
        self.code = code
        super().__init__(f"JSON-RPC error {code}: {message}")


class AsyncJSONRPCClient:
    """Async JSON-RPC request helper for an existing newline-delimited stream."""

    def __init__(
        self,
        writer: asyncio.StreamWriter,
        *,
        request_timeout_seconds: int = 30,
    ) -> None:
        self._writer = writer
        self._request_timeout_seconds = request_timeout_seconds
        self._request_id = 0
        self._pending_requests: dict[int, asyncio.Future[Any]] = {}

    @staticmethod
    def is_response_message(message: dict[str, Any]) -> bool:
        return "id" in message and message["id"] is not None and "method" not in message

    async def call(self, method: str, params: Any = None) -> Any:
        """Send a JSON-RPC request and wait for its matching response."""
        self._request_id += 1
        request_id = self._request_id
        payload = (
            json.dumps(
                build_request(
                    request_id,
                    method,
                    params if params is not None else [],
                )
            )
            + "\n"
        )

        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending_requests[request_id] = future

        try:
            # Covers the write too: a peer that stops reading blocks drain() forever.
            async with asyncio.timeout(self._request_timeout_seconds):
                self._writer.write(payload.encode())
                await self._writer.drain()
                return await future
        except TimeoutError:
            raise TimeoutError(f"JSON-RPC call {method} timed out") from None
        finally:
            self._pending_requests.pop(request_id, None)

    def handle_response(self, message: dict[str, Any]) -> None:
        """Resolve a pending request from a JSON-RPC response message."""
        request_id = message["id"]
        future = self._pending_requests.pop(request_id, None)
        if future is None or future.done():
            return
        if message.get("error"):
            future.set_exception(JSONRPCError(message["error"]))
        else:
            future.set_result(message.get("result"))

    def fail_all_pending(self, reason: str) -> None:
        for future in self._pending_requests.values():
            if not future.done():
                future.set_exception(ConnectionError(reason))
        self._pending_requests.clear()


# Bound a single Stratum line in either direction. A ZKCertificate submit is
# ~80 KB base16; 512 KB leaves generous headroom while capping what one line
# can allocate.
READER_BUFFER_LIMIT = 2**19

# Runs after every (re)connect, with the listener already routing responses,
# so it can issue calls through the connection. Raising aborts the attempt
# and the connection loop reconnects with backoff.
HandshakeCallback = Callable[[], Awaitable[None]]

# Receives every server-initiated notification as (method, raw params).
NotificationCallback = Callable[[str, list[Any]], Awaitable[None]]


class AsyncStratumConnection:
    """Persistent newline-delimited JSON-RPC connection with reconnect.

    start() launches the connection loop: connect, run the owner's handshake,
    then stay connected until the peer drops or an error occurs, reconnecting
    with exponential backoff.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        tls: bool,
        reconnect_delay_seconds: int,
        max_reconnect_delay_seconds: int,
        handshake: HandshakeCallback,
        on_notification: NotificationCallback,
        on_disconnect: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._tls = tls
        self._reconnect_delay_seconds = reconnect_delay_seconds
        self._max_reconnect_delay_seconds = max_reconnect_delay_seconds
        self._handshake = handshake
        self._on_notification = on_notification
        self._on_disconnect = on_disconnect

        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._rpc_client: AsyncJSONRPCClient | None = None
        self._loop_task: asyncio.Task | None = None
        self._running = False

    @property
    def is_connected(self) -> bool:
        return self._running and self._writer is not None and not self._writer.is_closing()

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._loop_task = asyncio.create_task(self._connection_loop())

    async def stop(self) -> None:
        self._running = False
        if self._loop_task is not None:
            self._loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._loop_task
            self._loop_task = None
        await self._close_connection()

    async def call(self, method: str, params: list[Any]) -> Any:
        """Send a JSON-RPC request and wait for the matching response."""
        if self._rpc_client is None:
            raise ConnectionError("Stratum connection is not established")
        return await self._rpc_client.call(method, params)

    def disconnect(self) -> None:
        """Drop the current connection; the connection loop reconnects."""
        if self._writer is not None:
            # Not close(): that waits to flush, which a stalled peer never allows.
            self._writer.transport.abort()

    async def _connection_loop(self) -> None:
        backoff = self._reconnect_delay_seconds

        while self._running:
            try:
                await self._connect()
                # The listener starts first so handshake calls can have their
                # responses routed; the group then holds the connection open
                # until the listener returns (peer closed) or either side
                # fails, which cancels the other.
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(self._listen())
                    await self._handshake()
                    backoff = self._reconnect_delay_seconds
            except* Exception:
                logger.exception("Pool connection error, reconnecting")
            finally:
                await self._close_connection()
                if self._on_disconnect is not None:
                    try:
                        await self._on_disconnect()
                    except Exception:
                        logger.exception("Error in pool disconnect handler")

            if not self._running:
                break

            logger.info(f"Reconnecting to pool in {backoff}s")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, self._max_reconnect_delay_seconds)

    async def _connect(self) -> None:
        ssl_ctx = ssl.create_default_context() if self._tls else None
        server_hostname = self._host if self._tls else None
        transport = "TLS" if self._tls else "plain TCP"

        logger.info(f"Connecting to pool at {self._host}:{self._port} ({transport})")
        self._reader, self._writer = await asyncio.open_connection(
            self._host,
            self._port,
            ssl=ssl_ctx,
            server_hostname=server_hostname,
            limit=READER_BUFFER_LIMIT,
        )
        logger.info(f"{transport} connection established")
        self._rpc_client = AsyncJSONRPCClient(self._writer)

    async def _close_connection(self) -> None:
        if self._rpc_client is not None:
            self._rpc_client.fail_all_pending("connection closed")
        if self._writer is not None and not self._writer.is_closing():
            self._writer.close()
            with contextlib.suppress(Exception):
                await self._writer.wait_closed()
        self._writer = None
        self._reader = None
        self._rpc_client = None

    async def _listen(self) -> None:
        """Read lines from the peer and dispatch responses / notifications."""
        assert self._reader is not None
        while True:
            line = await self._reader.readline()
            if not line:
                logger.warning("Pool connection closed by remote")
                if self._rpc_client is not None:
                    # A handshake awaiting a response in the parent task would
                    # otherwise dangle until its RPC timeout: the TaskGroup
                    # only exits (and cleanup only runs) once that await
                    # resolves, and nobody else fails it on a clean EOF.
                    self._rpc_client.fail_all_pending("connection closed by remote")
                return

            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(f"Ignoring non-JSON line from pool: {line!r}")
                continue
            if not isinstance(msg, dict):
                logger.warning(f"Ignoring non-object message from pool: {line!r}")
                continue

            if AsyncJSONRPCClient.is_response_message(msg):
                if self._rpc_client is not None:
                    self._rpc_client.handle_response(msg)
            elif "method" in msg:
                await self._dispatch_notification(msg, line)
            else:
                logger.debug(f"Unhandled pool message: {msg}")

    async def _dispatch_notification(self, msg: dict[str, Any], line: bytes) -> None:
        params = msg.get("params", [])
        if not isinstance(params, list):
            # Stratum params are positional; an explicit null/object payload
            # would blow up the owner's handlers.
            logger.warning(f"Ignoring notification with non-list params: {line!r}")
            return
        try:
            await self._on_notification(msg["method"], params)
        except Exception:
            # A bad message would otherwise drop the connection, and the pool
            # replays it on every reconnect: log it and keep reading.
            logger.exception(f"Ignoring pool notification that failed to handle: {line!r}")


class AuthorizationError(ConnectionError):
    """The pool answered mining.authorize with something other than true."""


async def authorize(conn: AsyncStratumConnection, user: str, password: str) -> None:
    """mining.authorize; raises unless the pool answers true."""
    result = await conn.call(METHOD_AUTHORIZE, [user, password])
    if result is not True:
        raise AuthorizationError(f"Pool authorization failed: {result}")
    logger.info(f"Authorized as {user}")


async def submit_share(
    conn: AsyncStratumConnection,
    user: str,
    job_id: str,
    ntime_hex: str,
    zkcert_hex: str,
    extranonce2_hex: str | None = None,
) -> bool | None:
    """mining.submit [user, job_id, extranonce2?, ntime, zkcert]; extranonce2 only
    when the pool advertised one. True if the pool accepts the share, False if it
    refuses it, None when there is no verdict on the share itself."""
    params = [user, job_id]
    if extranonce2_hex is not None:
        params.append(extranonce2_hex)
    params += [ntime_hex, zkcert_hex]
    try:
        return await conn.call(METHOD_SUBMIT, params) is True
    except JSONRPCError as e:
        logger.warning(f"Pool rejected share: {e}")
        # Pearl pools answer their own faults ("verifier busy, retry") with the
        # generic code and do not hold them against the miner.
        return None if e.code == _ERR_OTHER else False
    except (TimeoutError, ConnectionError, OSError):
        # A pool that stops answering without closing the socket would otherwise
        # keep us on a dead session; drop it so the connection loop reconnects.
        logger.warning("Pool did not answer mining.submit; reconnecting")
        conn.disconnect()
        return None
    except Exception:
        logger.exception("Error submitting proof to pool")
        return None
