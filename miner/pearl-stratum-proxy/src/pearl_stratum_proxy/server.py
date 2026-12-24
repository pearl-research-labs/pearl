"""The pool-facing side gateways connect to, relaying through one Upstream."""

import asyncio
import hmac
import json
import socket
import time
from typing import Any

from miner_utils import get_logger
from miner_utils.stratum import (
    METHOD_AUTHORIZE,
    METHOD_NOTIFY,
    METHOD_SET_DIFFICULTY,
    METHOD_SUBMIT,
    METHOD_SUBSCRIBE,
    READER_BUFFER_LIMIT,
    strip_difficulty,
)

from pearl_stratum_proxy import metrics
from pearl_stratum_proxy.config import ProxyConfig, ProxyPoolConfig
from pearl_stratum_proxy.protocol import (
    ERR_JOB_NOT_FOUND,
    ERR_MALFORMED,
    ERR_NOT_SUBSCRIBED,
    ERR_UNAUTHORIZED,
    ERR_UPSTREAM_NOT_READY,
    HASHES_PER_DIFFICULTY,
    encode_line,
    share_difficulty,
    valid_submit,
)
from pearl_stratum_proxy.session import Session
from pearl_stratum_proxy.upstream import Upstream

logger = get_logger(__name__)

# Marks a message too broken to carry an id we could answer.
_NO_REPLY = object()


def _safe_worker(name: str) -> str:
    """A lone-surrogate label would break every later /metrics scrape."""
    return name.encode("utf-8", "replace").decode()


class StratumProxy:
    def __init__(self, cfg: ProxyConfig, pool: ProxyPoolConfig) -> None:
        self.cfg = cfg
        self.sessions: set[Session] = set()
        # Pool session state; extranonce1 is None until the pool first subscribes
        # (an empty extranonce1 is valid).
        self.extranonce1: str | None = None
        self.extranonce2_size = 0
        # The pool keeps one live job; shares for any other are stale.
        self.job_id: str | None = None
        self.notify_line: bytes | None = None
        self.difficulty_line: bytes | None = None
        self.difficulty = 0.0
        # Kept as an int, not summed over sessions: the metrics thread reads it.
        self.authorized_count = 0
        # Per gateway address, so reconnecting or opening more sessions does not
        # reset them: pool refusals net of accepts, and quarantine deadlines.
        self._pool_rejects: dict[str, int] = {}
        self._quarantined: dict[str, float] = {}
        self.upstream = Upstream(
            pool,
            on_subscribed=self._on_pool_subscribed,
            on_notification=self._on_pool_notification,
            on_disconnect=self._on_pool_disconnect,
        )
        self._server: asyncio.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._serve, self.cfg.bind_host, self.cfg.bind_port, limit=READER_BUFFER_LIMIT
        )
        await self.upstream.start()
        logger.info(f"Stratum proxy listening on {self.cfg.bind_host}:{self.cfg.bind_port}")

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        for session in list(self.sessions):
            session.close()
        await self.upstream.stop()
        if self._server is not None:
            await self._server.wait_closed()

    # --- pool side ---

    async def _on_pool_subscribed(self, extranonce1: str, extranonce2_size: int) -> None:
        # The first pool session changes nothing gateways hold; later ones may.
        changed = self.extranonce1 is not None and (extranonce1, extranonce2_size) != (
            self.extranonce1,
            self.extranonce2_size,
        )
        self.extranonce1, self.extranonce2_size = extranonce1, extranonce2_size
        if changed:
            # Every job the fleet holds is now invalid: make it resubscribe.
            for session in list(self.sessions):
                session.close(metrics.DROP_EXTRANONCE_RESYNC)

    async def _on_pool_disconnect(self) -> None:
        self.job_id = self.notify_line = self.difficulty_line = None
        self.difficulty = 0.0

    async def _on_pool_notification(self, method: str, params: list[Any]) -> None:
        line = encode_line({"id": None, "method": method, "params": params})
        if method == METHOD_NOTIFY:
            if not params or not isinstance(params[0], str) or not params[0]:
                # Keep the last good job rather than adopt one without an id.
                logger.warning(f"Ignoring malformed pool notify: {params!r}")
                return
            self.job_id, self.notify_line = params[0], line
            metrics.JOBS_RELAYED.inc()
        elif method == METHOD_SET_DIFFICULTY:
            # Relayed even if unparseable; only the hashrate credit needs the value.
            self.difficulty_line = line
            if difficulty := share_difficulty(params[0] if params else None):
                self.difficulty = difficulty
        else:
            return
        for session in list(self.sessions):
            if session.authorized:
                session.write(line)

    # --- gateway side ---

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if (sock := writer.get_extra_info("socket")) is not None:
            # No idle deadline once authorized (rigs go quiet for long stretches);
            # keepalive catches dead peers.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        session = Session(writer)
        if self._is_quarantined(session.host):
            session.close()
            return
        self.sessions.add(session)
        try:
            await self._read_loop(session, reader)
        except (ValueError, ConnectionError):
            pass  # Oversized line or reset.
        finally:
            self.sessions.discard(session)
            if session.authorized:
                self.authorized_count -= 1
                metrics.WORKER_CONNECTED.labels(session.worker).dec()
            session.close()

    async def _read_loop(self, session: Session, reader: asyncio.StreamReader) -> None:
        # An absolute deadline from accept, so other traffic can't extend it.
        auth_deadline = time.monotonic() + self.cfg.auth_timeout_seconds
        while not session.closed:
            if session.authorized:
                line = await reader.readline()
            else:
                remaining = max(0, auth_deadline - time.monotonic())
                try:
                    line = await asyncio.wait_for(reader.readline(), remaining)
                except TimeoutError:
                    session.close(metrics.DROP_AUTH_TIMEOUT)
                    return
            if not line:
                return
            if line.strip():
                await self._dispatch(session, line)

    async def _dispatch(self, session: Session, line: bytes) -> None:
        try:
            msg = json.loads(line)
        except ValueError:
            return self._reject_malformed(session, _NO_REPLY, "unparseable line")
        if not isinstance(msg, dict):
            return self._reject_malformed(session, _NO_REPLY, "not an object")
        msg_id = msg.get("id")
        if isinstance(msg_id, dict | list):
            return self._reject_malformed(session, None, "non-scalar id")
        params = msg.get("params") or []
        method = msg.get("method")
        if not isinstance(params, list) or not isinstance(method, str):
            return self._reject_malformed(session, msg_id, "bad method or params")

        if method == METHOD_SUBSCRIBE:
            self._handle_subscribe(session, msg_id)
        elif method == METHOD_AUTHORIZE:
            self._handle_authorize(session, msg_id, params)
        elif method == METHOD_SUBMIT:
            await self._handle_submit(session, msg_id, params)
        else:
            self._reject_malformed(session, msg_id, f"unknown method {method}")

    def _handle_subscribe(self, session: Session, msg_id: Any) -> None:
        if self.extranonce1 is None:
            # No pool session yet; the gateway retries.
            session.reply(msg_id, error=ERR_UPSTREAM_NOT_READY)
            session.close()
            return
        session.subscribed = True
        session.reply(msg_id, [[], self.extranonce1, self.extranonce2_size])

    def _handle_authorize(self, session: Session, msg_id: Any, params: list[Any]) -> None:
        if not session.subscribed:
            session.reply(msg_id, error=ERR_NOT_SUBSCRIBED)
            return
        if not self._password_valid(params):
            session.reply(msg_id, error=ERR_UNAUTHORIZED)
            session.close()
            return
        if not session.authorized:
            # Keep the first identity so the per-worker gauge stays balanced.
            if params and isinstance(params[0], str) and params[0]:
                session.worker = _safe_worker(params[0])
            metrics.WORKER_CONNECTED.labels(session.worker).inc()
            session.authorized = True
            self.authorized_count += 1
        session.reply(msg_id, True)
        logger.info(f"Gateway {session.peer} authorized as {session.worker}")
        # Difficulty before the job, or the gateway falls back to network difficulty.
        for line in (self.difficulty_line, self.notify_line):
            if line is not None:
                session.write(line)

    def _password_valid(self, params: list[Any]) -> bool:
        """Unset accepts anything; a gateway's own ``d=N`` part is ignored."""
        if not self.cfg.password:
            return True
        if len(params) < 2 or not isinstance(params[1], str):
            return False
        return hmac.compare_digest(strip_difficulty(params[1]).encode(), self.cfg.password.encode())

    async def _handle_submit(self, session: Session, msg_id: Any, params: list[Any]) -> None:
        if not session.authorized:
            metrics.SHARES_REJECTED_LOCALLY.inc(session.worker, metrics.REJECT_UNAUTHORIZED)
            session.reply(msg_id, error=ERR_UNAUTHORIZED)
            return
        if not valid_submit(params, self.extranonce2_size):
            metrics.SHARES_REJECTED_LOCALLY.inc(session.worker, metrics.REJECT_MALFORMED)
            self._reject_malformed(session, msg_id, "malformed submit params")
            return

        # Label by the authorized identity: a submit's own worker field is
        # unchecked and would let one gateway mint unbounded metric series.
        worker = session.worker
        _, job_id, extranonce2, ntime, zkcert = params
        metrics.WORKER_LAST_SHARE.labels(worker).set_to_current_time()
        if job_id != self.job_id:
            # Racing a job change is normal: answer locally, no quarantine strike.
            metrics.SHARES_REJECTED_LOCALLY.inc(worker, metrics.REJECT_STALE)
            session.reply(msg_id, error=ERR_JOB_NOT_FOUND)
            return

        difficulty = self.difficulty
        accepted = await self.upstream.submit(job_id, extranonce2, ntime, zkcert)
        metrics.SHARES_FORWARDED.inc(worker, "accepted" if accepted else "rejected")
        if accepted and difficulty > 0:
            metrics.WORKER_HASHES_FORWARDED.labels(worker).inc(difficulty * HASHES_PER_DIFFICULTY)
        session.reply(msg_id, accepted is True)
        if accepted is not None:
            self._count_pool_verdict(session.host, accepted)

    def _count_pool_verdict(self, host: str, accepted: bool) -> None:
        """Net pool refusals against accepts; quarantine the address at the limit.

        The pool bans the proxy's address, so the whole fleet, on its reject
        ratio. Netting lets an honest rig lose the odd share (say, across a
        difficulty change) without ever reaching the limit.
        """
        limit = self.cfg.max_pool_rejects
        if not limit:
            return
        count = self._pool_rejects.get(host, 0) + (-1 if accepted else 1)
        if count <= 0:
            self._pool_rejects.pop(host, None)
        elif count < limit:
            self._pool_rejects[host] = count
        else:
            self._pool_rejects.pop(host, None)
            self._quarantined[host] = time.monotonic() + self.cfg.quarantine_seconds
            for session in list(self.sessions):
                if session.host == host:
                    session.close(metrics.DROP_POOL_REJECTS)

    def _is_quarantined(self, host: str) -> bool:
        until = self._quarantined.get(host)
        if until is None:
            return False
        if time.monotonic() < until:
            return True
        del self._quarantined[host]
        return False

    def _reject_malformed(self, session: Session, msg_id: Any, reason: str) -> None:
        """Answer (when possible) and count a strike; drop the gateway at the limit,
        so a broken rig is isolated here rather than at the pool."""
        if msg_id is not _NO_REPLY:
            session.reply(msg_id, error=ERR_MALFORMED)
        session.invalid_messages += 1
        logger.warning(f"Invalid message from {session.peer}: {reason}")
        limit = self.cfg.max_invalid_submits
        if limit and session.invalid_messages >= limit:
            session.close(metrics.DROP_QUARANTINE)
