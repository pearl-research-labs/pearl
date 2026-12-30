"""Framework-neutral runtime for gateway polling, hash accounting, and bounded proof submission."""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections.abc import Callable
from contextlib import suppress

from miner_utils import get_logger
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gateway.config import MinerRpcConfig

from .block_submission import OpenedBlockInfo, is_plain_fp8_job, submit_opened_block
from .gateway_client import DummyMiningClient, MiningClient
from .settings import MinerSettings

_LOGGER = get_logger(__name__)
_POLL_INTERVAL_SECONDS = 0.1
_RETRY_INTERVAL_SECONDS = 1.0
_REPORT_INTERVAL_SECONDS = 1.0
# A job is retired when a poll fails this long after the last successful one.
_STALE_JOB_SECONDS = 3.0
_OUTAGE_REMINDER_SECONDS = 300.0


def _deadline_from_timeout(timeout: float | None) -> float | None:
    if timeout is None:
        return None
    if not math.isfinite(timeout):
        raise ValueError(f"timeout must be finite, got {timeout!r}")
    return time.monotonic() + timeout


def _make_client(
    miner_settings: MinerSettings,
    config: MinerRpcConfig,
    *,
    stop_event: threading.Event | None = None,
) -> MiningClient:
    return (
        DummyMiningClient(miner_settings.offline_job_rotate_s)
        if miner_settings.no_gateway
        else MiningClient(config, stop_event=stop_event)
    )


class AsyncLoopManager:
    def __init__(
        self,
        miner_rpc_config: MinerRpcConfig,
        miner_settings: MinerSettings | None,
        *,
        startup_fail_open: bool = False,
    ) -> None:
        self._conf = miner_settings if miner_settings is not None else MinerSettings()
        self._client_config = miner_rpc_config
        self._startup_fail_open = startup_fail_open

        self._lifecycle_cond = threading.Condition(threading.Lock())
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._client: MiningClient | None = None
        self._stopping = False
        self._starting = False
        self._starting_thread_id: int | None = None
        self._startup_rollback = False
        self._stop_in_progress = False
        self._restart_permitted = True

        self._mining_job: MiningJob | None = None
        self._mining_job_lock = threading.RLock()
        self._submission_condition = threading.Condition(self._mining_job_lock)
        self._mining_job_changed_callbacks: list[Callable[[], None]] = []
        self._last_poll_ok_at = 0.0
        self._last_poll_failed = False
        self._outage_reasons: set[str] = set()  # warned about in this outage
        self._outage_warned_at = 0.0

        self._inner_hash_counter = 0
        # Part of _inner_hash_counter already reported to the gateway; the poll
        # thread sends the rest and advances this only once the report succeeds.
        self._reported_hashes = 0
        self._hash_counter_lock = threading.Lock()

        self._submission_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._pending_submissions = 0
        self._accepting_submissions = False

        self._inflight_clients: set[MiningClient] = set()
        self._inflight_lock = threading.Lock()
        self._aborting = False
        self._abort_event = threading.Event()

    def start(self) -> None:
        with self._lifecycle_cond:
            self._lifecycle_cond.wait_for(
                lambda: not self._stop_in_progress and not self._startup_rollback
            )
            if not self._restart_permitted:
                raise RuntimeError("Cannot restart after an abandoned submission shutdown")
            if (
                self._starting
                or self._thread is not None
                or self._submission_executor is not None
                or self._client is not None
            ):
                raise RuntimeError("Already started?")
            self._starting = True
            self._starting_thread_id = threading.get_ident()
            self._stopping = False
            stop_event = threading.Event()
            self._stop_event = stop_event

        try:
            self._start(stop_event)
        except BaseException:
            with self._lifecycle_cond:
                self._startup_rollback = True
                self._starting = False
                self._starting_thread_id = None
                self._lifecycle_cond.notify_all()
            rollback_ok = False
            try:
                self.stop(wait_for_submissions=True)
                rollback_ok = True
            finally:
                with self._lifecycle_cond:
                    if not rollback_ok:
                        self._restart_permitted = False
                    self._startup_rollback = False
                    self._lifecycle_cond.notify_all()
            raise
        else:
            with self._lifecycle_cond:
                self._starting = False
                self._starting_thread_id = None
                self._lifecycle_cond.notify_all()

    def _get_initial_job(self, stop_event: threading.Event) -> tuple[bool, MiningJob | None]:
        try:
            connected = _make_client(self._conf, self._client_config, stop_event=stop_event)
            with self._lifecycle_cond:
                if self._stopping:
                    publish = False
                else:
                    self._client = connected
                    publish = True
            if not publish:
                with suppress(Exception):
                    connected.close()
                return False, None
            return True, connected.get_mining_info()
        except Exception as e:
            self._discard_client()
            with self._lifecycle_cond:
                if self._stopping:
                    return False, None
            if not self._startup_fail_open:
                raise
            self._last_poll_failed = True
            if isinstance(e, OSError):
                self._outage_reasons.add(str(e))
                self._outage_warned_at = time.monotonic()
            _LOGGER.opt(exception=True).warning(
                "No mining job at startup; serving continues without mining."
            )
            return True, None

    def _start(self, stop_event: threading.Event) -> None:
        with self._submission_condition:
            self._pending_submissions = 0
            self._accepting_submissions = False
        with self._inflight_lock:
            self._inflight_clients.clear()
            self._aborting = False
            self._abort_event = threading.Event()
        self._last_poll_failed = False
        self._outage_reasons.clear()

        self._submission_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._conf.submission_inflight_limit,
            thread_name_prefix="block-submit",
        )
        continue_start, initial_job = self._get_initial_job(stop_event)
        if not continue_start:
            return

        self._last_poll_ok_at = time.monotonic()
        self._publish_mining_job(initial_job)
        thread = threading.Thread(
            target=self._poll_loop, args=(stop_event,), name="gateway-poll", daemon=True
        )
        with self._lifecycle_cond, self._submission_condition:
            if self._stopping:
                return
            self._thread = thread
            thread.start()
            self._accepting_submissions = True

    def stop(self, *, wait_for_submissions: bool = True) -> None:
        """Stop polling and release executor, thread, and gateway connections."""
        with self._lifecycle_cond:
            self._lifecycle_cond.wait_for(lambda: not self._stop_in_progress)
            self._stop_in_progress = True
        try:
            self._stop(
                wait_for_submissions=wait_for_submissions,
                abort_submissions=not wait_for_submissions,
                abandon_restart=not wait_for_submissions,
            )
        finally:
            with self._lifecycle_cond:
                self._stop_in_progress = False
                self._lifecycle_cond.notify_all()

    def _detach_polling_client(
        self,
        *,
        stopping: bool = False,
        close_admission: bool = False,
        abandon_restart: bool = False,
    ) -> MiningClient | None:
        with self._lifecycle_cond:
            if stopping:
                self._stopping = True
                self._stop_event.set()
            if close_admission:
                with self._submission_condition:
                    self._accepting_submissions = False
                    if abandon_restart:
                        self._restart_permitted = False
                    self._submission_condition.notify_all()
            client, self._client = self._client, None
            return client

    def _stop(
        self,
        *,
        wait_for_submissions: bool,
        abort_submissions: bool,
        abandon_restart: bool,
    ) -> None:
        client = self._detach_polling_client(
            stopping=True,
            close_admission=True,
            abandon_restart=abandon_restart,
        )
        if client is not None:
            with suppress(Exception):
                client.close()

        with self._lifecycle_cond:
            if self._starting_thread_id != threading.get_ident():
                self._lifecycle_cond.wait_for(lambda: not self._starting)

        if abort_submissions:
            self.abort_pending_submissions()

        executor, self._submission_executor = self._submission_executor, None
        if executor is not None:
            executor.shutdown(wait=wait_for_submissions, cancel_futures=True)

        thread, self._thread = self._thread, None
        if thread is not None and thread.ident is not None:
            self._stop_event.set()
            if thread is not threading.current_thread():
                thread.join()

        with self._lifecycle_cond:
            self._client = None

    @property
    def started(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def abort_pending_submissions(self) -> None:
        """Close sockets whose blocking RPC reads could stall shutdown."""
        polling_client = self._detach_polling_client(stopping=True, close_admission=True)
        with self._inflight_lock:
            self._aborting = True
            self._abort_event.set()
            clients = list(self._inflight_clients)
        if polling_client is not None:
            clients.append(polling_client)
        for client in clients:
            with suppress(Exception):
                client.close()

    def get_mining_job(self) -> MiningJob | None:
        with self._mining_job_lock:
            return self._mining_job

    def pending_submission_count(self) -> int:
        """Proof submissions queued or running, each holding its opening's buffers.

        A finished one may hold them for a moment after it leaves the count.
        """
        with self._submission_condition:
            return self._pending_submissions

    def wait_until_drained(self, timeout: float | None = None) -> bool:
        """True once no proof submission is pending. False when ``timeout`` expires first.

        Admission stays open: first stop calling ``handle_submit_block``, and let calls already
        in it return. A finished submission may hold its opening's buffers for a moment after
        ``True``. With ``timeout=None``, a hung gateway RPC blocks this until
        ``abort_pending_submissions()``, which also ends polling and admission.
        """
        deadline = _deadline_from_timeout(timeout)
        with self._submission_condition:
            while self._pending_submissions > 0:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._submission_condition.wait(timeout=remaining)
            return True

    def wait_for_mining_job(self, timeout: float) -> MiningJob | None:
        """The current mining job, waiting up to ``timeout`` seconds for one to be published."""
        with self._submission_condition:
            self._submission_condition.wait_for(lambda: self._mining_job is not None, timeout)
            return self._mining_job

    def _publish_mining_job(self, mining_job: MiningJob | None) -> bool:
        """Publish ``mining_job``. A pinned job is cleared only while the manager stops."""
        with self._submission_condition:
            if mining_job == self._mining_job:
                return False
            if self._job_pinned() and not (mining_job is None and self._stop_in_progress):
                return False
            self._mining_job = mining_job
            self._submission_condition.notify_all()
        if mining_job is not None and self._conf.pin_mining_job:
            _LOGGER.warning(
                "MINER_PIN_MINING_JOB: mining this job for the life of the process; later "
                "gateway jobs are ignored (benchmark mode, not protocol-valid)."
            )
        for callback in self._mining_job_changed_callbacks:
            try:
                callback()
            except Exception:
                _LOGGER.opt(exception=True).warning(
                    "Mining-job-changed callback raised; continuing."
                )
        return True

    def _job_pinned(self) -> bool:
        return self._conf.pin_mining_job and self._mining_job is not None

    def register_mining_job_changed_callback(self, callback: Callable[[], None]) -> None:
        self._mining_job_changed_callbacks.append(callback)

    def increment_credited_hashes(self, count: int) -> None:
        if count < 0:
            raise ValueError(f"credited hash count must be non-negative, got {count}")
        with self._hash_counter_lock:
            self._inner_hash_counter += count

    @property
    def credited_hashes(self) -> int:
        with self._hash_counter_lock:
            return self._inner_hash_counter

    def _report_credited_hashes(self) -> None:
        """Send the gateway the hashes credited since the last successful report.

        Called from the poll thread, which owns ``self._client``; skipped while
        disconnected, and the amount is sent once the poll thread reconnects. A failed
        report drops its connection. At least once: if the gateway counts a report but
        its reply is lost, the amount is sent again, so the gateway's total can overcount
        by one report interval.
        """
        with self._lifecycle_cond:
            client = self._client
        if client is None:
            return
        with self._hash_counter_lock:
            credited = self._inner_hash_counter
            amount = credited - self._reported_hashes
        if amount <= 0:
            return
        try:
            client.increment_inner_hash_counter(amount)
        except Exception:
            # Not marked reported, so the next report sends it again, on a new connection.
            _LOGGER.opt(exception=True).warning("Failed to report inner hashes")
            self._discard_client(client)
            return
        with self._hash_counter_lock:
            self._reported_hashes = credited

    def _reserve_submission(
        self,
        mining_job: MiningJob,
        *,
        timeout: float | None,
    ) -> concurrent.futures.ThreadPoolExecutor | None:
        deadline = _deadline_from_timeout(timeout)
        wait_started: float | None = None
        outcome = "not-started"
        try:
            with self._submission_condition:
                while True:
                    if mining_job != self._mining_job:
                        outcome = "job-replaced"
                        return None
                    executor = self._submission_executor
                    if not self._accepting_submissions or executor is None:
                        outcome = "admission-closed"
                        return None
                    if self._pending_submissions < self._conf.submission_inflight_limit:
                        self._pending_submissions += 1
                        outcome = "capacity-recovered"
                        return executor

                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        outcome = "timeout"
                        return None
                    if wait_started is None:
                        wait_started = time.monotonic()
                        budget = (
                            "without a deadline" if timeout is None else f"for up to {timeout:.3f}s"
                        )
                        _LOGGER.warning(
                            f"Proof submission capacity saturated; handoff waiting {budget} "
                            f"(pending={self._pending_submissions}/{self._conf.submission_inflight_limit})."
                        )
                    self._submission_condition.wait(timeout=remaining)
        finally:
            if wait_started is not None:
                elapsed = time.monotonic() - wait_started
                if outcome == "timeout":
                    _LOGGER.error(
                        f"Proof submission capacity wait timed out (waited={elapsed:.3f}s)."
                    )
                else:
                    _LOGGER.info(
                        f"Proof submission capacity wait ended: {outcome} (waited={elapsed:.3f}s)."
                    )

    def _release_pending_submission(self) -> None:
        with self._submission_condition:
            if self._pending_submissions <= 0:
                raise RuntimeError("proof-submission ownership underflow")
            self._pending_submissions -= 1
            self._submission_condition.notify_all()

    def handle_submit_block(
        self,
        opened_block_info: OpenedBlockInfo,
        mining_job: MiningJob,
        *,
        timeout: float | None = None,
    ) -> bool:
        """Reserve bounded capacity, snapshot inputs, and queue proof construction + RPC."""
        _deadline_from_timeout(timeout)
        if (
            self._conf.no_gateway
            or self._conf.skip_block_submission
            or not is_plain_fp8_job(mining_job)
        ):
            return False

        executor = self._reserve_submission(mining_job, timeout=timeout)
        if executor is None:
            return False
        try:
            owned_opening = opened_block_info.owned_copy()
            owned_job = MiningJob(
                incomplete_header_bytes=bytes(mining_job.incomplete_header_bytes),
                target=mining_job.target,
                cert_version=mining_job.cert_version,
                ancestor_headers=[bytes(h) for h in mining_job.ancestor_headers],
            )
        except BaseException:
            self._release_pending_submission()
            raise

        try:
            future = executor.submit(self._submit_block, owned_opening, owned_job)
        except RuntimeError:
            self._release_pending_submission()
            _LOGGER.warning("Dropping found block: submission runtime is shutting down.")
            return False
        future.add_done_callback(self._submission_finished)
        return True

    def _submission_finished(self, future: concurrent.futures.Future[bool]) -> None:
        try:
            future.result()
        except concurrent.futures.CancelledError:
            _LOGGER.warning("Queued block submission was cancelled during shutdown.")
        except Exception as exc:
            # Omit traceback so Loguru diagnose=True cannot dump proof/job locals. An
            # OSError's text carries neither, and says why the connection failed.
            reason = f": {exc}" if isinstance(exc, OSError) else ""
            _LOGGER.error(f"Block submission failed ({type(exc).__name__}){reason}.")
        finally:
            self._release_pending_submission()

    def _submit_block(self, opened_block_info: OpenedBlockInfo, mining_job: MiningJob) -> bool:
        if self._conf.no_gateway or self._conf.skip_block_submission:
            return False
        with self._inflight_lock:
            if self._aborting:
                _LOGGER.warning("Dropping found block: async loop manager is shutting down.")
                return False
            abort_event = self._abort_event
        client = _make_client(self._conf, self._client_config, stop_event=abort_event)
        with self._inflight_lock:
            if self._aborting:
                client.close()
                _LOGGER.warning("Dropping found block: async loop manager is shutting down.")
                return False
            self._inflight_clients.add(client)
        try:
            with client:
                proof = submit_opened_block(opened_block_info, mining_job, client)
        finally:
            with self._inflight_lock:
                self._inflight_clients.discard(client)
        if proof is None:
            _LOGGER.info("Lottery winner was not jackpot-admissible; filtered before RPC.")
            return False
        _LOGGER.info("FP8 proof handed to the gateway submission queue.")
        return True

    def _discard_client(self, expected: MiningClient | None = None) -> None:
        with self._lifecycle_cond:
            if expected is not None and self._client is not expected:
                return
            client, self._client = self._client, None
        if client is not None:
            with suppress(Exception):
                client.close()

    def _polling_client(self, stop_event: threading.Event) -> MiningClient | None:
        with self._lifecycle_cond:
            if self._stopping:
                return None
            if self._client is not None:
                return self._client

        connected = _make_client(self._conf, self._client_config, stop_event=stop_event)
        with self._lifecycle_cond:
            if self._stopping:
                published = None
            elif self._client is None:
                self._client = connected
                return connected
            else:
                published = self._client
        with suppress(Exception):
            connected.close()
        return published

    def _reconnect_quietly(self, stop_event: threading.Event) -> None:
        """Reopen the gateway connection if it was dropped; an unreachable gateway is
        retried at the next report."""
        try:
            self._polling_client(stop_event)
        except Exception as e:
            _LOGGER.debug(f"Cannot reach the gateway to report hashes: {e}")

    def _poll_once(self, stop_event: threading.Event) -> bool:
        """Poll the gateway once; return False when the loop should exit."""
        client: MiningClient | None = None
        try:
            client = self._polling_client(stop_event)
            if client is None:
                return False
            new_job = client.get_mining_info()
        except Exception as e:
            if client is not None:
                self._discard_client(client)
            if stop_event.is_set():
                return False
            self._last_poll_failed = True
            # An OSError means the gateway is unreachable: warn once per distinct reason
            # in an outage and then as a periodic reminder, not once per retry. Other
            # errors are unexpected, keep their traceback, and end the outage so a later
            # connect failure warns again.
            if not isinstance(e, OSError):
                self._outage_reasons.clear()
                _LOGGER.exception("Failed to get mining info")
            elif (
                str(e) not in self._outage_reasons
                or time.monotonic() - self._outage_warned_at >= _OUTAGE_REMINDER_SECONDS
            ):
                self._outage_reasons.add(str(e))
                self._outage_warned_at = time.monotonic()
                silent_for = self._outage_warned_at - self._last_poll_ok_at
                _LOGGER.warning(
                    f"Cannot reach the gateway (no successful poll for {silent_for:.0f}s), "
                    f"retrying: {e}"
                )
            if (
                self.get_mining_job() is not None
                and time.monotonic() - self._last_poll_ok_at >= _STALE_JOB_SECONDS
            ):
                _LOGGER.warning(
                    f"Retiring a stale mining job: no successful poll for {_STALE_JOB_SECONDS:g}s."
                )
                self._publish_mining_job(None)
        else:
            if self._last_poll_failed:
                _LOGGER.info("Polling the gateway works again.")
            self._last_poll_failed = False
            self._outage_reasons.clear()
            self._last_poll_ok_at = time.monotonic()
            self._publish_mining_job(new_job)
        return True

    def _teardown_after_poll_crash(self) -> None:
        with self._lifecycle_cond:
            if self._stop_in_progress:
                return
            self._stop_in_progress = True
        try:
            with suppress(Exception):
                self._publish_mining_job(None)
            self._stop(
                wait_for_submissions=True,
                abort_submissions=True,
                abandon_restart=False,
            )
        finally:
            with self._lifecycle_cond:
                self._stop_in_progress = False
                self._lifecycle_cond.notify_all()

    def _poll_loop(self, stop_event: threading.Event) -> None:
        try:
            next_report_at = time.monotonic()
            while not stop_event.is_set():
                if self._job_pinned():
                    # A pinned job ignores every later poll result: only report hashes,
                    # reconnecting without polling after a failed report.
                    while not stop_event.wait(_REPORT_INTERVAL_SECONDS):
                        self._reconnect_quietly(stop_event)
                        self._report_credited_hashes()
                    return
                if not self._poll_once(stop_event):
                    return
                if time.monotonic() >= next_report_at:
                    next_report_at = time.monotonic() + _REPORT_INTERVAL_SECONDS
                    self._report_credited_hashes()
                stop_event.wait(
                    _RETRY_INTERVAL_SECONDS if self._last_poll_failed else _POLL_INTERVAL_SECONDS
                )
        except Exception:
            _LOGGER.exception("Async loop manager thread crashed")
            self._teardown_after_poll_crash()
