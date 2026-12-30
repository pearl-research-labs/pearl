"""Behavioral tests for AsyncLoopManager polling, admission, backpressure, and drain."""

import errno
import math
import shutil
import socket as socket_module
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import suppress
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.gateway_client import DummyMiningClient, JSONRPCClient, MiningClient
from miner_base.settings import MinerSettings
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gateway.config import MinerRpcConfig

_TIMEOUT_S = 5.0


@pytest.fixture
def tmp_path() -> Iterator[Path]:
    """Keep Linux AF_UNIX listener paths below the 108-byte kernel limit."""
    path = Path(tempfile.mkdtemp(prefix="miner-base-", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def miner_config() -> MinerRpcConfig:
    return MinerRpcConfig(transport="uds", socket_path="/temp/gateway.pipe")


@pytest.fixture
def mock_mining_job() -> Mock:
    job = Mock(spec=MiningJob)
    job.incomplete_header_bytes = b"test_bytes"
    job.target = 12345
    job.cert_version = CertificateVersion.PLAIN_FP8
    job.ancestor_headers = [b"parent_header"]
    return job


class TestLifecycle:
    @patch("miner_base.async_loop_manager._make_client")
    def test_start_stop_and_restart(self, mock_make_client, miner_config, mock_mining_job):
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        mock_make_client.return_value = client

        manager = AsyncLoopManager(miner_config, None)
        assert not manager.started
        manager.stop()  # stop before start is safe

        manager.start()
        assert manager.started
        assert manager.get_mining_job() is mock_mining_job
        with pytest.raises(RuntimeError, match="Already started"):
            manager.start()

        manager.stop()
        assert not manager.started
        client.close.assert_called()

        # Clean stop permits restart
        manager.start()
        assert manager.started
        manager.stop()

    @patch("miner_base.async_loop_manager._make_client")
    def test_failed_start_rolls_back_and_can_retry(
        self, mock_make_client, miner_config, mock_mining_job
    ):
        failed = Mock(spec=MiningClient)
        failed.get_mining_info.side_effect = RuntimeError("gateway unavailable")
        healthy = Mock(spec=MiningClient)
        healthy.get_mining_info.return_value = mock_mining_job
        mock_make_client.side_effect = [failed, healthy]

        manager = AsyncLoopManager(miner_config, None)
        with pytest.raises(RuntimeError, match="gateway unavailable"):
            manager.start()

        failed.close.assert_called_once_with()
        assert not manager.started
        assert manager._submission_executor is None

        manager.start()
        try:
            assert manager.started
            assert manager.get_mining_job() is mock_mining_job
        finally:
            manager.stop()

    @patch("miner_base.async_loop_manager._make_client")
    def test_startup_fail_open_continues_without_job(self, mock_make_client, miner_config):
        mock_make_client.side_effect = ConnectionRefusedError("gateway down")
        manager = AsyncLoopManager(miner_config, None, startup_fail_open=True)
        manager.start()
        try:
            assert manager.started
            assert manager.get_mining_job() is None
        finally:
            manager.stop()

    @patch("miner_base.async_loop_manager._make_client")
    def test_abandoned_shutdown_forbids_restart(
        self, mock_make_client, miner_config, mock_mining_job
    ):
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        mock_make_client.return_value = client
        manager = AsyncLoopManager(miner_config, None)
        manager.start()
        manager.stop(wait_for_submissions=False)

        with pytest.raises(RuntimeError, match="Cannot restart"):
            manager.start()

    @patch("miner_base.async_loop_manager._make_client")
    def test_one_failed_poll_after_start_keeps_the_job(
        self, mock_make_client, miner_config, mock_mining_job, monkeypatch
    ):
        monkeypatch.setattr("miner_base.async_loop_manager._RETRY_INTERVAL_SECONDS", 0.01)
        recovered = threading.Event()
        answers = iter([mock_mining_job, ConnectionError("blip")])

        def get():
            answer = next(answers, None)
            if isinstance(answer, Exception):
                raise answer
            if answer is None:
                recovered.set()
            return mock_mining_job

        client = Mock(spec=MiningClient)
        client.get_mining_info.side_effect = get
        mock_make_client.return_value = client

        manager = AsyncLoopManager(miner_config, None)
        published = []
        manager.register_mining_job_changed_callback(
            lambda: published.append(manager.get_mining_job())
        )
        manager.start()
        try:
            assert recovered.wait(timeout=_TIMEOUT_S)
            assert published == [mock_mining_job]
        finally:
            manager.stop()


class _PollClock:
    """Stands in for ``time`` and the poll thread's stop event: a wait advances the clock."""

    def __init__(self, until: float) -> None:
        self.now = 0.0
        self.until = until
        self.on_wait = lambda: None

    def monotonic(self) -> float:
        return self.now

    def is_set(self) -> bool:
        return self.now >= self.until

    def wait(self, timeout: float) -> bool:
        self.now += timeout
        self.on_wait()
        return self.is_set()


class TestPollTiming:
    """The poll loop on a fake clock, so no result depends on how fast the host is."""

    @staticmethod
    def _run(monkeypatch, manager, clock, get_mining_info) -> tuple[Mock, list]:
        """Run the poll loop until ``clock.until``; return the client and the published jobs."""
        monkeypatch.setattr("miner_base.async_loop_manager.time", clock)
        client = Mock(spec=MiningClient)
        client.get_mining_info.side_effect = lambda: get_mining_info(clock.now)
        published = []
        manager.register_mining_job_changed_callback(
            lambda: published.append((clock.now, manager.get_mining_job()))
        )
        with patch("miner_base.async_loop_manager._make_client", return_value=client):
            manager._poll_loop(clock)
        return client, published

    def test_job_change_is_seen_within_a_tenth_of_a_second(self, miner_config, monkeypatch):
        old, new = Mock(spec=MiningJob), Mock(spec=MiningJob)
        manager = AsyncLoopManager(miner_config, None)

        _, published = self._run(
            monkeypatch, manager, _PollClock(2.0), lambda now: old if now < 0.55 else new
        )

        (_, first), (seen_at, second) = published
        assert (first, second) == (old, new)
        assert seen_at - 0.55 <= 0.1

    def test_half_second_stall_keeps_the_job(self, miner_config, mock_mining_job, monkeypatch):
        def get(now):
            if 1.0 <= now < 1.5:
                raise ConnectionError("stalled")
            return mock_mining_job

        manager = AsyncLoopManager(miner_config, None)
        _, published = self._run(monkeypatch, manager, _PollClock(6.0), get)

        assert [job for _, job in published] == [mock_mining_job]

    def test_dead_gateway_retires_the_job_and_is_retried_once_a_second(
        self, miner_config, mock_mining_job, monkeypatch
    ):
        answered, failed = [], []

        def get(now):
            if now < 1.0:
                answered.append(now)
                return mock_mining_job
            failed.append(now)
            raise ConnectionError("gateway down")

        manager = AsyncLoopManager(miner_config, None)
        _, published = self._run(monkeypatch, manager, _PollClock(8.0), get)

        (_, first), (retired_at, second) = published
        assert (first, second) == (mock_mining_job, None)
        assert 2.5 <= retired_at - answered[-1] <= 3.5
        assert [b - a for a, b in zip(failed, failed[1:], strict=False)] == pytest.approx(
            [1.0] * (len(failed) - 1)
        )

    @pytest.mark.parametrize("pinned", [False, True])
    def test_hashes_are_reported_at_most_once_a_second(
        self, pinned, miner_config, mock_mining_job, monkeypatch
    ):
        manager = AsyncLoopManager(miner_config, MinerSettings(pin_mining_job=pinned))
        clock = _PollClock(10.0)
        clock.on_wait = lambda: manager.increment_credited_hashes(1)
        reported_at = []
        real_report = manager._report_credited_hashes

        def report():
            before = manager._reported_hashes
            real_report()
            if manager._reported_hashes != before:
                reported_at.append(clock.now)

        monkeypatch.setattr(manager, "_report_credited_hashes", report)
        self._run(monkeypatch, manager, clock, lambda _now: mock_mining_job)

        gaps = [b - a for a, b in zip(reported_at, reported_at[1:], strict=False)]
        assert len(reported_at) >= 8
        assert min(gaps) >= 0.999
        assert max(gaps) <= 1.15


class TestAdmissionAndAccounting:
    def test_credited_hashes(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        assert manager.credited_hashes == 0
        manager.increment_credited_hashes(100)
        manager.increment_credited_hashes(50)
        assert manager.credited_hashes == 150
        with pytest.raises(ValueError, match="non-negative"):
            manager.increment_credited_hashes(-1)

    def test_pending_submission_count_starts_at_zero(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        assert manager.pending_submission_count() == 0

    def test_no_gateway_refuses_before_proof_construction(self, miner_config):
        manager = AsyncLoopManager(miner_config, MinerSettings(no_gateway=True))
        manager.start()
        try:
            job = manager.get_mining_job()
            assert job is not None
            with (
                patch("miner_base.async_loop_manager.submit_opened_block") as mock_submit,
                patch("miner_base.async_loop_manager._make_client") as mock_client,
            ):
                assert not manager.handle_submit_block(Mock(), job)
            mock_submit.assert_not_called()
            mock_client.assert_not_called()
        finally:
            manager.stop()

    def test_non_finite_timeout_rejected(self, miner_config, mock_mining_job):
        manager = AsyncLoopManager(miner_config, MinerSettings(no_gateway=True))
        for bad in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="finite"):
                manager.handle_submit_block(Mock(), mock_mining_job, timeout=bad)
            with pytest.raises(ValueError, match="finite"):
                manager.wait_until_drained(timeout=bad)


class TestReportInnerHashes:
    def test_report_sends_unreported_amount(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        client = manager._client = Mock(spec=MiningClient)

        manager.increment_credited_hashes(5)
        manager._report_credited_hashes()
        manager._report_credited_hashes()  # nothing new: no second call

        client.increment_inner_hash_counter.assert_called_once_with(5)
        assert manager.credited_hashes == 5

    def test_failed_report_is_retried(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        client = manager._client = Mock(spec=MiningClient)
        client.increment_inner_hash_counter.side_effect = [ConnectionError, None]

        manager.increment_credited_hashes(5)
        manager._report_credited_hashes()
        # The failed report drops its connection; the poll thread reconnects.
        assert manager._client is None
        client.close.assert_called_once()
        manager._client = client
        manager._report_credited_hashes()

        assert [c.args for c in client.increment_inner_hash_counter.call_args_list] == [(5,), (5,)]

    def test_increments_during_a_failed_report_are_not_lost(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        client = manager._client = Mock(spec=MiningClient)
        calls: list[int] = []

        def fail_first(amount):
            calls.append(amount)
            if len(calls) == 1:
                manager.increment_credited_hashes(3)  # arrives during the failed report
                raise ConnectionError

        client.increment_inner_hash_counter.side_effect = fail_first

        manager.increment_credited_hashes(5)
        manager._report_credited_hashes()  # fails; must keep 5 + 3
        manager._client = client  # reconnected
        manager._report_credited_hashes()

        assert calls == [5, 8]

    def test_increments_during_a_successful_report_are_sent_next(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        client = manager._client = Mock(spec=MiningClient)
        calls: list[int] = []

        def report(amount):
            calls.append(amount)
            if len(calls) == 1:
                manager.increment_credited_hashes(3)

        client.increment_inner_hash_counter.side_effect = report

        manager.increment_credited_hashes(5)
        manager._report_credited_hashes()
        manager._report_credited_hashes()

        assert calls == [5, 3]

    @patch("miner_base.async_loop_manager._make_client")
    def test_poll_loop_reports_credited_hashes(
        self, mock_make_client, miner_config, mock_mining_job, monkeypatch
    ):
        monkeypatch.setattr("miner_base.async_loop_manager._REPORT_INTERVAL_SECONDS", 0.01)
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        reported = threading.Event()
        client.increment_inner_hash_counter.side_effect = lambda _amount: reported.set()
        mock_make_client.return_value = client

        manager = AsyncLoopManager(miner_config, MinerSettings(no_gateway=False))
        manager.start()
        try:
            manager.increment_credited_hashes(7)
            assert reported.wait(timeout=_TIMEOUT_S)
            client.increment_inner_hash_counter.assert_called_with(7)
        finally:
            manager.stop()

    def test_offline_client_accepts_reports(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        manager._client = DummyMiningClient()
        manager.increment_credited_hashes(5)

        with patch("miner_base.async_loop_manager._LOGGER") as logger:
            manager._report_credited_hashes()

        logger.opt.assert_not_called()
        assert manager._reported_hashes == 5

    def test_offline_job_is_fixed_by_default(self):
        clock = iter([0.0, 0.0, 1e6])
        with patch("miner_base.gateway_client.time.monotonic", side_effect=lambda: next(clock)):
            client = DummyMiningClient()
            assert client.get_mining_info() == client.get_mining_info()

    def test_offline_job_rotates_to_a_new_parent(self):
        clock = iter([100.0, 100.0, 159.0, 160.0])
        with patch("miner_base.gateway_client.time.monotonic", side_effect=lambda: next(clock)):
            client = DummyMiningClient(rotate_s=60.0)
            first, same, rotated = (client.get_mining_info() for _ in range(3))
        assert first == same
        assert rotated != first
        assert rotated.ancestor_headers != first.ancestor_headers
        assert rotated.incomplete_header_bytes != first.incomplete_header_bytes
        # The new parent extends the old one, which stays in the ancestor window.
        assert bytes(rotated.ancestor_headers[1]) == bytes(first.ancestor_headers[0])

    def test_offline_chain_keeps_a_window_of_ancestors(self):
        from miner_base.gateway_client import _dummy_job

        jobs = [_dummy_job(epoch) for epoch in range(7)]
        assert [len(job.ancestor_headers) for job in jobs] == [1, 2, 3, 4, 4, 4, 4]
        for older, newer in zip(jobs, jobs[1:], strict=False):
            assert [bytes(h) for h in newer.ancestor_headers[1:]] == [
                bytes(h) for h in older.ancestor_headers[:3]
            ]

    def test_no_report_while_disconnected(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        manager.increment_credited_hashes(5)
        manager._report_credited_hashes()  # no client: nothing sent, nothing lost

        client = manager._client = Mock(spec=MiningClient)
        manager._report_credited_hashes()
        client.increment_inner_hash_counter.assert_called_once_with(5)


class TestSubmissionBackpressureAndDrain:
    @patch("miner_base.async_loop_manager._make_client")
    def test_capacity_backpressures_and_drains(
        self, mock_make_client, miner_config, mock_mining_job
    ):
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        mock_make_client.return_value = client
        manager = AsyncLoopManager(miner_config, MinerSettings(submission_inflight_limit=2))

        entered = threading.Semaphore(0)
        release = threading.Semaphore(0)

        def _blocked_submit(*_args) -> bool:
            entered.release()
            assert release.acquire(timeout=_TIMEOUT_S)
            return True

        manager._submit_block = _blocked_submit
        manager.start()
        try:
            assert manager.handle_submit_block(Mock(), mock_mining_job)
            assert manager.handle_submit_block(Mock(), mock_mining_job)
            assert entered.acquire(timeout=_TIMEOUT_S)
            assert entered.acquire(timeout=_TIMEOUT_S)
            assert manager.pending_submission_count() == 2

            # Bounded timeout drops without consuming ownership.
            assert not manager.handle_submit_block(Mock(), mock_mining_job, timeout=0.02)

            # Unbounded third handoff blocks until a slot frees.
            accepted: list[bool] = []
            third = threading.Thread(
                target=lambda: accepted.append(manager.handle_submit_block(Mock(), mock_mining_job))
            )
            third.start()
            time.sleep(0.05)
            assert third.is_alive()

            release.release()
            third.join(timeout=_TIMEOUT_S)
            assert not third.is_alive()
            assert accepted == [True]
            assert entered.acquire(timeout=_TIMEOUT_S)

            release.release()
            release.release()
            assert manager.wait_until_drained(timeout=_TIMEOUT_S)
            assert manager.pending_submission_count() == 0
        finally:
            release.release()
            release.release()
            manager.stop()

    @patch("miner_base.async_loop_manager._make_client")
    def test_job_change_wakes_capacity_waiter(
        self, mock_make_client, miner_config, mock_mining_job
    ):
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        mock_make_client.return_value = client
        manager = AsyncLoopManager(miner_config, MinerSettings(submission_inflight_limit=1))

        entered = threading.Event()
        release = threading.Event()
        manager._submit_block = lambda *_: (entered.set(), release.wait(_TIMEOUT_S), True)[2]
        manager.start()
        try:
            assert manager.handle_submit_block(Mock(), mock_mining_job)
            assert entered.wait(timeout=_TIMEOUT_S)

            result: list[bool] = []
            waiter = threading.Thread(
                target=lambda: result.append(
                    manager.handle_submit_block(Mock(), mock_mining_job, timeout=_TIMEOUT_S)
                )
            )
            waiter.start()
            time.sleep(0.05)
            assert waiter.is_alive()

            manager._publish_mining_job(Mock(spec=MiningJob))
            waiter.join(timeout=_TIMEOUT_S)
            assert not waiter.is_alive()
            assert result == [False]
        finally:
            release.set()
            manager.stop()

    def test_wait_until_drained_returns_true_when_nothing_is_pending(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        assert manager.wait_until_drained(timeout=_TIMEOUT_S)
        assert manager.wait_until_drained(timeout=0.0)
        assert manager.pending_submission_count() == 0

    def test_wait_until_drained_returns_false_at_deadline_while_pending(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        manager._pending_submissions = 1
        assert not manager.wait_until_drained(timeout=0.0)
        assert manager.pending_submission_count() == 1

    @patch("miner_base.async_loop_manager._make_client")
    def test_wait_until_drained_times_out_while_submission_blocked(
        self, mock_make_client, miner_config, mock_mining_job
    ):
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job
        mock_make_client.return_value = client
        manager = AsyncLoopManager(miner_config, None)
        entered = threading.Event()
        release = threading.Event()
        manager._submit_block = lambda *_: (entered.set(), release.wait(_TIMEOUT_S), True)[2]
        manager.start()
        try:
            assert manager.handle_submit_block(Mock(), mock_mining_job)
            assert entered.wait(timeout=_TIMEOUT_S)
            assert manager.pending_submission_count() == 1
            assert not manager.wait_until_drained(timeout=0.05)
            assert manager.pending_submission_count() == 1
            release.set()
            assert manager.wait_until_drained(timeout=_TIMEOUT_S)
            assert manager.pending_submission_count() == 0
        finally:
            release.set()
            manager.stop()

    def test_submission_failure_log_does_not_render_locals(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        manager._pending_submissions = 1
        failed: Future[bool] = Future()
        failed.set_exception(RuntimeError("secret proof bytes"))

        with patch("miner_base.async_loop_manager._LOGGER") as logger:
            manager._submission_finished(failed)

        logger.error.assert_called_once_with("Block submission failed (RuntimeError).")
        logger.exception.assert_not_called()

    def test_submission_failure_log_names_the_socket_error(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        manager._pending_submissions = 1
        failed: Future[bool] = Future()
        failed.set_exception(ConnectionRefusedError("refused"))

        with patch("miner_base.async_loop_manager._LOGGER") as logger:
            manager._submission_finished(failed)

        logger.error.assert_called_once_with(
            "Block submission failed (ConnectionRefusedError): refused."
        )

    def test_abort_pending_submissions_unblocks_socket_and_refuses_new(
        self, tmp_path, miner_config, mock_mining_job
    ):
        socket_path = str(tmp_path / "gw.sock")
        server = socket_module.socket(socket_module.AF_UNIX, socket_module.SOCK_STREAM)
        server.bind(socket_path)
        server.listen(1)
        accepted = threading.Event()
        peers: list[socket_module.socket] = []

        def accept_once():
            conn, _ = server.accept()
            peers.append(conn)
            accepted.set()

        acceptor = threading.Thread(target=accept_once, daemon=True)
        acceptor.start()

        cfg = MinerRpcConfig(transport="uds", socket_path=socket_path)
        manager = AsyncLoopManager(cfg, MinerSettings(no_gateway=False))
        calling = threading.Event()
        done = threading.Event()
        errors: list[Exception] = []

        def blocked_call(_o, _j, client):
            calling.set()
            return client.client.call("submitPlainProof", {})

        def blocked_submit():
            try:
                with patch(
                    "miner_base.async_loop_manager.submit_opened_block",
                    side_effect=blocked_call,
                ):
                    manager._submit_block(Mock(), mock_mining_job)
            except Exception as exc:
                errors.append(exc)
            finally:
                done.set()

        worker = threading.Thread(target=blocked_submit)
        worker.start()
        try:
            assert accepted.wait(timeout=_TIMEOUT_S)
            assert calling.wait(timeout=_TIMEOUT_S)
            manager.abort_pending_submissions()
            assert done.wait(timeout=_TIMEOUT_S)
            assert len(errors) == 1
            # Submissions after abort are dropped before opening a new connection.
            with patch("miner_base.async_loop_manager._make_client") as mock_make:
                assert manager._submit_block(Mock(), mock_mining_job) is False
            mock_make.assert_not_called()
        finally:
            for peer in peers:
                peer.close()
            server.close()
            worker.join(timeout=_TIMEOUT_S)

    def test_stop_aborts_in_flight_poll_reconnect(self, miner_config, mock_mining_job, monkeypatch):
        monkeypatch.setattr("miner_base.async_loop_manager._RETRY_INTERVAL_SECONDS", 0.01)
        initial_client = Mock(spec=MiningClient)
        initial_client.get_mining_info.side_effect = [mock_mining_job, ConnectionError("lost")]

        reconnecting = threading.Event()
        reconnect_aborted = threading.Event()
        calls = 0

        def make_client(_conf, _cfg, *, stop_event=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return initial_client
            assert stop_event is not None
            reconnecting.set()
            if stop_event.wait(timeout=_TIMEOUT_S):
                reconnect_aborted.set()
                raise ConnectionAbortedError("Connection aborted")
            raise AssertionError("stop_event was not set during reconnect")

        manager = AsyncLoopManager(miner_config, MinerSettings(no_gateway=False))
        with patch("miner_base.async_loop_manager._make_client", side_effect=make_client):
            manager.start()
            try:
                assert reconnecting.wait(timeout=_TIMEOUT_S)
                manager.stop()
                assert reconnect_aborted.is_set()
                assert not manager.started
            finally:
                if manager.started:
                    manager.stop()

    def test_tcp_connect_aborts_when_stop_event_is_set(self):
        import errno

        from miner_base.gateway_client import JSONRPCClient

        stop_event = threading.Event()
        connect_started = threading.Event()
        closed = threading.Event()

        class _PendingSocket:
            def setblocking(self, _flag: bool) -> None:
                pass

            def connect_ex(self, _address) -> int:
                connect_started.set()
                return errno.EINPROGRESS

            def close(self) -> None:
                closed.set()

        class _IdleSelector:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def register(self, _fileobj, _events) -> None:
                pass

            def select(self, timeout=None):
                stop_event.wait(timeout=timeout)
                return []

        cfg = MinerRpcConfig(transport="tcp", host="127.0.0.1", port=1)

        def trigger_stop():
            assert connect_started.wait(timeout=_TIMEOUT_S)
            stop_event.set()

        stopper = threading.Thread(target=trigger_stop, daemon=True)
        stopper.start()
        try:
            with (
                patch("miner_base.gateway_client.socket.socket", return_value=_PendingSocket()),
                patch(
                    "miner_base.gateway_client.selectors.DefaultSelector",
                    return_value=_IdleSelector(),
                ),
                pytest.raises(ConnectionAbortedError),
            ):
                JSONRPCClient(cfg, stop_event=stop_event)
            assert closed.is_set()
        finally:
            stopper.join(timeout=_TIMEOUT_S)

    def test_poll_thread_crash_logs_closes_admission_and_retires_job(
        self, miner_config, mock_mining_job, monkeypatch
    ):
        monkeypatch.setattr("miner_base.async_loop_manager._POLL_INTERVAL_SECONDS", 0.01)
        client = Mock(spec=MiningClient)
        client.get_mining_info.return_value = mock_mining_job

        manager = AsyncLoopManager(miner_config, MinerSettings(no_gateway=False))
        allow_crash = threading.Event()
        crashed = threading.Event()
        real_publish = manager._publish_mining_job
        publish_calls = 0

        def flaky_publish(job):
            nonlocal publish_calls
            publish_calls += 1
            if publish_calls == 2:
                assert allow_crash.wait(timeout=_TIMEOUT_S)
                crashed.set()
                raise RuntimeError("unexpected publish failure")
            return real_publish(job)

        monkeypatch.setattr(manager, "_publish_mining_job", flaky_publish)

        with (
            patch("miner_base.async_loop_manager._make_client", return_value=client),
            patch("miner_base.async_loop_manager._LOGGER") as logger,
        ):
            manager.start()
            try:
                poll_thread = manager._thread
                assert poll_thread is not None
                allow_crash.set()
                assert crashed.wait(timeout=_TIMEOUT_S)
                poll_thread.join(timeout=_TIMEOUT_S)
                assert not manager.started
                assert manager._thread is None
                assert manager._submission_executor is None
                assert manager.get_mining_job() is None
                assert not manager._accepting_submissions
                logger.exception.assert_called_with("Async loop manager thread crashed")
                # Clean teardown allows a fresh restart without leaking the old pool.
                manager.start()
                assert manager.started
            finally:
                manager.stop()


class TestOutageLogging:
    @staticmethod
    def _poll(manager: AsyncLoopManager, *results: object) -> list[str]:
        """Poll once per result (a job or an error); return the manager's log calls."""
        client = Mock(spec=MiningClient)
        client.get_mining_info.side_effect = results
        with (
            patch("miner_base.async_loop_manager._make_client", return_value=client),
            patch("miner_base.async_loop_manager._LOGGER") as logger,
        ):
            for _ in results:
                assert manager._poll_once(threading.Event())
        return [name for name, _, _ in logger.method_calls]

    @pytest.mark.parametrize(
        "error", [FileNotFoundError("no socket"), ConnectionRefusedError("refused")]
    )
    def test_outage_logs_once_when_it_starts_and_once_when_it_ends(
        self, miner_config, mock_mining_job, error
    ):
        manager = AsyncLoopManager(miner_config, None)
        manager._publish_mining_job(mock_mining_job)
        manager._last_poll_ok_at = -math.inf

        calls = self._poll(manager, error, error, error, mock_mining_job, mock_mining_job)

        # Outage warning, stale job retired, gateway back.
        assert calls == ["warning", "warning", "info"]

    def test_each_reason_in_an_outage_is_logged_once(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        refused = ConnectionRefusedError("refused")
        no_descriptors = OSError(errno.EMFILE, "Too many open files")

        calls = self._poll(manager, refused, no_descriptors, refused, no_descriptors)

        assert calls == ["warning", "warning"]

    @pytest.mark.parametrize("failed_retries", [0, 1])
    def test_an_outage_at_startup_is_reported_once(
        self, miner_config, mock_mining_job, failed_retries
    ):
        manager = AsyncLoopManager(miner_config, None, startup_fail_open=True)
        refused = ConnectionRefusedError("refused")
        with patch("miner_base.async_loop_manager._make_client", side_effect=refused):
            manager._get_initial_job(threading.Event())

        calls = self._poll(manager, *[refused] * failed_retries, mock_mining_job)

        assert calls == ["info"]

    @pytest.mark.parametrize("at_startup", [False, True])
    def test_a_long_outage_is_reported_again(self, miner_config, at_startup):
        manager = AsyncLoopManager(miner_config, None, startup_fail_open=True)
        refused = ConnectionRefusedError("refused")
        with patch("miner_base.async_loop_manager.time") as clock:
            clock.monotonic.return_value = 1000.0
            if at_startup:
                with patch("miner_base.async_loop_manager._make_client", side_effect=refused):
                    manager._get_initial_job(threading.Event())
            else:
                assert self._poll(manager, refused) == ["warning"]
            calls = []
            for now in (1299.0, 1300.0, 1301.0):
                clock.monotonic.return_value = now
                calls.append(self._poll(manager, refused))

        assert calls == [[], ["warning"], []]

    @patch("miner_base.async_loop_manager._make_client")
    def test_a_restart_forgets_the_last_outage(
        self, mock_make_client, miner_config, mock_mining_job, monkeypatch
    ):
        manager = AsyncLoopManager(miner_config, None)
        refused = ConnectionRefusedError("refused")
        assert self._poll(manager, refused) == ["warning"]
        mock_make_client.return_value.get_mining_info.side_effect = [mock_mining_job, refused]
        # No poll thread: a successful background poll would clear the outage by itself.
        monkeypatch.setattr(manager, "_poll_loop", lambda stop_event: None)
        manager.start()
        try:
            with patch("miner_base.async_loop_manager._LOGGER") as logger:
                manager._poll_once(threading.Event())
        finally:
            manager.stop()
        logger.warning.assert_called_once()

    def test_other_errors_keep_their_traceback(self, miner_config, mock_mining_job):
        manager = AsyncLoopManager(miner_config, None)
        error = Exception("JSON-RPC error -32000: boom")

        calls = self._poll(manager, error, error, mock_mining_job)

        assert calls == ["exception", "exception", "info"]

    def test_another_error_ends_the_outage(self, miner_config):
        manager = AsyncLoopManager(miner_config, None)
        disconnected = ConnectionError("closed")
        rpc_error = Exception("JSON-RPC error -32000: boom")

        calls = self._poll(manager, disconnected, rpc_error, disconnected)

        assert calls == ["warning", "exception", "warning"]


class TestPinnedMiningJob:
    """MINER_PIN_MINING_JOB: the first mining job is kept for the life of the process."""

    @pytest.fixture
    def manager(self, miner_config) -> AsyncLoopManager:
        return AsyncLoopManager(
            miner_config, MinerSettings(pin_mining_job=True, skip_block_submission=True)
        )

    @staticmethod
    def _job() -> Mock:
        job = Mock(spec=MiningJob)
        job.cert_version = CertificateVersion.PLAIN_FP8
        return job

    @staticmethod
    def _run_poll_loop(manager: AsyncLoopManager, poll_once: Mock) -> bool:
        """Run ``_poll_loop`` for 0.2 s, stop it; return whether it was still running."""
        manager._poll_once = poll_once
        stop_event = threading.Event()
        thread = threading.Thread(target=manager._poll_loop, args=(stop_event,), daemon=True)
        thread.start()
        thread.join(0.2)
        alive = thread.is_alive()
        stop_event.set()
        thread.join(_TIMEOUT_S)
        assert not thread.is_alive()
        return alive

    def test_keeps_mining_the_first_job(self, manager):
        """Later jobs and stale-job retirements neither replace the first job nor fire
        job-changed callbacks."""
        changed = []
        manager.register_mining_job_changed_callback(lambda: changed.append(True))
        first, second = self._job(), self._job()

        assert not manager._publish_mining_job(None)
        assert manager._publish_mining_job(first)
        assert not manager._publish_mining_job(second)
        assert not manager._publish_mining_job(None)
        assert changed == [True]
        assert manager.get_mining_job() is first

    def test_wait_for_mining_job_wakes_when_the_first_job_is_published(self, manager):
        assert manager.wait_for_mining_job(0.01) is None
        job = self._job()
        publisher = threading.Timer(0.05, manager._publish_mining_job, (job,))
        publisher.start()
        assert manager.wait_for_mining_job(30.0) is job
        publisher.join()

    def test_poll_crash_teardown_clears_a_pinned_job(self, manager):
        assert manager._publish_mining_job(self._job())
        manager._teardown_after_poll_crash()
        assert manager.get_mining_job() is None

    def test_pinned_job_ignores_retirement_outside_a_stop(self, manager):
        assert manager._publish_mining_job(self._job())
        assert not manager._publish_mining_job(None)
        manager._stop_in_progress = True
        assert manager._publish_mining_job(None)
        assert manager.get_mining_job() is None

    def test_poll_loop_stops_polling_once_pinned(self, manager):
        assert manager._publish_mining_job(self._job())
        poll_once = Mock(return_value=True)
        assert self._run_poll_loop(manager, poll_once)
        poll_once.assert_not_called()

    def test_poll_loop_keeps_reporting_hashes_once_pinned(self, manager, monkeypatch):
        monkeypatch.setattr("miner_base.async_loop_manager._REPORT_INTERVAL_SECONDS", 0.01)
        assert manager._publish_mining_job(self._job())
        client = manager._client = Mock(spec=MiningClient)
        manager.increment_credited_hashes(7)
        assert self._run_poll_loop(manager, Mock(return_value=True))
        client.increment_inner_hash_counter.assert_called_once_with(7)

    def test_pinned_reporting_reconnects_after_a_failed_report(self, manager, monkeypatch):
        monkeypatch.setattr("miner_base.async_loop_manager._REPORT_INTERVAL_SECONDS", 0.01)
        job = self._job()
        assert manager._publish_mining_job(job)
        dropped = manager._client = Mock(spec=MiningClient)
        dropped.increment_inner_hash_counter.side_effect = TimeoutError("no reply")
        fresh = Mock(spec=MiningClient)
        monkeypatch.setattr("miner_base.async_loop_manager._make_client", lambda *_a, **_k: fresh)
        manager.increment_credited_hashes(7)
        assert self._run_poll_loop(manager, Mock(return_value=True))
        dropped.close.assert_called_once()
        fresh.increment_inner_hash_counter.assert_called_once_with(7)
        fresh.get_mining_info.assert_not_called()
        assert manager.get_mining_job() is job

    def test_poll_loop_polls_until_the_first_job_is_pinned(self, manager):
        job = self._job()

        def publish(stop_event: threading.Event) -> bool:
            manager._publish_mining_job(job)
            return True

        poll_once = Mock(side_effect=publish)
        self._run_poll_loop(manager, poll_once)
        assert poll_once.call_count == 1


@pytest.fixture
def silent_gateway(tmp_path, monkeypatch) -> Iterator[MinerRpcConfig]:
    """A gateway that accepts connections and reads requests but never answers, with a
    short poll deadline."""
    from miner_base import gateway_client

    monkeypatch.setattr(gateway_client, "_POLL_RPC_TIMEOUT_SECONDS", 0.2)
    socket_path = str(tmp_path / "gw.sock")
    server = socket_module.socket(socket_module.AF_UNIX, socket_module.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(8)
    peers: list[socket_module.socket] = []
    stop = threading.Event()

    def accept() -> None:
        server.settimeout(0.05)
        while not stop.is_set():
            try:
                peers.append(server.accept()[0])
            except TimeoutError:
                continue

    acceptor = threading.Thread(target=accept, daemon=True)
    acceptor.start()
    try:
        yield MinerRpcConfig(transport="uds", socket_path=socket_path)
    finally:
        stop.set()
        acceptor.join(timeout=_TIMEOUT_S)
        for peer in peers:
            peer.close()
        server.close()


def _serve_one_reply(path: str, reply: bytes, pieces: int, gap: float) -> threading.Thread:
    """A gateway that answers one request with ``reply`` in ``pieces`` writes ``gap`` apart."""
    server = socket_module.socket(socket_module.AF_UNIX, socket_module.SOCK_STREAM)
    server.bind(path)
    server.listen(1)

    def serve() -> None:
        conn, _ = server.accept()
        with conn, server:
            conn.recv(1 << 16)
            size = -(-len(reply) // pieces)
            for start in range(0, len(reply), size):
                time.sleep(gap)
                with suppress(OSError):
                    conn.sendall(reply[start : start + size])
            time.sleep(0.2)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return thread


class TestRpcDeadline:
    _REPLY = b'{"jsonrpc": "2.0", "id": 1, "result": 42}\n'

    def _call(self, tmp_path, pieces: int, gap: float, timeout: float):
        path = str(tmp_path / "gw.sock")
        server = _serve_one_reply(path, self._REPLY, pieces, gap)
        client = JSONRPCClient(MinerRpcConfig(transport="uds", socket_path=path))
        try:
            return client.call("getMiningInfo", timeout=timeout)
        finally:
            client.close()
            server.join(timeout=_TIMEOUT_S)

    def test_a_fragmented_reply_within_the_deadline_is_read(self, tmp_path):
        assert self._call(tmp_path, pieces=4, gap=0.02, timeout=2.0) == 42

    def test_a_reply_trickling_past_the_deadline_times_out(self, tmp_path):
        # Each piece arrives within the deadline of a per-read timeout; the whole does not.
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="getMiningInfo"):
            self._call(tmp_path, pieces=4, gap=0.15, timeout=0.3)
        assert time.monotonic() - started < 0.3 + 0.15 * 4


class TestSilentGateway:
    def test_a_poll_gives_up_and_closes_the_connection(self, silent_gateway):
        client = MiningClient(silent_gateway)
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="getMiningInfo"):
            client.get_mining_info()
        assert time.monotonic() - started < _TIMEOUT_S
        # The connection is dropped: a later call fails instead of reading a stale reply.
        with pytest.raises((OSError, ValueError)):
            client.get_mining_info()

    def test_startup_continues_without_a_job(self, silent_gateway):
        manager = AsyncLoopManager(
            silent_gateway, MinerSettings(no_gateway=False), startup_fail_open=True
        )
        started = time.monotonic()
        assert manager._get_initial_job(threading.Event()) == (True, None)
        assert time.monotonic() - started < _TIMEOUT_S
        assert manager._client is None

    def test_an_established_poll_retires_the_stale_job(self, silent_gateway, mock_mining_job):
        manager = AsyncLoopManager(silent_gateway, MinerSettings(no_gateway=False))
        manager._mining_job = mock_mining_job
        manager._last_poll_ok_at = time.monotonic() - 10.0
        started = time.monotonic()
        assert manager._poll_once(threading.Event()) is True
        assert time.monotonic() - started < _TIMEOUT_S
        assert manager.get_mining_job() is None
        assert manager._client is None
