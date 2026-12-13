"""A pinned mining job clears on teardown and stops gateway polling; empty planes are refused."""

import threading
from unittest.mock import Mock

import pytest
import torch
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.commitment import retain_plane
from miner_base.protocol import HashId
from miner_base.settings import MinerSettings
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gateway.config import MinerRpcConfig


def _pinned_manager() -> AsyncLoopManager:
    config = MinerRpcConfig(transport="uds", socket_path="/temp/gateway.pipe")
    return AsyncLoopManager(config, MinerSettings(pin_mining_job=True, skip_block_submission=True))


def _job() -> Mock:
    job = Mock(spec=MiningJob)
    job.cert_version = CertificateVersion.PLAIN_FP8
    return job


def test_poll_crash_teardown_clears_a_pinned_job():
    manager = _pinned_manager()
    assert manager._publish_mining_job(_job())
    manager._teardown_after_poll_crash()
    assert manager.get_mining_job() is None


def test_pinned_job_ignores_retirement_outside_a_stop():
    manager = _pinned_manager()
    job = _job()
    assert manager._publish_mining_job(job)
    assert not manager._publish_mining_job(None)
    manager._stop_in_progress = True
    assert manager._publish_mining_job(None)
    assert manager.get_mining_job() is None


def test_poll_loop_stops_polling_once_pinned():
    manager = _pinned_manager()
    assert manager._publish_mining_job(_job())
    manager._poll_once = Mock(return_value=True)
    stop_event = threading.Event()
    thread = threading.Thread(target=manager._poll_loop, args=(stop_event,), daemon=True)
    thread.start()
    thread.join(0.2)
    assert thread.is_alive()
    stop_event.set()
    thread.join(5.0)
    assert not thread.is_alive()
    manager._poll_once.assert_not_called()


def test_poll_loop_polls_until_the_first_job_is_pinned():
    manager = _pinned_manager()
    job = _job()

    def poll_once(stop_event: threading.Event) -> bool:
        manager._publish_mining_job(job)
        return True

    manager._poll_once = Mock(side_effect=poll_once)
    stop_event = threading.Event()
    thread = threading.Thread(target=manager._poll_loop, args=(stop_event,), daemon=True)
    thread.start()
    thread.join(0.2)
    stop_event.set()
    thread.join(5.0)
    assert manager._poll_once.call_count == 1


def test_retain_plane_refuses_an_empty_plane():
    with pytest.raises(ValueError, match="empty"):
        retain_plane(
            torch.empty(0, 16, dtype=torch.uint8), bytes(32), HashId.BLAKE3_CHUNK_1024, threads=1
        )
