"""MINER_PIN_MINING_JOB: the first mining job is kept for the life of the process."""

import threading
from unittest.mock import Mock

import pytest
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.settings import MinerSettings
from pearl_gateway.blockchain_utils.zk_certificate import CertificateVersion
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gateway.config import MinerRpcConfig


@pytest.fixture
def miner_config() -> MinerRpcConfig:
    return MinerRpcConfig(transport="uds", socket_path="/temp/gateway.pipe")


def _job() -> Mock:
    job = Mock(spec=MiningJob)
    job.cert_version = CertificateVersion.PLAIN_FP8
    return job


def test_pinned_manager_keeps_mining_the_first_job(miner_config):
    """Later jobs and stale-job retirements neither replace the first job nor fire
    job-changed callbacks, and launch admission keeps admitting the pinned job."""
    manager = AsyncLoopManager(
        miner_config, MinerSettings(pin_mining_job=True, skip_block_submission=True)
    )
    changed = []
    manager.register_mining_job_changed_callback(lambda: changed.append(True))
    first, second = _job(), _job()

    assert not manager._publish_mining_job(None)
    assert manager._publish_mining_job(first)
    assert not manager._publish_mining_job(second)
    assert not manager._publish_mining_job(None)
    assert changed == [True]
    assert manager.get_mining_job() is first
    with manager.mining_launch_admission(first) as decision:
        assert decision.launch
    with manager.mining_launch_admission(second) as decision:
        assert not decision.launch


def test_wait_for_mining_job_wakes_when_the_first_job_is_published(miner_config):
    manager = AsyncLoopManager(
        miner_config, MinerSettings(pin_mining_job=True, skip_block_submission=True)
    )
    assert manager.wait_for_mining_job(0.01) is None
    job = _job()
    publisher = threading.Timer(0.05, manager._publish_mining_job, (job,))
    publisher.start()
    assert manager.wait_for_mining_job(30.0) is job
    publisher.join()
