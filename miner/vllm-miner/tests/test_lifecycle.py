"""Pearl ownership of vLLM worker sleep, wake-up and weight reload."""

import pytest
import torch
from vllm_miner import capture, runtime
from vllm_miner import lifecycle as lifecycle_module
from vllm_miner.capture import (
    gpu_mining_producer,
    mining_attempt,
    mining_launches_suspended,
    open_mining_admission,
    resume_mining_producers,
)
from vllm_miner.settings import miner_settings, set_miner_settings

DEVICE = torch.device("cuda", 0)


@pytest.fixture
def owner(monkeypatch):
    pointers = {(1, "weight"): 101, (1, "buffers.b_prime"): 202}
    disabled = []
    monkeypatch.setattr(lifecycle_module, "_state_pointers", lambda: dict(pointers))
    monkeypatch.setattr(
        lifecycle_module, "wait_for_gpu_runtime_quiesced", lambda _timeout: (True, None)
    )
    monkeypatch.setattr(lifecycle_module, "all_states", lambda: [])
    monkeypatch.setattr(lifecycle_module, "disable_mining_after_runtime_failure", disabled.append)
    yield lifecycle_module.PearlWorkerLifecycle(), pointers, disabled
    resume_mining_producers()


def _admitted() -> bool:
    with gpu_mining_producer() as admitted:
        return admitted


def test_level_one_sleep_holds_producers_until_every_tag_wakes(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.before_sleep(1)
    assert not _admitted()
    assert mining_launches_suspended()
    lifecycle.after_wake(["weights"])
    assert not _admitted()
    lifecycle.after_wake(["kv_cache"])

    assert _admitted()
    assert not mining_launches_suspended()
    assert disabled == []


def test_wake_without_tags_wakes_everything(owner):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    assert _admitted()


def test_second_sleep_inside_an_open_interval_is_rejected(owner):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    with pytest.raises(RuntimeError, match="already open"):
        lifecycle.before_sleep(1)

    assert not _admitted()


def test_quiesce_timeout_disables_mining_and_keeps_producers_out(owner, monkeypatch):
    lifecycle, _pointers, disabled = owner
    monkeypatch.setattr(
        lifecycle_module,
        "wait_for_gpu_runtime_quiesced",
        lambda _timeout: (False, "mining GPU work did not quiesce"),
    )

    with pytest.raises(TimeoutError, match="did not quiesce"):
        lifecycle.before_sleep(1)

    assert not _admitted()
    assert disabled == ["vLLM sleep failed"]


def test_moved_storage_disables_mining_but_wake_up_succeeds(owner):
    lifecycle, pointers, disabled = owner

    lifecycle.before_sleep(1)
    pointers[(1, "buffers.b_prime")] = 303
    lifecycle.after_wake(["weights"])
    lifecycle.after_wake(["kv_cache"])

    assert not _admitted()
    assert len(disabled) == 1 and "buffers.b_prime" in disabled[0]


def test_failed_lifecycle_passes_later_intervals_through(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.fail("vLLM sleep failed")
    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    assert disabled == ["vLLM sleep failed"]


def test_a_stray_wake_and_an_unsupported_level_leave_admission_open(owner):
    lifecycle, _pointers, disabled = owner

    lifecycle.after_wake(None)
    with pytest.raises(ValueError, match="sleep level 3"):
        lifecycle.before_sleep(3)

    assert _admitted()
    assert disabled == []


@pytest.mark.parametrize("registered", [False, True], ids=["no_state", "state"])
def test_weight_rewrites_are_refused_only_while_a_state_is_registered(
    owner, monkeypatch, registered
):
    lifecycle, _pointers, disabled = owner
    monkeypatch.setattr(lifecycle_module, "all_states", lambda: [object()] if registered else [])

    if registered:
        with pytest.raises(RuntimeError, match="rewrites weights"):
            lifecycle.before_sleep(2)
        with pytest.raises(RuntimeError, match="rewrites weights"):
            lifecycle_module.refuse_weight_rewrite("reload_weights")
        assert _admitted()
    else:
        lifecycle.before_sleep(2)
        lifecycle.after_wake(None)
        lifecycle_module.refuse_weight_rewrite("reload_weights")
    assert disabled == []


@pytest.fixture
def fresh_breaker(monkeypatch):
    monkeypatch.setattr(capture, "_BREAKER", capture.DeviceCircuitBreaker())


@pytest.mark.parametrize("trip", ["oom", "disabled"])
def test_a_tripped_device_breaker_survives_a_sleep_interval(owner, fresh_breaker, trip):
    lifecycle, _pointers, disabled = owner
    if trip == "oom":
        capture.report_device_oom(DEVICE)
    else:
        capture.disable_device_mining(DEVICE, "kernel fault")

    lifecycle.before_sleep(1)
    lifecycle.after_wake(None)

    # Process admission reopens; the device breaker still keeps this GPU out.
    assert _admitted()
    assert not mining_attempt(DEVICE)
    assert disabled == []


@pytest.fixture
def real_runtime_failure(monkeypatch):
    """Route lifecycle failures to the real runtime kill switch and undo it afterwards."""
    settings = miner_settings()
    monkeypatch.setattr(runtime, "_runtime_startup_disabled", False)
    monkeypatch.setattr(
        lifecycle_module,
        "disable_mining_after_runtime_failure",
        runtime.disable_mining_after_runtime_failure,
    )
    yield
    set_miner_settings(settings)
    open_mining_admission()


def test_runtime_failure_inside_the_interval_keeps_mining_off_after_wake(
    owner, fresh_breaker, real_runtime_failure
):
    lifecycle, _pointers, _disabled = owner

    lifecycle.before_sleep(1)
    with mining_attempt(DEVICE) as attempt:
        assert attempt
        runtime.disable_mining_after_runtime_failure("mined launch failed")
    lifecycle.after_wake(None)

    assert miner_settings().no_mining
    assert not _admitted()
