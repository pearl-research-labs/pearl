"""``run_serving_step_completion`` never fails a serving step.

A step-completion failure, a native panic included (pyo3's ``PanicException``
is a ``BaseException``), is counted and logged; only ``KeyboardInterrupt`` and
``SystemExit`` propagate.
"""

import collections

import pytest
import torch
from vllm_miner import pipeline, runtime, winners


class PanicException(BaseException):
    """Stand-in for pyo3's PanicException."""


@pytest.fixture
def failing_step(monkeypatch):
    monkeypatch.setattr(winners, "_hit_path_failures", collections.Counter())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def fail_with(exc):
        def completion(device):
            assert device == torch.device("cuda", 0)
            raise exc

        monkeypatch.setattr(pipeline, "graph_replay_step_completion", completion)

    return fail_with


def test_a_panic_in_step_completion_does_not_reach_serving(failing_step):
    failing_step(PanicException("verifier panicked"))
    runtime.run_serving_step_completion()
    runtime.run_serving_step_completion()

    assert dict(winners._hit_path_failures) == {("step_completion", "PanicException"): 2}


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(1)])
def test_interrupts_propagate(failing_step, exc):
    failing_step(exc)

    with pytest.raises(type(exc)):
        runtime.run_serving_step_completion()
    assert not winners._hit_path_failures
