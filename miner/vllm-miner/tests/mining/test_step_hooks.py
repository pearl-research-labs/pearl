"""The model-runner step hooks: a mined serving step publishes the live job's B before it
executes and completes after execute and sample; a completion failure never fails a step."""

import collections
from types import SimpleNamespace

import pytest
import torch
from vllm_miner import winners
from vllm_miner.mining import graph_hooks


def _is_wrapped(cls: type[object], method_name: str) -> bool:
    return bool(getattr(getattr(cls, method_name), "_pearl_wrapped_once", False))


def test_graph_hooks_wrap_the_runner_steps():
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm_miner.mining.graph_hooks import install_graph_hooks

    install_graph_hooks()

    assert _is_wrapped(GPUModelRunner, "execute_model")
    assert _is_wrapped(GPUModelRunner, "sample_tokens")


@pytest.mark.parametrize("graph_enabled", [True, False], ids=["graph", "eager"])
def test_serving_steps_publish_and_complete_only_when_mining_in_graphs(monkeypatch, graph_enabled):
    """A real serving step publishes the live job before it executes and runs the step
    completion after execute and sample when mining in CUDA graphs; dummy runs and
    eager workers skip both."""
    from vllm_miner.mining import graph_hooks, graphs
    from vllm_miner.plugin import wrap_callable_once

    events = []

    class FakeRunner:
        def execute_model(self, scheduler_output, *args, **kwargs):
            events.append("execute")
            return "executed"

        def sample_tokens(self, *args, **kwargs):
            events.append("sample")
            return "sampled"

    monkeypatch.setattr(graphs, "enabled", lambda: graph_enabled)
    monkeypatch.setattr(graph_hooks, "publish_live_job", lambda: events.append("publish"))
    monkeypatch.setattr(
        graph_hooks, "run_serving_step_completion", lambda: events.append("complete")
    )

    wrap_callable_once(FakeRunner, "execute_model", graph_hooks._make_execute_model_wrapper)
    wrap_callable_once(FakeRunner, "sample_tokens", graph_hooks._make_sample_tokens_wrapper)
    runner = FakeRunner()
    assert runner.execute_model(SimpleNamespace(), dummy_run=True) == "executed"
    assert events == ["execute"]
    events.clear()
    assert runner.execute_model(SimpleNamespace()) == "executed"
    assert runner.sample_tokens() == "sampled"
    if graph_enabled:
        assert events == ["publish", "execute", "complete", "sample", "complete"]
    else:
        assert events == ["execute", "sample"]


# --- run_serving_step_completion never fails a serving step -----------------------------------
# A step-completion failure, a native panic included (pyo3's ``PanicException`` is a
# ``BaseException``), is counted and logged; only ``KeyboardInterrupt`` and ``SystemExit``
# propagate.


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

        monkeypatch.setattr(graph_hooks, "replay_step_completion", completion)

    return fail_with


def test_a_panic_in_step_completion_does_not_reach_serving(failing_step):
    failing_step(PanicException("verifier panicked"))
    graph_hooks.run_serving_step_completion()
    graph_hooks.run_serving_step_completion()

    assert dict(winners._hit_path_failures) == {("step_completion", "PanicException"): 2}


@pytest.mark.parametrize("exc", [KeyboardInterrupt(), SystemExit(1)])
def test_interrupts_propagate(failing_step, exc):
    failing_step(exc)

    with pytest.raises(type(exc)):
        graph_hooks.run_serving_step_completion()
    assert not winners._hit_path_failures
