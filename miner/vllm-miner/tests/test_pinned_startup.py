"""MINER_PIN_MINING_JOB startup: vLLM's memory profile sees the planes-free footprint, and a
layer without its load-time B fails startup (host-only)."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def startup(monkeypatch):
    from vllm_miner import cpu_b, runtime, state

    finished = []
    states = []
    monkeypatch.setattr(
        cpu_b, "finish_load_time_preparation", lambda: finished.append(True), raising=False
    )
    monkeypatch.setattr(state, "all_states", lambda: states)

    def settings(pin: bool, no_mining: bool = False):
        monkeypatch.setattr(
            runtime,
            "miner_settings",
            lambda: SimpleNamespace(pin_mining_job=pin, no_mining=no_mining),
        )

    return runtime, settings, states, finished


def _state(name, *, published, mineable=True, experts=0, serves_from_published_weights=False):
    return SimpleNamespace(
        layer_name=name,
        mineable=mineable,
        job_ctx=object() if published else None,
        experts=experts,
        unmined_workspace=object() if serves_from_published_weights else None,
        b_prime_published=published,
    )


@pytest.mark.parametrize(("pin", "no_mining"), [(False, False), (True, True)])
def test_unpinned_or_unmined_startup_is_untouched(startup, pin, no_mining):
    runtime, settings, states, finished = startup
    settings(pin, no_mining)
    states.append(_state("a", published=False))
    runtime._finish_pinned_startup()
    assert finished == []


def test_a_pinned_startup_frees_the_load_time_buffers_and_names_an_unpublished_layer(
    startup, monkeypatch
):
    """Startup frees the load-time buffers; a mineable layer that published no B at load
    kept its planes and its delegate, so startup goes on and names it."""
    runtime, settings, states, finished = startup
    settings(True)
    states.extend(
        [
            _state("a", published=True),
            _state("b", published=False, mineable=False),
            _state("model.layers.3.mlp.experts", published=False),
        ]
    )
    warnings = []
    monkeypatch.setattr(runtime._LOGGER, "warning", warnings.append)
    runtime._finish_pinned_startup()
    assert finished == [True]
    assert len(warnings) == 1 and "model.layers.3.mlp.experts" in warnings[0]


def test_pinned_dense_fallback_warms_before_nested_profiling_capture(startup, monkeypatch):
    from vllm_miner import memory, pipeline
    from vllm_miner.capture import (
        graph_setup_no_mining,
        in_graph_setup_no_mining,
        mining_producer_admission_open,
    )

    runtime, settings, states, finished = startup
    settings(True)
    dense = _state("o_proj", published=True, serves_from_published_weights=True)
    states.extend(
        [
            dense,
            _state("unpublished", published=False, serves_from_published_weights=True),
            _state("experts", published=True, experts=32, serves_from_published_weights=True),
            _state("fp8_copy", published=True),
        ]
    )
    warmed = []

    def warm(state):
        assert finished == [True]
        assert mining_producer_admission_open()
        warmed.append(state)
        return True

    monkeypatch.setattr(pipeline, "warm_unmined_gemm", warm)
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", lambda _: graph_setup_no_mining())
    monkeypatch.setattr(runtime, "_mining_recordable", lambda: False)
    monkeypatch.setattr(memory, "estimate_peak_mining_bytes", lambda: 0)

    def capture(_self, *, profile_only=False):
        assert profile_only and in_graph_setup_no_mining()
        assert warmed == [dense]
        return 4096

    nested = runtime._make_capture_model_wrapper(capture)
    profile = runtime._make_memory_profile_wrapper(
        "determine_available_memory", reserve_mining_memory=True
    )
    assert profile(lambda runner: nested(runner, profile_only=True))(object()) == 4096


def test_pinned_mined_profile_warms_and_votes_before_the_capture_gate(startup, monkeypatch):
    import contextlib

    import torch
    from vllm import envs
    from vllm_miner import graph_replay, job_prep, memory, pipeline
    from vllm_miner.capture import graph_setup_no_mining, in_graph_setup_no_mining

    runtime, settings, states, finished = startup
    settings(True)
    states.append(_state("o_proj", published=True, serves_from_published_weights=True))
    events = []

    def record(phase):
        assert finished == [True]
        assert not in_graph_setup_no_mining()
        events.append(phase)
        return True

    @contextlib.contextmanager
    def profiling_capture():
        assert in_graph_setup_no_mining()
        events.append("mined capture")
        yield

    monkeypatch.setattr(envs, "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS", True)
    monkeypatch.setattr(graph_replay, "enabled", lambda: True)
    monkeypatch.setattr(graph_replay, "profiling_capture", profiling_capture)
    monkeypatch.setattr(job_prep, "current_job", object)
    monkeypatch.setattr(job_prep, "prepare_mining", lambda _: record("mining warmup"))
    monkeypatch.setattr(pipeline, "warm_unmined_gemm", lambda _: record("fallback warmup"))
    monkeypatch.setattr(pipeline, "reserve_hit_signals", lambda: record("hit prime"))
    monkeypatch.setattr(graph_replay, "prime_moe_launches", lambda _: record("MoE prime"))
    monkeypatch.setattr(runtime, "_mining_recordable", lambda: True)
    monkeypatch.setattr(
        runtime, "_all_ranks_ready_for_profiling", lambda ready: ready and record("vote")
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(runtime, "mining_suspended_for_capture", lambda _: graph_setup_no_mining())
    monkeypatch.setattr(memory, "estimate_peak_mining_bytes", lambda: 0)
    nested = runtime._make_capture_model_wrapper(lambda _self, *, profile_only: 4096)
    profile = runtime._make_memory_profile_wrapper(
        "determine_available_memory", reserve_mining_memory=True
    )
    assert profile(lambda runner: nested(runner, profile_only=True))(object()) == 4096
    assert not runtime._profile_mining_ready.get()
    # Every warm-up and prime precedes the ranks' vote, and the vote the mined capture.
    assert events[-2:] == ["vote", "mined capture"]
    assert set(events[:-2]) == {"fallback warmup", "mining warmup", "hit prime", "MoE prime"}
