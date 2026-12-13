"""Strict prefill cadence on a real vLLM scheduler (CPU only, no model weights)."""

import json

import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm_miner.scheduler import StrictCadenceAsyncScheduler

BLOCK = 16
BUDGET = 128


@pytest.fixture(autouse=True)
def async_manager():
    """The scheduler never touches the mining runtime (overrides the conftest GPU fixture)."""
    yield None


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-llama")
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 1000,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
    }
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def make_scheduler(model_dir: str, cls: type, *, dp: int = 2) -> Scheduler:
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=model_dir, skip_tokenizer_init=True, max_model_len=4096),
        scheduler_config=SchedulerConfig(
            max_num_seqs=16,
            max_num_batched_tokens=BUDGET,
            max_model_len=4096,
            is_encoder_decoder=False,
            async_scheduling=True,
        ),
        cache_config=CacheConfig(block_size=BLOCK, enable_prefix_caching=False),
    )
    # What a MoE DP rank's scheduler sees; set after validation, which wants dp GPUs.
    vllm_config.parallel_config.data_parallel_size = dp
    vllm_config.cache_config.num_gpu_blocks = 1000
    spec = FullAttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=1000,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
    )


def add(scheduler: Scheduler, name: str, prompt_len: int) -> None:
    params = SamplingParams(max_tokens=64, ignore_eos=True)
    scheduler.add_request(Request(name, list(range(prompt_len)), params, None))


def step(scheduler: Scheduler, *, throttle: bool) -> dict[str, int]:
    """One schedule + update, sampling one token for every request that finished prefill."""
    out = scheduler.schedule(throttle)
    scheduled = dict(out.num_scheduled_tokens)
    sampled = [
        [] if scheduler.requests[rid].is_prefill_chunk else [7] for rid in out.num_scheduled_tokens
    ]
    runner_out = ModelRunnerOutput(req_ids=list(scheduled), sampled_token_ids=sampled)
    scheduler.update_from_output(out, runner_out)
    return scheduled


def step_prefills(scheduler: Scheduler, *, throttle: bool) -> set[str]:
    """Ids that got prompt tokens in one step."""
    in_prefill = {
        rid for rid, r in scheduler.requests.items() if r.num_computed_tokens < r.num_prompt_tokens
    }
    return in_prefill & set(step(scheduler, throttle=throttle))


def waiting_ids(scheduler: Scheduler) -> list[str]:
    return [r.request_id for r in scheduler.waiting]


def test_off_cadence_step_on_prefill_only_rank_schedules_nothing(model_dir):
    sched = make_scheduler(model_dir, StrictCadenceAsyncScheduler)
    for i in range(3):
        add(sched, f"r{i}", 32)

    for _ in range(3):
        assert step(sched, throttle=True) == {}
        assert waiting_ids(sched) == ["r0", "r1", "r2"]
        assert sched.running == []
    assert sched.get_request_counts() == (0, 3)

    assert step(sched, throttle=False) == {"r0": 32, "r1": 32, "r2": 32}
    assert waiting_ids(sched) == []


def test_stock_scheduler_prefills_off_cadence_on_prefill_only_rank(model_dir):
    # The behavior the strict scheduler removes.
    sched = make_scheduler(model_dir, AsyncScheduler)
    add(sched, "r0", 32)
    assert step(sched, throttle=True) == {"r0": 32}


def test_in_flight_prefill_chunk_waits_for_cadence(model_dir):
    sched = make_scheduler(model_dir, StrictCadenceAsyncScheduler)
    add(sched, "long", 3 * BUDGET)
    add(sched, "next", 32)

    assert step(sched, throttle=False) == {"long": BUDGET}
    assert [r.request_id for r in sched.running] == ["long"]
    assert sched.running[0].is_prefill_chunk

    assert step(sched, throttle=True) == {}
    assert [r.request_id for r in sched.running] == ["long"]
    assert waiting_ids(sched) == ["next"]
    assert step(sched, throttle=False) == {"long": BUDGET}


def test_rank_with_running_decode_matches_stock(model_dir):
    strict = make_scheduler(model_dir, StrictCadenceAsyncScheduler)
    stock = make_scheduler(model_dir, AsyncScheduler)
    pattern = [False, True, True, False, True, False, True, True]
    for sched in (strict, stock):
        add(sched, "d0", 32)
    history = {id(strict): [], id(stock): []}
    for i, throttle in enumerate(pattern):
        for sched in (strict, stock):
            if i == 1:
                add(sched, "w1", 32)  # arrives while d0 decodes
            history[id(sched)].append(step(sched, throttle=throttle))
    assert history[id(strict)] == history[id(stock)]
    # The new request waited for the cadence step at index 3.
    assert [("w1" in s) for s in history[id(strict)][:4]] == [False, False, False, True]


def test_backlog_never_prefills_off_cadence(model_dir):
    strict = make_scheduler(model_dir, StrictCadenceAsyncScheduler)
    stock = make_scheduler(model_dir, AsyncScheduler)
    for sched in (strict, stock):
        add(sched, "d0", 32)
        step(sched, throttle=False)
        for i in range(6):  # 6 x 64 tokens: more than one cadence step's budget
            add(sched, f"w{i}", 64)
        step(sched, throttle=False)  # cadence step cannot drain the backlog

    assert stock.prefill_capacity_bound
    assert not strict.prefill_capacity_bound
    assert step_prefills(stock, throttle=True)  # stock escapes the cadence
    for _ in range(5):
        scheduled_before = strict.get_request_counts()
        assert step_prefills(strict, throttle=True) == set()
        assert strict.get_request_counts() == scheduled_before
    assert step_prefills(strict, throttle=False)


def test_non_dp_engine_keeps_stock_idle_behavior(model_dir):
    # A non-DP engine core counts only executed steps, so holding an idle rank would never end.
    sched = make_scheduler(model_dir, StrictCadenceAsyncScheduler, dp=1)
    add(sched, "r0", 32)
    assert step(sched, throttle=True) == {"r0": 32}


def test_plugin_installs_scheduler(monkeypatch):
    from vllm_miner.plugin import install_strict_cadence_scheduler, register_pearl_miner_layer

    # install_* rebinds the method on the class; monkeypatch restores it after the test.
    monkeypatch.setattr(SchedulerConfig, "get_scheduler_cls", SchedulerConfig.get_scheduler_cls)
    register_pearl_miner_layer()
    install_strict_cadence_scheduler()  # idempotent
    assert SchedulerConfig.get_scheduler_cls._pearl_wrapped_once

    def resolve(**kwargs: object) -> type:
        return SchedulerConfig.default_factory(**kwargs).get_scheduler_cls()

    assert resolve(async_scheduling=True) is StrictCadenceAsyncScheduler
    # A user-given --scheduler-cls is kept.
    assert resolve(async_scheduling=True, scheduler_cls=AsyncScheduler) is AsyncScheduler
    assert (
        resolve(async_scheduling=True, scheduler_cls="vllm.v1.core.sched.scheduler.Scheduler")
        is Scheduler
    )
    assert resolve(async_scheduling=False) is Scheduler
