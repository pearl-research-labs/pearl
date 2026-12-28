"""Greedy generations under ``--quantization pearl`` match recorded references.

Each model serves eagerly (``--enforce-eager``) once with mining enabled and once with
the ``MINER_NO_MINING`` kill switch. Mining runs only inside captured CUDA graphs, so
both serve unmined and credit nothing. Regenerate ``reference_outputs.json`` with
``REGENERATE_VLLM_REFERENCES=true``.
"""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

MODELS = {
    "qwen3_dense": "Qwen/Qwen3-0.6B",
    "olmoe": "allenai/OLMoE-1B-7B-0125-Instruct",
}
PROMPTS = {
    "translate": [
        {
            "role": "system",
            "content": "You are a French translator. Reply with ONLY the French translation "
            "of the user's sentence. No preamble, no quotes, no explanation.",
        },
        {"role": "user", "content": "The cat is on the table."},
    ],
    "capital": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
}
REFERENCES_FILE = Path(__file__).with_name("reference_outputs.json")
REGENERATE = os.environ.get("REGENERATE_VLLM_REFERENCES", "").lower() in ("1", "true", "yes")
# The smallest captured size that admits dense-layer mining.
DENSE_GRAPH_TOKENS = 2048


def _credited_hashes(llm) -> int:
    # Nested, so it is pickled by value: the engine processes cannot import this module.
    def read_counter(_worker):
        from vllm_miner.plugin.runtime import try_get_async_manager

        manager = try_get_async_manager()
        assert manager is not None
        return manager.credited_hashes

    return llm.collective_rpc(read_counter)[0]


def _llm(model_id: str, **overrides):
    from vllm import LLM

    options = {
        "quantization": "pearl",
        "max_model_len": 2048,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.5,
        "attention_config": {"backend": "TRITON_ATTN"},
    }
    return LLM(MODELS[model_id], **(options | overrides))


@pytest.fixture(scope="module")
def references():
    refs = json.loads(REFERENCES_FILE.read_text()) if REFERENCES_FILE.exists() else {}
    yield refs
    if REGENERATE:
        REFERENCES_FILE.write_text(json.dumps(refs, indent=2, sort_keys=True) + "\n")


@pytest.mark.parametrize("mining", [True, False], ids=["mining", "no_mining"])
@pytest.mark.parametrize("model_id", MODELS)
def test_generation_matches_reference(model_id, mining, references, monkeypatch):
    monkeypatch.setenv("MINER_NO_MINING", str(not mining).lower())
    monkeypatch.setenv("MINER_NO_GATEWAY", "true")
    # Lets collective_rpc ship the counter probe below to the worker.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import SamplingParams

    llm = _llm(model_id)
    try:
        params = SamplingParams(temperature=0, max_tokens=32)
        mismatches = {}
        for prompt_id, messages in PROMPTS.items():
            key = f"{model_id}_{prompt_id}_{'mining' if mining else 'no_mining'}"
            output = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False})
            text = output[0].outputs[0].text
            if REGENERATE:
                references[key] = text
            elif references.get(key) != text:
                mismatches[key] = {"expected": references.get(key), "actual": text}
        assert not mismatches, json.dumps(mismatches, indent=2, ensure_ascii=False)
        # Eager serving never mines, with or without the kill switch.
        assert _credited_hashes(llm) == 0
    finally:
        llm.llm_engine.engine_core.shutdown()


def test_level_one_sleep_keeps_graph_replay_and_refuses_level_two(monkeypatch):
    """Captured mined graphs and the B a pinned job published at load survive a
    level-1 sleep in place; a level-2 sleep and a reload, which rewrite the weights they
    were encoded from, are refused without pausing serving."""
    monkeypatch.setenv("MINER_NO_GATEWAY", "true")
    monkeypatch.setenv("MINER_PIN_MINING_JOB", "true")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import SamplingParams

    llm = _llm(
        "qwen3_dense",
        enforce_eager=False,
        enable_sleep_mode=True,
        max_model_len=2 * DENSE_GRAPH_TOKENS,
        max_num_batched_tokens=DENSE_GRAPH_TOKENS,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, DENSE_GRAPH_TOKENS]},
    )
    try:
        # One prefill step fills the dense-mining graph; its replay earns the credit.
        prompt = {"prompt_token_ids": list(range(1000, 1000 + DENSE_GRAPH_TOKENS))}
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

        def mined_generation() -> tuple[list[int], int]:
            before = _credited_hashes(llm)
            output = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            return list(output.token_ids), _credited_hashes(llm) - before

        tokens, credited = mined_generation()
        assert credited > 0
        llm.sleep(level=1)
        llm.wake_up()
        tokens_after_wake, credited_after_wake = mined_generation()
        assert tokens_after_wake == tokens
        assert credited_after_wake > 0
        # Refused before the engine pauses: serving goes on, still mined. (A sleep
        # clears the prefix cache; reset it so the prompt prefills in its graph again.)
        with pytest.raises(Exception, match=r"sleep\(level=2\) rewrites weights"):
            llm.sleep(level=2)
        with pytest.raises(Exception, match="reload_weights rewrites weights"):
            llm.collective_rpc("reload_weights")
        assert llm.reset_prefix_cache()
        tokens_after_refusals, credited_after_refusals = mined_generation()
        assert tokens_after_refusals == tokens
        assert credited_after_refusals > 0
    finally:
        llm.llm_engine.engine_core.shutdown()
