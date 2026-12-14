"""One data-parallel rank of an offline DP+EP vLLM engine driven through fixed phases.

Every rank runs the same phases at once, which keeps the DP ranks in lockstep: ``prefill`` fills each rank's 4096-token step budget with prompt
chunks; ``decode`` runs ``DECODE_SEQS`` sequences per rank with MTP drafts, so a
step carries ``DECODE_SEQS * (1 + MTP_TOKENS)`` tokens per rank.
"""

import json
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

MTP_TOKENS = 5
MAX_BATCHED_TOKENS = 4096
# 192 is the decode step (DECODE_SEQS * (1 + MTP_TOKENS)): MTP rounds every FULL
# capture size up to a multiple of 1 + MTP_TOKENS, so without it the step replays
# the 258 graph, whose 516 gathered rows (DP2) exceed the 512-row LPS route and
# leave every target MoE layer unmined at decode.
CAPTURE_SIZES = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, 4096)
PREFILL_SEQS = 2
PREFILL_PROMPT_TOKENS = 3 * MAX_BATCHED_TOKENS
DECODE_SEQS = 32
DECODE_PROMPT_TOKENS = 64
DECODE_OUTPUT_TOKENS = 128
_VOCAB_FLOOR = 1000
_VOCAB_CEIL = 150000
# Per position, the log-probabilities of this many top tokens (greedy ties).
TOP_LOGPROBS = 8


@dataclass(frozen=True)
class RankConfig:
    checkpoint: str
    rank: int
    dp_size: int
    master_port: int
    quantization: str | None
    env: dict[str, str] = field(default_factory=dict)
    worker_extension_cls: str | None = None
    mined: bool = False


def _prompts(rank: int, phase: str, seqs: int, tokens: int) -> list[dict]:
    rng = random.Random(f"{phase}-{rank}")
    return [
        {"prompt_token_ids": [rng.randrange(_VOCAB_FLOOR, _VOCAB_CEIL) for _ in range(tokens)]}
        for _ in range(seqs)
    ]


def _credited_hashes(_worker: object) -> int:
    from vllm_miner.runtime import try_get_async_manager

    manager = try_get_async_manager()
    assert manager is not None
    return manager.credited_hashes


def _run_phase(llm, config: RankConfig, prompts: list[dict], max_tokens: int) -> dict:
    from vllm import SamplingParams

    def credit() -> int:
        if not config.mined:
            return 0
        return sum(llm.collective_rpc(_credited_hashes))

    def layer_credit() -> Counter[str]:
        if config.worker_extension_cls is None:
            return Counter()
        return sum(map(Counter, llm.collective_rpc("pearl_replay_credit")), Counter())

    params = SamplingParams(
        temperature=0, max_tokens=max_tokens, ignore_eos=True, logprobs=TOP_LOGPROBS
    )
    before, layers_before = credit(), layer_credit()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return {
        "prompt_tokens": sum(len(p["prompt_token_ids"]) for p in prompts),
        "output_tokens": sum(len(o.outputs[0].token_ids) for o in outputs),
        "credited_hashes": credit() - before,
        "layer_credit": dict(layer_credit() - layers_before),
        "token_ids": [list(o.outputs[0].token_ids) for o in outputs],
        "top_logprobs": [
            [
                {token: lp.logprob for token, lp in position.items()}
                for position in o.outputs[0].logprobs
            ]
            for o in outputs
        ],
    }


def serve_rank(config: RankConfig, out: str) -> None:
    """Start this rank's engine, run warm-up, prefill and decode, and write the results."""
    os.environ.update(config.env)
    os.environ.update(
        VLLM_DP_RANK=str(config.rank),
        VLLM_DP_RANK_LOCAL=str(config.rank),
        VLLM_DP_SIZE=str(config.dp_size),
        VLLM_DP_MASTER_IP="127.0.0.1",
        VLLM_DP_MASTER_PORT=str(config.master_port),
        VLLM_ALLOW_INSECURE_SERIALIZATION="1",
    )
    from vllm import LLM

    llm = LLM(
        model=config.checkpoint,
        quantization=config.quantization,
        enable_expert_parallel=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": MTP_TOKENS},
        max_model_len=PREFILL_PROMPT_TOKENS + DECODE_OUTPUT_TOKENS,
        max_num_batched_tokens=MAX_BATCHED_TOKENS,
        max_num_seqs=64,
        block_size=64,
        gpu_memory_utilization=0.85,
        # Exercise vLLM's graph-memory profiling before real graph capture.
        enable_extensible_kv_cache=False,
        compilation_config={"cudagraph_capture_sizes": list(CAPTURE_SIZES)},
        worker_extension_cls=config.worker_extension_cls or "",
        seed=0,
    )
    results: dict = {}
    rank = config.rank
    _run_phase(llm, config, _prompts(rank, "warmup", DECODE_SEQS, DECODE_PROMPT_TOKENS), 8)
    results["prefill"] = _run_phase(
        llm, config, _prompts(rank, "prefill", PREFILL_SEQS, PREFILL_PROMPT_TOKENS), 1
    )
    results["decode"] = _run_phase(
        llm,
        config,
        _prompts(rank, "decode", DECODE_SEQS, DECODE_PROMPT_TOKENS),
        DECODE_OUTPUT_TOKENS,
    )
    if config.worker_extension_cls:
        results["proofs"] = [
            p for rank_proofs in llm.collective_rpc("pearl_built_proofs") for p in rank_proofs
        ]
    Path(out).write_text(json.dumps(results))
