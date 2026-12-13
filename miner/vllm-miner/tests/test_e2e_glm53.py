"""End to end: a truncated GLM-5.3 FP8 checkpoint served DP2+EP2 with MTP and CUDA graphs.

The checkpoint keeps decoder layers 0-7 (three dense, five MoE), the MTP layer
and 64 of the 256 routed experts, so each of the two expert-parallel ranks holds
the 32 local experts of one GLM-5.3 EP8 rank. Pearl mines the routed experts of
every MoE layer and the MTP layer and the o_proj of every decoder layer under a
pinned job, as the GLM-5.3 deployment does.

Needs two GPUs and a GLM-5.3 snapshot (at least the shards of layers 0-7 and 78
plus the full ``model.safetensors.index.json``) at ``PEARL_E2E_GLM53_SOURCE``.
"""

import json
import multiprocessing
import os
import socket
from pathlib import Path

import pytest
import torch
from _e2e_serving import DECODE_OUTPUT_TOKENS, DECODE_SEQS, RankConfig, serve_rank
from _glm53_checkpoint import build_truncated_checkpoint

pytestmark = [pytest.mark.integration, pytest.mark.gpu, pytest.mark.moe]

NUM_LAYERS = 8
NUM_EXPERTS = 64
FIRST_MOE_LAYER = 3
MOE_LAYERS = range(FIRST_MOE_LAYER, NUM_LAYERS)
DENSE_MINED_LAYERS = range(NUM_LAYERS)
MTP_LAYER = NUM_LAYERS
EXPERTS = ".mlp.experts"
O_PROJ = ".self_attn.o_proj"
DP_SIZE = 2
SERVE_TIMEOUT_S = 3600
# Greedy tie margin in nats covering bf16 logit ties flipped by different FP8
# GEMM accumulation orders on truncated layers.
GREEDY_TIE_NATS = 0.75
SOURCE_ENV = "PEARL_E2E_GLM53_SOURCE"
MINED_ENV = {
    "MINER_NO_GATEWAY": "true",
    "MINER_PIN_MINING_JOB": "true",
    "PEARL_IGNORED_LAYERS": (
        r"re:^(?!model\.layers\.(?:[3-8]\.mlp\.experts|[0-7]\.self_attn\.o_proj)$).*"
    ),
}


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    source = os.environ.get(SOURCE_ENV)
    if not source:
        pytest.skip(f"{SOURCE_ENV} does not name a GLM-5.3 snapshot")
    if torch.cuda.device_count() < DP_SIZE:
        pytest.skip(f"needs {DP_SIZE} GPUs")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return build_truncated_checkpoint(
        Path(source),
        cache / "pearl-e2e" / f"glm53-{NUM_LAYERS}l-{NUM_EXPERTS}e-mtp",
        NUM_LAYERS,
        NUM_EXPERTS,
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _serve(checkpoint: Path, out_dir: Path, *, mined: bool, always_win: bool = False) -> list:
    """Run every DP rank through the serving phases; one result dict per rank."""
    tests_dir = str(Path(__file__).parent)
    # vLLM's engine and worker processes import the worker extension from here.
    env = {"PYTHONPATH": os.pathsep.join(filter(None, (tests_dir, os.environ.get("PYTHONPATH"))))}
    if mined:
        env |= MINED_ENV
    else:
        # No general plugins: the vllm_miner entry point would install Pearl's runtime hooks.
        env["VLLM_PLUGINS"] = ""
    if always_win:
        env["PEARL_E2E_ALWAYS_WIN"] = "1"
    port = _free_port()
    context = multiprocessing.get_context("spawn")
    outs = [out_dir / f"rank{rank}.json" for rank in range(DP_SIZE)]
    ranks = [
        context.Process(
            target=serve_rank,
            args=(
                RankConfig(
                    checkpoint=str(checkpoint),
                    rank=rank,
                    dp_size=DP_SIZE,
                    master_port=port,
                    quantization="pearl" if mined else None,
                    env=env,
                    worker_extension_cls="_e2e_worker.MiningCounters" if mined else None,
                    mined=mined,
                ),
                str(outs[rank]),
            ),
        )
        for rank in range(DP_SIZE)
    ]
    for process in ranks:
        process.start()
    for process in ranks:
        process.join(SERVE_TIMEOUT_S)
    hung = [rank for rank, process in enumerate(ranks) if process.is_alive()]
    for rank in hung:
        ranks[rank].kill()
    assert not hung, f"ranks {hung} still serving after {SERVE_TIMEOUT_S} s"
    exit_codes = [process.exitcode for process in ranks]
    assert exit_codes == [0] * DP_SIZE, f"rank exit codes {exit_codes}"
    return [json.loads(out.read_text()) for out in outs]


@pytest.fixture(scope="module")
def stock(checkpoint, tmp_path_factory):
    return _serve(checkpoint, tmp_path_factory.mktemp("stock"), mined=False)


@pytest.fixture(scope="module")
def mined(checkpoint, tmp_path_factory):
    return _serve(checkpoint, tmp_path_factory.mktemp("mined"), mined=True)


def _first_divergence(actual: list[int], expected: list[int]) -> int | None:
    return next((i for i, (a, e) in enumerate(zip(actual, expected, strict=True)) if a != e), None)


def test_mined_greedy_decoding_matches_stock_vllm(stock, mined):
    for stock_rank, mined_rank in zip(stock, mined, strict=True):
        for phase in ("prefill", "decode"):
            sequences = zip(
                mined_rank[phase]["token_ids"],
                mined_rank[phase]["top_logprobs"],
                stock_rank[phase]["token_ids"],
                strict=True,
            )
            for actual, logprobs, expected in sequences:
                position = _first_divergence(actual, expected)
                if position is None:
                    continue
                top = logprobs[position]
                stock_logprob = top.get(str(expected[position]), float("-inf"))
                gap = top[str(actual[position])] - stock_logprob
                assert gap <= GREEDY_TIE_NATS, (phase, position, gap)


def _mined_layers(credit: dict[str, int], kind: str) -> set[int]:
    return {int(name.split(".")[2]) for name in credit if name.endswith(kind)}


def test_mining_credits_each_graph_kind(mined):
    for rank in mined:
        prefill = rank["prefill"]["layer_credit"]
        decode = rank["decode"]["layer_credit"]
        # 4096-token prefill steps replay o_proj graphs and 8192-row gathered MoE
        # graphs; the MTP layer clears its 1024-token floor only there.
        assert _mined_layers(prefill, O_PROJ) == set(DENSE_MINED_LAYERS)
        assert _mined_layers(prefill, EXPERTS) == {*MOE_LAYERS, MTP_LAYER}
        # The decode phase's one prompt step gathers 4096 rows, between the decode
        # cap (512) and the prefill-rows floor (8192), so its routed experts are
        # credited by the 384-row decode steps alone.
        assert set(MOE_LAYERS) <= _mined_layers(decode, EXPERTS)
        assert set(MOE_LAYERS) <= _mined_layers(decode, EXPERTS + ".w2")
        assert rank["decode"]["output_tokens"] == DECODE_SEQS * DECODE_OUTPUT_TOKENS


def test_always_win_hits_build_proofs_that_verify(checkpoint, tmp_path_factory):
    from pearl_mining import (
        CERT_VERSION_PLAIN_FP8,
        IncompleteBlockHeader,
        PlainProofV4,
        verify_plain_proof_for_cert_version,
    )

    ranks = _serve(checkpoint, tmp_path_factory.mktemp("always_win"), mined=True, always_win=True)
    proofs = [proof for rank in ranks for proof in rank["proofs"]]

    # A forked worker can inherit the native verifier's initialized Rayon pool
    # without its threads. Verify the wire proofs in the test process.
    rejected = []
    accepted_kinds = set()
    policy_filtered = []
    for entry in proofs:
        if entry.get("proof") is None:
            rejected.append(entry["message"])
            continue
        header = IncompleteBlockHeader.from_bytes(bytes.fromhex(entry["header"]))
        proof = PlainProofV4.from_base64(entry["proof"])
        accepted, message = verify_plain_proof_for_cert_version(
            CERT_VERSION_PLAIN_FP8, header, proof
        )
        if accepted:
            accepted_kinds.add(entry["kind"])
        elif message == "The jackpot is not admissible":
            # The always-win target changes the lottery difficulty. The
            # independent policy still filters structurally valid candidates.
            policy_filtered.append(entry["kind"])
        else:
            rejected.append(f"{entry['kind']}: {message}")
    assert not rejected, rejected
    assert accepted_kinds == {"moe", "dense"}, (accepted_kinds, policy_filtered)
    # Under the pinned job B is prepared once at load; every opening regenerates its rows.
    assert all(proof["regenerated_b"] for proof in proofs)
    assert all(proof["routed_tokens"] > 0 for proof in proofs if proof["kind"] == "moe")
    assert all(proof["a_leaf"] in (512, 1024) for proof in proofs)
