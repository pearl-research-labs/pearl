"""Mined-linear runtime on Blackwell: load-time encoding, per-job B preparation
parity, launch accounting, winner round-trip, and staleness.

Intentionally no hardware skip guards: this suite runs only on the B200 job.
"""

import hashlib
import json
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import pytest
import torch
from _mining_jobs import always_win_job, mining_job
from miner_base.commitment import commit_planes
from miner_base.prequant import PrequantMatrix
from miner_base.protocol import noise_seed_b
from pearl_gateway.comm.dataclasses import MiningJob
from pearl_gemm import pack_noise_factor
from pearl_mining import IncompleteBlockHeader as BlockHeader
from vllm_miner import settings as settings_module
from vllm_miner.b_side.prepare import prepare_layer
from vllm_miner.layer_state import (
    create_layer_state,
    lookup_state,
    register_state,
    supports_layer_shape,
    unregister_state,
)
from vllm_miner.mining.lottery import (
    RANK,
    commitment_keys_for,
    effective_work_per_matmul,
    mining_configuration,
    threshold_bytes_for,
)
from vllm_miner.settings import RuntimeSettings

pytestmark = pytest.mark.gpu

_N, _K = 256, 2048
_TALL_K = 16384  # GLM-5.2 o_proj: high k

# Both mineable shapes commit the preferred 4x64 tile (4x128 is now only the
# n-omitted back-compat commitment, never used by the runtime). The o_proj entry
# carries the real GLM-5.2 shape -- (6144, 16384) -- so it exercises the true
# wide-n allocation/indexing path plus the high-k B-build/kernel path. ``(name, n, k)``; used to parametrize
# the shared shape checks below.
_MINED_SHAPES = {
    "low_k": ("test.mined.layer", _N, _K),
    "o_proj_high_k": ("test.mined.o_proj", 6144, _TALL_K),
}
_MINED_SHAPE_PARAMS = list(_MINED_SHAPES.values())
_MINED_SHAPE_IDS = list(_MINED_SHAPES)


def _wait_for_polled_job(async_manager, monkeypatch, job: MiningJob, *, no_gateway: bool) -> None:
    async_manager._conf = async_manager._conf.model_copy(update={"no_gateway": no_gateway})
    assert async_manager._client is not None
    published = threading.Event()

    def mark_published() -> None:
        if async_manager.get_mining_job() == job:
            published.set()

    async_manager.register_mining_job_changed_callback(mark_published)
    monkeypatch.setattr(async_manager._client, "get_mining_info", lambda: job)
    assert published.wait(timeout=5), "patched gateway job was not published"
    assert async_manager.get_mining_job() == job


@pytest.fixture
def mined_settings(monkeypatch):
    settings = RuntimeSettings()
    monkeypatch.setattr(settings_module, "_settings", settings)
    return settings


@pytest.fixture
def layer_state(request, mined_settings):
    # Unparametrized users get the low-k default shape (256 x 2048); the shared
    # shape checks parametrize this indirectly with ``_MINED_SHAPE_PARAMS``.
    name, n, k = getattr(request, "param", _MINED_SHAPES["low_k"])
    torch.manual_seed(3)
    state = create_layer_state(name, (torch.randn(n, k, dtype=torch.bfloat16) * 1.5).cuda())
    register_state(state)
    yield state
    unregister_state(state)
    from vllm_miner.mining import pipeline

    pipeline._HIT_SIGNALS.pop(state.weight.device.index or 0, None)


def _cpu_pq(state) -> PrequantMatrix:
    return PrequantMatrix(state.weight_cpu, state.weight_scale_cpu)


# SHA-256 digests of the protocol's job-constant B operands for the
# ``layer_state`` weights, recorded from the former bit-exact CPU reference
# implementation (B' from the verifier's own quantizer). Each shape
# also stores ``peel_tol``, the mid peel half's bound against its fp64-exact
# product.
_B_DIGESTS = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "b_preparation_digests.json").read_text()
)


def _digest(t: torch.Tensor) -> str:
    """SHA-256 of ``t``'s values: FP8 as raw bytes, other floats as float32
    with ``-0.0`` folded into ``+0.0``."""
    t = t.detach().cpu().contiguous()
    data = t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t.float() + 0.0
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


# --------------------------------------------------------------------------- #
# state / load-time encoding
# --------------------------------------------------------------------------- #


def test_create_layer_state_encodes_reference_planes(layer_state):
    torch.manual_seed(3)
    source = torch.randn(_N, _K, dtype=torch.bfloat16) * 1.5
    reference = PrequantMatrix.encode(source)

    # GPU encoding must be bit-identical to the CPU consensus encoder.
    assert torch.equal(layer_state.weight.cpu(), reference.int_values)
    assert torch.equal(layer_state.weight_scale.cpu(), reference.scales)
    # Host copies mirror the committed planes exactly.
    assert torch.equal(layer_state.weight_cpu, reference.int_values)
    assert torch.equal(layer_state.weight_scale_cpu, reference.scales)
    assert layer_state.mineable
    assert layer_state.buffers is not None
    assert lookup_state(layer_state.weight) is layer_state


def test_create_layer_state_validates_input(mined_settings):
    with pytest.raises(ValueError, match="bfloat16"):
        create_layer_state("bad.dtype", torch.zeros(64, 512, dtype=torch.int8, device="cuda"))
    with pytest.raises(ValueError, match="unsupported"):
        create_layer_state("bad.shape", torch.zeros(60, 1032, dtype=torch.bfloat16, device="cuda"))
    assert supports_layer_shape(256, 1024)
    assert not supports_layer_shape(255, 1024)
    assert not supports_layer_shape(256, 1000)


def test_fp8_fallback_matches_opened_planes(layer_state):
    from vllm_miner.layer_state import fp8_fallback_gemm

    torch.manual_seed(5)
    x = torch.randn(8, _K, dtype=torch.bfloat16, device="cuda")
    out = fp8_fallback_gemm(x, layer_state.w_fp8, layer_state.w_fp8_scale, None, torch.bfloat16)
    opened = _cpu_pq(layer_state).open().to(torch.float32)
    expected = x.cpu().to(torch.float32) @ opened.T
    err = out.cpu().to(torch.float32) - expected
    # e4m3 keeps 3 mantissa bits (~2^-4 relative step); two independently
    # quantized operands leave every product term with ~4% relative error that
    # is independent across K, so the output's relative Frobenius error stays
    # at that level rather than averaging away.
    rel = (err.norm() / expected.norm().clamp_min(1e-30)).item()
    assert rel < 5e-2
    # A norm bound can hide one corrupted element: each element's error is the
    # same ~4%-of-output-RMS quantization noise, so cap its max at ~6 sigma.
    assert err.abs().max().item() < 0.25 * expected.square().mean().sqrt().item()


# --------------------------------------------------------------------------- #
# per-job B preparation
# --------------------------------------------------------------------------- #


def _assert_protocol_b_side(buffers, n: int, k: int, *, uploads_only: bool = False) -> None:
    # Uploaded operands equal the protocol's B side. Both F bases are keyed by
    # seedB, so the whole B side -- the complete peel included -- is a job
    # constant fixed by seedB alone. A CPU-prepared B uploads only what serving
    # and mining read (``uploads_only``): F_A as packed in F1_HL, not E_B or the
    # row scales, so the peel's matmul half is not rechecked from them.
    expected = _B_DIGESTS[f"{n}x{k}"]
    if uploads_only:
        f1 = buffers.f1_hl.cpu()[:, :RANK].t().contiguous().view(torch.float8_e4m3fn)
        assert _digest(f1) == expected["f1"], "F_A"
        assert torch.equal(buffers.f1_hl.cpu(), pack_noise_factor(f1))
        assert _digest(buffers.f2) == expected["f2"], "F_B"
        assert _digest(buffers.b_prime) == expected["b_prime"], "B'"
        assert _digest(buffers.b_peel.cpu()[:, RANK:]) == expected["peel_beta_e"]
        return
    assert _digest(buffers.f1) == expected["f1"], "F_A"
    assert _digest(buffers.f2) == expected["f2"], "F_B"
    assert _digest(buffers.e2) == expected["e2"], "E_B"
    assert _digest(buffers.alpha_b) == expected["alpha_b"], "alpha_b"
    assert _digest(buffers.beta_b) == expected["beta_b"], "beta_b"
    assert _digest(buffers.b_prime) == expected["b_prime"], "B'"
    assert torch.equal(buffers.f1_hl.cpu(), pack_noise_factor(buffers.f1.cpu()))
    b_peel = buffers.b_peel.cpu()
    # The element-wise second half (-(beta_b (.) E_B)) is bit-exact; the mid
    # half is the peel matmul, which the fused kernel's epilogue reassociates,
    # so it is held to tolerance against the fp64-exact product of the
    # (pinned) operands.
    assert _digest(b_peel[:, RANK:]) == expected["peel_beta_e"], "-(beta_b (.) E_B)"
    f1_64, f2_64 = buffers.f1.cpu().double(), buffers.f2.cpu().double()
    beta_64 = buffers.beta_b.cpu().double().reshape(-1, 1)
    diff_64 = beta_64 * (buffers.e2.cpu().double() @ f2_64) - buffers.b_prime.cpu().double()
    mid_64 = diff_64 @ f1_64.t()
    mid_relative_error = (
        (b_peel[:, :RANK].double() - mid_64).norm() / mid_64.norm().clamp_min(1e-30)
    ).item()
    assert mid_relative_error < expected["peel_tol"], mid_relative_error


@pytest.mark.parametrize("layer_state", _MINED_SHAPE_PARAMS, ids=_MINED_SHAPE_IDS, indirect=True)
def test_prepare_layer_matches_pinned_commitment_chain(layer_state):
    """Load-time commitment + B preparation parity against the protocol's
    operands, for both the low-k shape and the high-k o_proj shape (k=16384). Both commit the preferred 4x64 tile, which is bound into
    ``pB`` and so into noise seedB -- so the expected seed must pass the layer's
    ``n``."""
    n, k = layer_state.n, layer_state.k
    job = mining_job()
    ctx = prepare_layer(layer_state, job)

    key_a, key_b = commitment_keys_for(job)
    weight_pq = _cpu_pq(layer_state)
    device = layer_state.committed_device
    config = mining_configuration(k, n, device=device)
    comm_b = commit_planes(weight_pq.planes(), key_b, config.b_hash_id)
    # The committed tile (4x64) is bound into pB, hence into seedB.
    expected_seed_b = noise_seed_b(comm_b.digest, key_b, config.p_b(n))
    assert (ctx.key_a, ctx.key_b) == (key_a, key_b)
    assert ctx.seed_b == expected_seed_b
    assert expected_seed_b != noise_seed_b(
        comm_b.digest, key_b, mining_configuration(k, device=device).p_b(n)
    )

    # Every mineable shape here commits the preferred 4x64 tile.
    assert (config.tile_rows, config.tile_cols) == (4, 64)
    assert config.common_dim == k
    assert config.device is device
    # Cert-v4 can only open the native 1024-byte leaf.
    assert config.chunk_size == 1024
    assert config.a_chunk_size == 1024

    buffers = layer_state.buffers
    assert bytes(buffers.key_a_dev.cpu().numpy()) == key_a
    assert bytes(buffers.key_b_dev.cpu().numpy()) == key_b
    assert bytes(buffers.seed_b_dev.cpu().numpy()) == expected_seed_b
    assert bytes(buffers.threshold_dev.cpu().numpy()) == threshold_bytes_for(
        job, k, n, device=device
    )

    _assert_protocol_b_side(buffers, n, k)
    prebuilt = ctx.b_proof.prebuilt_commitment()
    assert prebuilt.key == key_b
    assert prebuilt.commitment.digest == comm_b.digest

    assert layer_state.job_ctx is ctx


def test_prepare_dispatches_gpu_b_chain(layer_state, monkeypatch):
    """Production B preparation runs the GPU chain, in order."""
    import pearl_gemm

    calls: list[str] = []

    def observed(name, implementation):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return implementation(*args, **kwargs)

        return wrapper

    for kernel_name in ("tensor_hash_plus_stats_b", "noise_lines", "noisy_quant_b"):
        monkeypatch.setattr(
            pearl_gemm,
            kernel_name,
            observed(kernel_name, getattr(pearl_gemm, kernel_name)),
        )

    ctx = prepare_layer(layer_state, mining_job())
    torch.cuda.synchronize()

    assert ctx is not None
    # Both F bases are keyed by seedB, so B preparation draws F_A and F_B.
    assert calls == [
        "tensor_hash_plus_stats_b",
        "noise_lines",
        "noise_lines",
        "noisy_quant_b",
    ]


def test_prepare_fails_closed_on_gpu_b_failure(layer_state, monkeypatch):
    """A failed GPU B stage must leave the layer unpublished and propagate."""
    import pearl_gemm

    noise_launches = 0

    def fail_after_partial_gpu_chain(*args, **kwargs):
        nonlocal noise_launches
        noise_launches += 1
        raise RuntimeError("synthetic GPU B-preparation failure")

    monkeypatch.setattr(pearl_gemm, "noise_lines", fail_after_partial_gpu_chain)

    with pytest.raises(RuntimeError, match="synthetic GPU B-preparation failure"):
        prepare_layer(layer_state, mining_job())

    assert noise_launches == 1
    assert layer_state.job_ctx is None


def test_prepare_republishes_on_new_job(layer_state):
    first = prepare_layer(layer_state, mining_job())
    second = prepare_layer(layer_state, mining_job(target=7))
    assert (second.key_a, second.key_b) == (first.key_a, first.key_b)  # same header, same keys
    assert second.seed_b == first.seed_b
    assert bytes(layer_state.buffers.threshold_dev.cpu().numpy()) == threshold_bytes_for(
        mining_job(target=7), _K, _N, device=layer_state.committed_device
    )
    assert layer_state.job_ctx is second


def test_wake_tracks_the_registered_states_cuda_storage(layer_state):
    """vLLM wake-up's moved-storage check reads every CUDA tensor of a registered
    state and its buffers, and none of its host planes."""
    from vllm_miner.plugin.runtime import _state_pointers

    prepare_layer(layer_state, mining_job())
    pointers = {
        name: ptr for (lid, name), ptr in _state_pointers().items() if lid == layer_state.layer_id
    }
    assert pointers["buffers.b_prime"] == layer_state.buffers.b_prime.data_ptr()
    assert "weight_cpu" not in pointers


# --------------------------------------------------------------------------- #
# pipeline accounting and winners
# --------------------------------------------------------------------------- #


def test_failed_warmup_quiesces_before_publishing_failure(
    layer_state, graph_mode, async_manager, monkeypatch
):
    import vllm_miner.mining.pipeline as pipeline
    from vllm_miner.mining import graphs

    job = mining_job()
    _wait_for_polled_job(async_manager, monkeypatch, job, no_gateway=True)
    prepare_layer(layer_state, job)
    launch_stages = pipeline._launch_stages

    class QuiescenceCheckingSet(set):
        def add(self, item):
            assert torch.cuda.current_stream().query()
            super().add(item)

    def fail_after_real_launch(*args, **kwargs):
        launch_stages(*args, **kwargs)
        torch.cuda._sleep(200_000_000)
        raise RuntimeError("synthetic post-enqueue warmup failure")

    failed = QuiescenceCheckingSet()
    monkeypatch.setattr(pipeline, "_ready_variants", set())
    monkeypatch.setattr(pipeline, "_failed_variants", failed)
    monkeypatch.setattr(pipeline, "_launch_stages", fail_after_real_launch)

    assert not pipeline.warmup_layer_variants(layer_state)
    assert (graphs.mined_buckets("dense")[0], _N, _K, 0, 0) in failed


def test_linear_op_falls_back_without_job(layer_state, async_manager):
    from vllm_miner.mining import linear_op  # noqa: F401

    x = torch.randn(4, _K, dtype=torch.bfloat16, device="cuda")
    out = torch.ops.pearl.apply_linear(x, layer_state.weight, None)
    torch.cuda.synchronize()
    assert out.shape == (4, _N)  # no job: FP8 fallback served


def test_eager_forward_serves_unmined_with_a_live_job(layer_state, async_manager, monkeypatch):
    """Without CUDA graphs (``--enforce-eager``) a forward never mines, even at a dense
    mining size with a live job and a prepared layer: it serves the FP8 fallback and
    credits nothing."""
    from vllm_miner.layer_state import fp8_fallback_gemm
    from vllm_miner.mining import (
        graphs,
        linear_op,  # noqa: F401
    )

    assert not graphs.enabled()
    job = mining_job()
    _wait_for_polled_job(async_manager, monkeypatch, job, no_gateway=True)
    prepare_layer(layer_state, job)
    before = async_manager._inner_hash_counter
    m_tokens = graphs.mined_buckets("dense")[0]
    x = torch.randn(m_tokens, _K, dtype=torch.bfloat16, device="cuda")
    out = torch.ops.pearl.apply_linear(x, layer_state.weight, None)
    expected = fp8_fallback_gemm(
        x, layer_state.w_fp8, layer_state.w_fp8_scale, None, torch.bfloat16
    )
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
    assert async_manager._inner_hash_counter == before


# --------------------------------------------------------------------------- #
# MoE: the grouped mining GEMM over a stacked expert weight
# --------------------------------------------------------------------------- #

_EXPERTS, _TOP_K, _N_E = 4, 2, 256


@pytest.fixture
def moe_layer_state(mined_settings):
    torch.manual_seed(5)
    weight = (torch.randn(_EXPERTS * _N_E, _K, dtype=torch.bfloat16) * 1.5).cuda()
    state = create_layer_state(
        "test.mined.experts",
        weight,
        experts=_EXPERTS,
        top_k=_TOP_K,
        serve_from_published_weights=True,
    )
    register_state(state)
    yield state
    unregister_state(state)
    from vllm_miner.mining import pipeline

    pipeline._HIT_SIGNALS.pop(state.weight.device.index or 0, None)


def _moe_topk_ids(m_tokens: int) -> torch.Tensor:
    torch.manual_seed(7)
    return torch.stack([torch.randperm(_EXPERTS, device="cuda")[:_TOP_K] for _ in range(m_tokens)])


def test_moe_layers_mine_only_where_the_grouped_kernel_exists(monkeypatch):
    """An expert layer with a lottery tile the dense kernels accept mines only
    where ``grouped_mixed_gemm`` exists (SM90, SM100, SM120), and only when its
    ``n_e`` sits on the 128-column MoE lottery lattice."""
    from pearl_gemm import supports_grouped_mixed_gemm
    from vllm_miner.layer_state import can_mine_layer
    from vllm_miner.mining.lottery import MOE_LOTTERY_N

    device = torch.device("cuda")
    experts, n_e, k = 8, MOE_LOTTERY_N, 2048
    assert can_mine_layer(experts * n_e, k, device, experts) is supports_grouped_mixed_gemm(device)
    assert can_mine_layer(n_e, k, device)
    # 64 columns per expert commit a dense 4x64 tile but straddle the lattice.
    assert can_mine_layer(experts * 64, k, device)
    assert not can_mine_layer(experts * 64, k, device, experts)

    for major in (9, 10, 12):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None, m=major: (m, 0))
        assert can_mine_layer(experts * n_e, k, device, experts)

    assert supports_grouped_mixed_gemm((8, 9)) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    assert not can_mine_layer(experts * n_e, k, device, experts)


def test_moe_layer_state_commits_the_stacked_weight_without_dense_fallback(moe_layer_state):
    state = moe_layer_state
    assert (state.n, state.experts, state.top_k, state.lottery_n) == (
        _EXPERTS * _N_E,
        _EXPERTS,
        _TOP_K,
        _N_E,
    )
    assert state.w_fp8 is None and state.w_fp8_scale is None
    ctx = prepare_layer(state, mining_job())
    assert ctx.config.experts == _EXPERTS
    assert ctx.config.p_b(state.n)[-2:] == _EXPERTS.to_bytes(2, "little")
    assert bytes(state.buffers.threshold_dev.cpu().numpy()) == threshold_bytes_for(
        mining_job(), _K, _N_E, device=state.committed_device
    )


def test_moe_routing_commitments_match_the_host_tree(moe_layer_state):
    """``HR || HO`` computed on the device equal the CPU routing-tree root and
    offsets hash the proof opens."""
    from miner_base.commitment import commit_routing, hash_offsets
    from miner_base.protocol import HashId
    from vllm_miner.moe.routing import route_tokens

    key = torch.arange(32, dtype=torch.uint8, device="cuda")
    for m_tokens in (48, 700):
        topk_ids = _moe_topk_ids(m_tokens)
        routing = route_tokens(topk_ids, _EXPERTS, key)
        torch.cuda.synchronize()
        key_bytes = bytes(key.cpu().tolist())
        hr = bytes(
            commit_routing(routing.tokens.tolist(), key_bytes, HashId.BLAKE3_CHUNK_1024).root
        )
        ho = hash_offsets(routing.m_indptr[1:].tolist(), key_bytes, HashId.BLAKE3_CHUNK_1024)
        assert bytes(routing.commitments.cpu().tolist()) == hr + ho


@pytest.fixture
def graph_mode(monkeypatch):
    from vllm_miner.mining import graphs

    monkeypatch.setattr(graphs, "_captures_graphs", True)
    graphs.reset()
    yield
    graphs.reset()


@pytest.fixture
def unmined_state(mined_settings, graph_mode, async_manager, monkeypatch):
    """A dense layer that serves unmined forwards from its published B'."""
    name, n, k = _MINED_SHAPES["low_k"]
    torch.manual_seed(5)
    state = create_layer_state(
        name,
        (torch.randn(n, k, dtype=torch.bfloat16) * 1.5).cuda(),
        serve_from_published_weights=True,
    )
    register_state(state)
    job = mining_job()
    _wait_for_polled_job(async_manager, monkeypatch, job, no_gateway=True)
    prepare_layer(state, job)
    yield state
    unregister_state(state)
    from vllm_miner.mining import pipeline

    pipeline._HIT_SIGNALS.pop(state.weight.device.index or 0, None)


@pytest.mark.parametrize("m_tokens", [1, 8, 64, 256, 512, 1024])
def test_unmined_gemm_matches_stock_fp8(unmined_state, m_tokens):
    """Serving from B' lands in the stock per-token FP8 GEMM's error class."""
    from vllm_miner.layer_state import build_fp8_fallback, fp8_fallback_gemm
    from vllm_miner.serving import unmined_dense_forward

    state = unmined_state
    assert state.w_fp8 is None and state.b_prime_published
    torch.manual_seed(m_tokens)
    x = torch.randn(m_tokens, state.k, dtype=torch.bfloat16, device="cuda")
    bias = torch.randn(state.n, dtype=torch.bfloat16, device="cuda")
    w_fp8, w_scale = build_fp8_fallback(state.weight, state.weight_scale)
    stock = fp8_fallback_gemm(x, w_fp8, w_scale, bias, torch.bfloat16).float()
    exact = x.float() @ _opened_weight(state).T + bias.float()
    out = unmined_dense_forward(state, x, bias).float()

    assert out.shape == (m_tokens, state.n)
    stock_err = (stock - exact).norm() / exact.norm()
    unmined_err = (out - exact).norm() / exact.norm()
    assert unmined_err < 2 * stock_err + 2e-3, (unmined_err, stock_err)


def _opened_weight(state) -> torch.Tensor:
    from vllm_miner.act_quant import open_rows

    return open_rows(state.weight, state.weight_scale)


def test_unmined_gemm_replays_bit_identically_in_a_graph(unmined_state):
    from vllm_miner.mining import pipeline
    from vllm_miner.serving import unmined_dense_forward

    state = unmined_state
    x = torch.randn(48, state.k, dtype=torch.bfloat16, device="cuda")
    eager = unmined_dense_forward(state, x, None).clone()
    # The eager launch compiled bucket 64; mark it warm so the capture admits it.
    pipeline._ready_fallbacks.add((64, state.n, state.k))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = unmined_dense_forward(state, x, None)
    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)


def test_unmined_gemm_refuses_an_uncompiled_bucket_in_a_capture(unmined_state):
    from vllm_miner.serving import unmined_dense_forward

    state = unmined_state
    x = torch.randn(3000, state.k, dtype=torch.bfloat16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="not compiled before capture"),
        torch.cuda.graph(graph),
    ):
        unmined_dense_forward(state, x, None)


def test_a_captured_mined_launch_credits_its_replays_and_its_hit_verifies(
    layer_state, graph_mode, async_manager, monkeypatch
):
    """A dense launch recorded inside the capture window replays the mined
    pipeline: each replay credits the launch under the live job, and an
    always-win replay's hit, consumed by the step completion, opens into a
    proof the verifier accepts (committed at the per-launch A leaf)."""
    from miner_base.block_submission import submit_opened_block
    from pearl_mining import (
        CERT_VERSION_PLAIN_FP8,
        IncompleteBlockHeader,
        verify_plain_proof_for_cert_version,
    )
    from vllm_miner.mining import graphs, linear_op, pipeline

    state = layer_state
    submitted = []
    done = threading.Event()

    class RecordingClient:
        def submit_plain_proof(self, proof, _job):
            submitted.append(proof)

    def submit_block(opening, submitted_job):
        try:
            return submit_opened_block(opening, submitted_job, RecordingClient()) is not None
        finally:
            done.set()

    monkeypatch.setattr(async_manager, "_submit_block", submit_block)
    job = always_win_job()
    _wait_for_polled_job(async_manager, monkeypatch, job, no_gateway=False)
    prepare_layer(state, job)
    assert pipeline.warmup_layer_variants(state)

    m_tokens = 3000  # pads to the 3072 bucket
    torch.manual_seed(13)
    x = torch.randn(m_tokens, state.k, dtype=torch.bfloat16, device="cuda")
    # Not in a window: the capture records the unmined path.
    with torch.cuda.graph(torch.cuda.CUDAGraph()):
        assert linear_op._try_mine(state, x, None) is None

    graph = torch.cuda.CUDAGraph()
    with graphs.capture_window():
        start = graphs.begin_capture_manifest()
        with torch.cuda.graph(graph):
            out = linear_op._try_mine(state, x, None)
        manifest = graphs.capture_manifest_since(start)
    assert out is not None and out.shape == (m_tokens, state.n)
    credit = effective_work_per_matmul(3072, state.n, state.k, device=state.committed_device)
    assert manifest == ((state.layer_id, credit),)

    graph.replay()
    torch.cuda.synchronize()
    exact = x.float() @ _opened_weight(state).T
    assert ((out.float() - exact).norm() / exact.norm()) < 5e-2
    assert pipeline.replay_manifest_credit(manifest, job) == credit
    assert pipeline.replay_manifest_credit(manifest, mining_job()) == 0

    graphs.add_replay_credit(credit, job)
    graphs.note_mined_replays()
    pipeline.replay_step_completion(state.weight.device)
    assert done.wait(timeout=60), "no winner reached submission for the always-win replay"

    (proof,) = submitted
    header = IncompleteBlockHeader.from_bytes(job.incomplete_header_bytes)
    accepted, message = verify_plain_proof_for_cert_version(CERT_VERSION_PLAIN_FP8, header, proof)
    assert accepted, message


# --------------------------------------------------------------------------- #
# MINER_PIN_MINING_JOB: load-time CPU B, evicted planes, regenerated proofs
# --------------------------------------------------------------------------- #


def test_cpu_b_helper_slot_carries_every_upload(layer_state):
    """The CPU B helper process packs every upload of a prepared B into its pinned result
    slot; the slot views equal an in-process preparation bit for bit."""
    from vllm_miner.b_side.cpu_compute import prepare_b_cpu
    from vllm_miner.b_side.cpu_service import ProcessPreparer
    from vllm_miner.mining.lottery import JOB_B_UPLOADS

    job = mining_job()
    device = layer_state.committed_device
    expected, _ = prepare_b_cpu(
        layer_state.weight_cpu, layer_state.weight_scale_cpu, job, device=device
    )
    preparer = ProcessPreparer([layer_state], threads=4)
    try:
        prepared = preparer.prepare(0, job, device, lambda: False)
        assert prepared is not None
        for name in JOB_B_UPLOADS:
            got, want = getattr(prepared, name), getattr(expected, name).contiguous()
            assert got.dtype == want.dtype and got.shape == want.shape, name
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), name
        assert prepared.seed_b == expected.seed_b
        # The per-job path keeps host planes: no retained values are computed.
        assert prepared.retained is None and prepared.b_proof.retained is None
    finally:
        preparer.close()


def test_cpu_b_service_publishes_a_staged_b_equal_to_the_helpers(layer_state):
    """The service uploads the helper's result into its device staging off the serving
    path; the layer's preparation then copies it into the steady buffers device to device,
    bit for bit the in-process preparation, without the GPU chain."""
    from types import SimpleNamespace

    from vllm_miner.b_side import prepare
    from vllm_miner.b_side.cpu_compute import prepare_b_cpu
    from vllm_miner.b_side.cpu_service import CpuBService
    from vllm_miner.mining.lottery import JOB_B_UPLOADS

    job = mining_job()
    expected, _ = prepare_b_cpu(
        layer_state.weight_cpu,
        layer_state.weight_scale_cpu,
        job,
        device=layer_state.committed_device,
    )
    manager = SimpleNamespace(
        get_mining_job=lambda: job, register_mining_job_changed_callback=lambda callback: None
    )
    service = CpuBService([layer_state], manager, threads=4)
    try:
        deadline = time.monotonic() + 120
        while not service.waiting(layer_state):
            assert time.monotonic() < deadline, "the service never offered the layer's B"
            time.sleep(0.01)
        taken = service.take(layer_state, job, None)
        assert taken is not None
        assert all(getattr(taken.prepared, name).is_cuda for name in JOB_B_UPLOADS)
        threshold = torch.zeros(32, dtype=torch.uint8)
        ctx = prepare._publish_cpu_prepared(layer_state, job, taken.prepared, threshold, taken)
        assert ctx is not None and layer_state.job_ctx is ctx
        assert ctx.seed_b == expected.seed_b
        for name in JOB_B_UPLOADS:
            got, want = getattr(layer_state.buffers, name), getattr(expected, name).contiguous()
            assert torch.equal(got.cpu().view(torch.uint8), want.view(torch.uint8)), name
        # Published: the staging is free again and nothing is on offer.
        assert service._staged is None and not service.any_waiting()
    finally:
        service.close()


def test_load_time_cpu_b_publishes_the_protocol_b_and_a_regenerated_win_verifies(
    mined_settings, graph_mode, async_manager, monkeypatch
):
    """CPU B prepares the pinned job's B at load into the layer's buffers (the pinned
    protocol digests) and the GPU planes are evicted; an always-win captured launch still
    mines, and its proof regenerates only the opened B subtrees from the plane source and
    verifies."""
    from miner_base.block_submission import submit_opened_block
    from pearl_mining import CERT_VERSION_PLAIN_FP8, verify_plain_proof_for_cert_version
    from vllm_miner.b_side.cpu_service import finish_load_time_preparation
    from vllm_miner.b_side.prepare import publish_at_load
    from vllm_miner.mining import graphs, linear_op, pipeline

    pinned = settings_module.miner_settings().model_copy(update={"pin_mining_job": True})
    monkeypatch.setattr(settings_module, "_miner_settings", pinned)
    torch.manual_seed(3)  # the ``layer_state`` weight, so the pinned B digests apply
    weight = torch.randn(_N, _K, dtype=torch.bfloat16) * 1.5
    reads: list[slice] = []

    def checkpoint_rows(rows: slice) -> torch.Tensor:
        reads.append(rows)
        return weight[rows]

    state = create_layer_state("test.pinned.layer", weight.cuda(), plane_source=checkpoint_rows)
    register_state(state)
    submitted = []
    done = threading.Event()

    class RecordingClient:
        def submit_plain_proof(self, proof, _job):
            submitted.append(proof)

    def submit_block(opening, submitted_job):
        try:
            submitted.append(opening)
            return submit_opened_block(opening, submitted_job, RecordingClient()) is not None
        finally:
            done.set()

    try:
        assert state.weight_cpu is None
        job = always_win_job()
        try:
            ctx = publish_at_load(state, job)
        finally:
            finish_load_time_preparation()
        assert ctx is not None and state.job_ctx is ctx
        assert not state.planes_resident
        _assert_protocol_b_side(state.buffers, _N, _K, uploads_only=True)
        assert ctx.b_proof.codes is None and ctx.b_proof.retained is not None

        monkeypatch.setattr(async_manager, "_submit_block", submit_block)
        _wait_for_polled_job(async_manager, monkeypatch, job, no_gateway=False)
        assert pipeline.warmup_layer_variants(state)
        reads.clear()
        torch.manual_seed(13)
        x = torch.randn(graphs.mined_buckets("dense")[0], _K, dtype=torch.bfloat16)
        x = x.cuda()
        graph = torch.cuda.CUDAGraph()
        with graphs.capture_window(), torch.cuda.graph(graph):
            assert linear_op._try_mine(state, x, None) is not None
        graph.replay()
        torch.cuda.synchronize()
        graphs.note_mined_replays()
        pipeline.replay_step_completion(state.weight.device)
        assert done.wait(timeout=60), "no winner reached submission for the always-win replay"
    finally:
        unregister_state(state)
        pipeline._HIT_SIGNALS.pop(state.weight.device.index or 0, None)

    opening, proof = submitted
    assert opening.b_codes is None and opening.b_regenerated is not None
    assert reads and all(r.stop - r.start <= _N for r in reads)
    header = BlockHeader.from_bytes(job.incomplete_header_bytes)
    accepted, message = verify_plain_proof_for_cert_version(CERT_VERSION_PLAIN_FP8, header, proof)
    assert accepted, message


def test_a_gpu_prepared_b_without_host_planes_retains_its_subtrees_at_publication(
    mined_settings,
):
    """A layer without host planes whose B the GPU prepares (load-time CPU B did not publish)
    retains its subtree values when the B is published, off the publishing (serving) thread:
    opening it regenerates nothing, so a win never re-encodes or hashes a whole plane on the
    proof path."""
    torch.manual_seed(3)
    weight = torch.randn(_N, _K, dtype=torch.bfloat16) * 1.5
    reads: list[slice] = []

    def checkpoint_rows(rows: slice) -> torch.Tensor:
        reads.append(rows)
        return weight[rows]

    state = create_layer_state("test.fallback.layer", weight.cuda(), plane_source=checkpoint_rows)
    assert state.weight_cpu is None
    reads.clear()
    ctx = prepare_layer(state, mining_job())
    assert ctx is not None and ctx.b_proof.codes is None
    assert isinstance(ctx.b_proof.retained, Future)
    opening = ctx.b_proof.opening()
    assert reads == []
    expected = commit_planes(
        [state.weight.cpu(), state.weight_scale.cpu()], ctx.key_b, ctx.b_proof.commit_leaf
    )
    assert opening.regenerated.commitment.digest == expected.digest
