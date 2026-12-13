"""``PearlFp8MoEMethod``: scope, local ids, the group's release vote, and the unmined B' serve
of real gate/up and B2' states (GPU) against the opened weights' MoE."""

from types import SimpleNamespace

import pytest
import torch
from test_moe_method_scope import _moe_config, _parallel

_PREFIX = "model.layers.3.mlp.experts"


def new_method(**overrides):
    """A ``PearlFp8MoEMethod`` with the fields its host-side paths read (its constructor
    needs a device and a loaded delegate)."""
    from vllm_miner.fp8_moe import PearlFp8MoEMethod

    method = object.__new__(PearlFp8MoEMethod)
    fields = {
        "prefix": _PREFIX,
        "moe": _moe_config(moe_parallel_config=_parallel(use_ep=True, dp_size=2)),
        "_state": None,
        "_w2_state": None,
        "_released": False,
        "_unmineable": None,
        "_local_ids": None,
        "_local_ids_source": None,
        "_lps_id_map": None,
        "_lps_id_maps": [],
        "_lps_row_words": None,
        "_fuses_swiglu": True,
        "block_quant": True,
        "weight_block_size": [128, 128],
        "weight_scale_refine": None,
        "moe_block_shape": [128, 128],
        "weight_scale_name": "weight_scale_inv",
        "quant_config": SimpleNamespace(activation_scheme="dynamic"),
    }
    fields.update(overrides)
    for name, value in fields.items():
        setattr(method, name, value)
    return method


def _bare_method(monkeypatch, *, capability=(10, 0), mineable_shape=True, **overrides):
    """:func:`new_method` on a patched device capability."""
    from vllm_miner import fp8_moe, lps

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: capability)
    monkeypatch.setattr(fp8_moe, "can_mine_layer", lambda *_args: mineable_shape)
    # The LPS warm-up's id-map registry (lps.set_id_map) keys real layer states.
    monkeypatch.setattr(lps, "set_id_map", lambda *_args: None)
    return new_method(**overrides)


def _layer(**fields):
    layer = SimpleNamespace(_expert_map=None, apply_router_weight_on_input=False)
    for name, value in fields.items():
        setattr(layer, name, value)
    return layer


def test_sm100_128x128_dynamic_block_fp8_is_admitted(monkeypatch):
    assert _bare_method(monkeypatch)._static_unsupported_reason() is None


@pytest.mark.parametrize(
    ("capability", "overrides", "reason"),
    [
        ((9, 0), {}, "block-FP8 down-proj on sm90 (SM100 only)"),
        ((12, 0), {}, "block-FP8 down-proj on sm120 (SM100 only)"),
        ((10, 0), {"weight_block_size": [64, 128]}, "weight block size [64, 128]"),
        ((10, 0), {"block_quant": False, "weight_block_size": None}, "weight block size None"),
        (
            (10, 0),
            {"weight_scale_refine": (2, 1), "moe_block_shape": [64, 128]},
            "block scales refined to [64, 128]",
        ),
        (
            (10, 0),
            {"quant_config": SimpleNamespace(activation_scheme="static")},
            "static activation scales",
        ),
        ((10, 0), {"mineable_shape": False}, "shape (experts="),
    ],
    ids=["sm90", "sm120", "block-64", "per-tensor", "refined", "static-act", "shape"],
)
def test_out_of_scope_block_fp8_layers_are_declined(monkeypatch, capability, overrides, reason):
    method = _bare_method(monkeypatch, capability=capability, **overrides)
    assert method._static_unsupported_reason().startswith(reason)


def test_load_time_declines_keep_the_delegate(monkeypatch):
    from vllm_miner import fp8_moe

    method = _bare_method(monkeypatch, _unmineable="no modular block-FP8 backend")
    assert method._checkpoint_experts(_layer()) is None
    method = _bare_method(monkeypatch)
    monkeypatch.setattr(fp8_moe, "is_weights_pre_processed", lambda: True)
    assert method._checkpoint_experts(_layer()) is None


def test_reload_over_a_mined_state_raises(monkeypatch):
    """The pinned job evicted the planes the state was built from: a reload cannot refresh
    them in place, so it must not leave the previous checkpoint serving."""
    method = _bare_method(monkeypatch, _state=object())
    with pytest.raises(RuntimeError, match="reloaded weights over a mined FP8 MoE state"):
        method._checkpoint_experts(_layer())


def test_expert_map_sends_other_ranks_and_graph_padding_to_the_dropped_id(monkeypatch):
    """Other ranks' experts (-1 in the map) and a -1 router id (CUDA-graph padding) both
    become the dropped-route id, never the last expert."""
    method = _bare_method(monkeypatch, _state=SimpleNamespace(experts=2, weight=torch.empty(0)))
    expert_map = torch.tensor([-1, 0, -1, 1], dtype=torch.int32)
    method._map_local_ids(_layer(_expert_map=expert_map))
    topk_ids = torch.tensor([[1, 3], [-1, 0], [3, -1]])
    assert method._to_local(topk_ids).tolist() == [[0, 1], [2, 2], [1, 2]]
    # The captured LPS launch routes through the same map, as int32.
    assert method._lps_id_map.dtype == torch.int32
    assert method._lps_id_map.tolist() == method._local_ids.tolist()


def test_a_replaced_expert_map_rebuilds_the_ids_outside_a_capture_only(monkeypatch):
    method = _bare_method(monkeypatch, _state=SimpleNamespace(experts=2, weight=torch.empty(0)))
    layer = _layer(_expert_map=torch.tensor([0, 1, -1, -1], dtype=torch.int32))
    method._map_local_ids(layer)
    assert method._local_ids_current(layer)
    layer._expert_map = torch.tensor([-1, -1, 0, 1], dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not method._local_ids_current(layer)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert method._local_ids_current(layer)
    assert method._local_ids.tolist() == [2, 2, 0, 1, 2]


@pytest.mark.parametrize(
    ("m", "sizes"),
    [
        (1, [1]),
        (32768, [32768]),
        (32769, [16385, 16384]),
        (70000, [23334, 23334, 23332]),
    ],
)
def test_the_unmined_serve_spans_at_most_the_largest_graph_bucket(m, sizes):
    """One span up to 32768 rows (the GLM-5.3 topology's 8 x 4096); past it near-equal spans,
    so no serve allocates a workspace wider than the largest bucket's."""
    from vllm_miner.fp8_moe import _serve_spans

    spans = _serve_spans(m)
    assert [s.stop - s.start for s in spans] == sizes
    assert spans[0].start == 0 and spans[-1].stop == m
    assert all(a.stop == b.start for a, b in zip(spans, spans[1:], strict=False))


@pytest.mark.parametrize(
    ("gathered", "sequence_parallel", "dropped"),
    [
        (300, False, True),
        (512, False, True),
        (256, False, False),
        (513, False, False),
        (300, True, False),
    ],
)
def test_padding_rows_route_nowhere_on_the_512_row_lps_route(
    monkeypatch, gathered, sequence_parallel, dropped
):
    """vLLM's padding rows (get_moe_padding_mask) route nowhere when the captured LPS launch
    takes the 512-row route; on the 256-row route, past it, or under sequence parallelism
    (the mask does not index the rows), the ids are unchanged."""
    from vllm.model_executor.layers.fused_moe.router import base_router
    from vllm_miner.fp8_moe import _drop_padding_routes

    ids = torch.arange(24, dtype=torch.int32).view(6, 4)
    padding = torch.tensor([False, False, False, False, True, True])
    monkeypatch.setattr(base_router, "get_moe_padding_mask", lambda n: padding[:n])
    out = _drop_padding_routes(ids, gathered, sequence_parallel)
    if dropped:
        assert torch.equal(out[:4], ids[:4]) and bool((out[4:] == -1).all())
    else:
        assert out is ids
    monkeypatch.setattr(base_router, "get_moe_padding_mask", lambda n: None)
    assert _drop_padding_routes(ids, 300, False) is ids


def _release_layer() -> SimpleNamespace:
    def param(*shape):
        return torch.nn.Parameter(torch.ones(*shape), requires_grad=False)

    return _layer(
        w13_weight=param(4, 256, 512),
        w13_weight_scale_inv=param(4, 2, 4),
        w2_weight=param(4, 512, 128),
        w2_weight_scale_inv=param(4, 4, 1),
    )


@pytest.mark.parametrize(
    ("use_ep", "states", "published", "group_ok", "votes", "released"),
    [
        (True, True, True, True, [(True,)], True),
        (True, True, True, False, [(True,)], False),
        (True, True, False, True, [(False,)], False),
        (True, False, True, True, [(False,)], False),
        (False, True, True, True, [], True),
    ],
    ids=["group-ready", "peer-failed", "publish-failed", "no-state", "no-ep"],
)
def test_the_group_releases_the_delegate_only_when_every_rank_published(
    monkeypatch, use_ep, states, published, group_ok, votes, released
):
    """Each rank prepares and publishes both states' B' at load, then the EP group
    votes once on releasing the delegate (a rank without states still votes), so
    the group never splits between the B' serve and the delegate's dispatch.
    Without expert parallelism there is no vote."""
    from vllm_miner import dispatch_pack, fp8_moe, job_prep, vllm_pearl_config

    cast, staged, prepared, publishes = [], [], [], []

    def vote(flags):
        cast.append(flags)
        return tuple(flag and group_ok for flag in flags)

    w13, w2 = (
        SimpleNamespace(name=name, k=512, weight=torch.empty(0)) if states else None
        for name in ("w13", "w2")
    )
    monkeypatch.setattr(vllm_pearl_config, "_publish_at_load", lambda s: prepared.append(s.name))
    monkeypatch.setattr(
        job_prep,
        "publish_serving_weights",
        lambda s: publishes.append(s.name) or published or s is not w2,
    )
    monkeypatch.setattr(fp8_moe, "_ep_all_true", vote)
    monkeypatch.setattr(fp8_moe, "get_ep_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr(fp8_moe, "cuda_device_index", lambda _device: 0)
    monkeypatch.setattr(dispatch_pack, "warm", lambda *args: staged.append(("warm", args)))
    monkeypatch.setattr(
        dispatch_pack, "allocate_staging", lambda *args: staged.append(("stage", args[1:]))
    )
    moe = _moe_config(moe_parallel_config=_parallel(use_ep=use_ep, dp_size=2))
    method = _bare_method(monkeypatch, moe=moe, _state=w13, _w2_state=w2)
    method.moe_kernel = object()
    layer = _release_layer()
    method._release_delegate(layer, method._publish_at_load())
    assert prepared == publishes == (["w13", "w2"] if states else [])
    assert cast == votes
    assert method._released is released
    assert (method.moe_kernel is None) is released
    for name in ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"):
        assert (getattr(layer, name).numel() == 0) is released, name
    if use_ep:
        assert staged == ([("warm", (512, 8, 0)), ("stage", (512, 8, 2))] if released else [])


@pytest.mark.parametrize(
    "mineable,job", [(True, None), (False, "job")], ids=["no-job", "unmineable"]
)
def test_cpu_b_prepares_only_a_mineable_state_under_a_load_time_job(monkeypatch, mineable, job):
    """Load-time CPU B preparation needs a load-time job and a layer that can mine."""
    from vllm_miner import job_prep, vllm_pearl_config

    prepared = []
    monkeypatch.setattr(job_prep, "load_time_job", lambda: job)
    monkeypatch.setattr(job_prep, "publish_at_load", lambda *args: prepared.append(args))
    state = SimpleNamespace(mineable=mineable, layer_name=_PREFIX)
    vllm_pearl_config._publish_at_load(state)
    assert prepared == []


def test_an_unreleased_layer_serves_the_delegate(monkeypatch):
    from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod

    method = _bare_method(monkeypatch)
    served = []
    monkeypatch.setattr(Fp8MoEMethod, "apply", lambda self, *args: served.append(args) or "fp8")
    assert method.apply(_layer(), "x", "w", "ids", None, None) == "fp8"
    assert len(served) == 1


# --------------------------------------------------------------------------- #
# GPU: the unmined B' serve of real states
# --------------------------------------------------------------------------- #

_EXPERTS, _TOP_K, _H, _I = 32, 8, 2048, 2048


def _sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    from pearl_gemm._utils._arch import Arch, arch_of

    return arch_of(torch.device("cuda")) is Arch.SM100


gpu = pytest.mark.skipif(not _sm100(), reason="the B2' down serve is SM100-only")


@pytest.fixture(scope="module")
def served_layer():
    """A fused-SwiGLU layer's gate/up and B2' states on GPU, B' published for a job, as
    ``PearlFp8MoEMethod`` installs them; and the opened checkpoint-order weights."""
    from miner_base.prequant import PrequantMatrix
    from pearl_gemm.grouped_mixed_gemm import interleave_gate_up
    from test_runtime_gpu import _job
    from vllm_miner import w2_lps
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.state import create_layer_state, register_state, unregister_state

    torch.manual_seed(11)
    w13 = (torch.randn(_EXPERTS * 2 * _I, _H, dtype=torch.bfloat16) * 1.5).cuda()
    w2 = (torch.randn(_EXPERTS * _H, _I, dtype=torch.bfloat16) * 1.5).cuda()
    common = {"experts": _EXPERTS, "top_k": _TOP_K, "serve_from_published_weights": True}
    up = create_layer_state(_PREFIX, w13, swiglu=True, global_experts=4 * _EXPERTS, **common)
    down = create_layer_state(w2_lps.down_name(_PREFIX), w2, global_experts=4 * _EXPERTS, **common)
    for state in (up, down):
        register_state(state)
        assert prepare_layer(state, _job()) is not None
    w2_lps.link(up, down)
    # The committed gate/up rows are interleaved: undo the permutation for the reference.
    order = interleave_gate_up(torch.arange(2 * _I).view(1, 2 * _I, 1)).view(-1)
    opened = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    opened = opened.view(_EXPERTS, 2 * _I, _H)[:, order.argsort()]
    opened_w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    yield up, down, opened, opened_w2.view(_EXPERTS, _H, _I)
    for state in (up, down):
        unregister_state(state)
    w2_lps.reset()


def _unmined_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm_miner.act_quant import quantize_per_token

    a_prime, x_scale = quantize_per_token(x)
    return a_prime, x_scale.reshape(-1)


def _routed(tokens: int, seed: int, dropped: float = 0.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(4 * _EXPERTS, device="cuda", generator=g)[:_TOP_K] for _ in range(tokens)]
    ).int()
    # Local ids: other ranks' experts (ids past this rank's 32) are dropped routes.
    ids = torch.where(ids < _EXPERTS, ids, torch.full_like(ids, _EXPERTS))
    if dropped:
        ids[torch.rand(tokens, device="cuda", generator=g) < dropped] = _EXPERTS
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    return x, ids, weights


def _serve(up, down, x, ids, weights):
    from vllm_miner.fp8_moe import _serve_rows

    a_prime, x_scale = _unmined_rows(x)
    return _serve_rows(up, down, a_prime, x_scale, weights, ids, None)


def _fp8_rows(rows: torch.Tensor) -> torch.Tensor:
    """``rows`` through per-row FP8 quantization (the stock FP8 GEMM's operands), dequantized."""
    scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
    return (rows / scale).to(torch.float8_e4m3fn).float() * scale


def _reference(w13, w2, x, ids, weights, *, fp8: bool = False) -> torch.Tensor:
    """The opened weights' MoE of this rank's routes; ``fp8``: with every GEMM operand through
    per-row FP8, as a stock per-token FP8 MoE serves it."""
    quant = _fp8_rows if fp8 else (lambda rows: rows)
    out = torch.zeros(x.shape[0], _H, device="cuda")
    x = quant(x.float())
    for expert in range(_EXPERTS):
        token, slot = (ids == expert).nonzero(as_tuple=True)
        if token.numel() == 0:
            continue
        gate_up = x[token] @ quant(w13[expert].cuda()).T
        hidden = quant(torch.nn.functional.silu(gate_up[:, :_I]) * gate_up[:, _I:])
        down = hidden @ quant(w2[expert].cuda()).T
        out.index_add_(0, token, weights[token, slot, None] * down)
    return out


@gpu
@pytest.mark.parametrize("tokens", [1, 64, 512, 4096])
def test_the_unmined_serve_is_the_opened_weights_moe(served_layer, tokens):
    """The B' serve of gathered FP8 rows is the opened weights' MoE of this rank's routes in
    a stock per-token FP8 MoE's error class (as the dense B' fallback is): dropped routes (other ranks' experts) contribute nothing, and a
    token with no local route comes out exactly zero."""
    up, down, w13, w2 = served_layer
    x, ids, weights = _routed(tokens, tokens, dropped=0.1)
    out = _serve(up, down, x, ids, weights)
    exact = _reference(w13, w2, x, ids, weights)
    stock = _reference(w13, w2, x, ids, weights, fp8=True)
    assert out.shape == (tokens, _H) and out.dtype == torch.bfloat16
    served_err = (out.float() - exact).norm() / exact.norm()
    stock_err = (stock - exact).norm() / exact.norm()
    assert served_err < 2 * stock_err + 2e-3, (served_err, stock_err)
    unrouted = (ids == _EXPERTS).all(dim=1)
    assert torch.equal(out[unrouted], torch.zeros_like(out[unrouted]))


@gpu
def test_a_dropped_route_is_a_zero_weight_route(served_layer):
    """Dropping a route is bit-identical to keeping it at router weight zero."""
    up, down, _, _ = served_layer
    x, ids, weights = _routed(256, 7)
    dropped = ids.clone()
    dropped[:, 3] = _EXPERTS
    zeroed = weights.clone()
    zeroed[:, 3] = 0
    assert torch.equal(_serve(up, down, x, dropped, weights), _serve(up, down, x, ids, zeroed))


@gpu
def test_spans_serve_the_same_bytes_as_one_launch(served_layer, monkeypatch):
    """A batch split into spans writes each span's own serve into its rows, and matches the
    single launch up to the bucket's tile shape (which can reorder the accumulation)."""
    from vllm_miner import fp8_moe

    up, down, _, _ = served_layer
    x, ids, weights = _routed(3000, 3)
    whole = _serve(up, down, x, ids, weights)
    spans = [slice(0, 1000), slice(1000, 2100), slice(2100, 3000)]
    alone = torch.cat([_serve(up, down, x[s], ids[s], weights[s]) for s in spans])
    monkeypatch.setattr(fp8_moe, "_serve_spans", lambda m: spans)
    split = _serve(up, down, x, ids, weights)
    assert torch.equal(split, alone)
    assert ((split.float() - whole.float()).norm() / whole.float().norm()) < 1e-2


@gpu
@pytest.mark.parametrize("tokens", [64, 512])
def test_the_unmined_serve_replays_bit_identically_in_a_graph(served_layer, tokens):
    """The serve records into a CUDA graph (nothing reads the device on the host) and each
    replay of new inputs reproduces the eager serve of them."""
    from vllm_miner.fp8_moe import _serve_rows

    up, down, _, _ = served_layer
    x, ids, weights = _routed(tokens, 1)
    a_prime, x_scale = _unmined_rows(x)
    _serve_rows(up, down, a_prime, x_scale, weights, ids, None)  # compiles outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _serve_rows(up, down, a_prime, x_scale, weights, ids, None)
    x2, ids2, weights2 = _routed(tokens, 2, dropped=0.2)
    a2, s2 = _unmined_rows(x2)
    a_prime.copy_(a2)
    x_scale.copy_(s2)
    ids.copy_(ids2)
    weights.copy_(weights2)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, _serve(up, down, x2, ids2, weights2))


@gpu
def test_the_served_bf16_is_the_delegate_weight(monkeypatch):
    """The encoded rows are what a DeepGEMM delegate serves: the checkpoint blocks
    UE8M0-requantized like ``requant_weight_ue8m0_inplace``, the checkpoint left untouched."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        requant_weight_ue8m0_inplace,
    )
    from vllm_miner.checkpoint_planes import BlockFp8Rows

    torch.manual_seed(2)
    data = (torch.randn(2, 256, 384, device="cuda") * 100).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 2, 3, device="cuda") * 1e-2 + 1e-3
    kept = data.clone(), scale.clone()
    for ue8m0 in (False, True):
        method = _bare_method(monkeypatch)
        monkeypatch.setattr(method, "_uses_ue8m0_weight_requant", lambda u=ue8m0: u)
        out = method._served_bf16(data, scale)
        want_data, want_scale = data.flatten(0, 1).clone(), scale.flatten(0, 1).clone()
        if ue8m0:
            requant_weight_ue8m0_inplace(want_data, want_scale, block_size=[128, 128])
        assert torch.equal(out, BlockFp8Rows(want_data, want_scale, 128, 128)[0:512])
        assert torch.equal(data.view(torch.uint8), kept[0].view(torch.uint8))
        assert torch.equal(scale, kept[1])
