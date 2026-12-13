"""MoE prefill mining at the GLM-5.3 EP8 shape (32 local of 256 experts, top-8, ``H = 6144``,
``I = 2048``) on one B200: a graph of at least ``GRAPH_REPLAY.moe_rows_min_tokens`` gathered
rows (FULL, or the PIECEWISE breakable graphs vLLM's V2 runner replays prefill steps in)
records the grouped gate/up launch over those real rows, from the planes each rank quantized
(``PearlFp8MoEMethod._mine_prefill_rows``); the down projection serves from B2'."""

import dataclasses
from types import SimpleNamespace

import pytest
import torch
from test_fp8_moe import new_method

pytestmark = [pytest.mark.gpu, pytest.mark.moe]

_E, _G, _TOP_K, _H, _I = 32, 256, 8, 6144, 2048
_PREFIX = "model.layers.3.mlp.experts"
_ROWS = 8192  # the per-launch cap these tests pin (the floor too)


def _sm100() -> bool:
    if not torch.cuda.is_available():
        return False
    from pearl_gemm._utils._arch import Arch, arch_of

    return arch_of(torch.device("cuda")) is Arch.SM100


pytestmark.append(pytest.mark.skipif(not _sm100(), reason="the mined MoE launch is SM100-only"))


@pytest.fixture(scope="module")
def prefill_layer():
    """A fused-SwiGLU layer's gate/up and B2' states serving from B' and mining in
    CUDA graphs capped at 8192 rows per launch (each test warms and primes it as at load); a released
    ``PearlFp8MoEMethod`` over them; and the opened checkpoint-order weights."""
    from miner_base.prequant import PrequantMatrix
    from pearl_gemm.grouped_mixed_gemm import interleave_gate_up
    from test_runtime_gpu import _job
    from vllm_miner import fp8_moe, graph_replay, lps, w2_lps, zero_pad
    from vllm_miner import settings as settings_module
    from vllm_miner.graph_config import GRAPH_REPLAY
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.settings import RuntimeSettings
    from vllm_miner.state import create_layer_state, register_state, unregister_state

    _drop_moe_slots(graph_replay)
    patch = pytest.MonkeyPatch()
    patch.setattr(
        settings_module, "_settings", RuntimeSettings(min_mining_tokens=4, warmup_compile=False)
    )
    config = dataclasses.replace(GRAPH_REPLAY, moe_rows_max_bucket=_ROWS)
    for module in (graph_replay, fp8_moe):
        patch.setattr(module, "GRAPH_REPLAY", config)
    patch.setattr(graph_replay, "miner_settings", lambda: SimpleNamespace(no_mining=False))
    patch.setattr(graph_replay, "_captures_graphs", True)
    torch.manual_seed(11)
    w13 = (torch.randn(_E * 2 * _I, _H, dtype=torch.bfloat16) * 0.02).cuda()
    w2 = (torch.randn(_E * _H, _I, dtype=torch.bfloat16) * 0.02).cuda()
    common = {
        "experts": _E,
        "top_k": _TOP_K,
        "serve_from_published_weights": True,
        "global_experts": _G,
    }
    up = create_layer_state(_PREFIX, w13, swiglu=True, **common)
    down = create_layer_state(w2_lps.down_name(_PREFIX), w2, **common)
    for state in (up, down):
        register_state(state)
        assert prepare_layer(state, _job()) is not None
    w2_lps.link(up, down)
    assert graph_replay.layer_buckets(up, ()) == (_ROWS,)
    local_ids = torch.cat((torch.arange(_E), torch.full((_G - _E + 1,), _E))).to(
        device="cuda", dtype=torch.int32
    )
    method = new_method(_state=up, _w2_state=down, _released=True, _local_ids=local_ids)
    order = interleave_gate_up(torch.arange(2 * _I).view(1, 2 * _I, 1)).view(-1)
    opened = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    opened = opened.view(_E, 2 * _I, _H)[:, order.argsort()]
    opened_w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    yield SimpleNamespace(
        up=up,
        down=down,
        method=method,
        local_ids=local_ids,
        w13=opened,
        w2=opened_w2.view(_E, _H, _I),
    )
    for state in (up, down):
        unregister_state(state)
    lps.reset()
    w2_lps.reset()
    zero_pad.reset()
    _drop_moe_slots(graph_replay)
    patch.undo()


def _drop_moe_slots(graph_replay) -> None:
    """Drop the device's MoE freeze slot and tile counters an earlier test sized: the slot is
    sized once, for the captured buckets of the settings it was primed under."""
    graph_replay.reset()
    graph_replay._moe_slots.clear()
    graph_replay._moe_tile_rows.clear()
    graph_replay._moe_tile_rows_order.clear()
    graph_replay._moe_tile_rows_views.clear()
    graph_replay._moe_tile_rows_backing = None


@pytest.fixture(autouse=True)
def _graph_mode(monkeypatch, prefill_layer):
    """Enable mining in CUDA graphs and publish the layer's B for each test.

    The conftest disables mining in CUDA graphs and runtime teardown
    unpublishes the contexts after each test.
    """
    from test_runtime_gpu import _job
    from vllm_miner import graph_replay, pipeline
    from vllm_miner.job_prep import prepare_layer

    monkeypatch.setattr(graph_replay, "_captures_graphs", True)
    for state in (prefill_layer.up, prefill_layer.down):
        if state.job_ctx is None:
            assert prepare_layer(state, _job()) is not None
    # Here, not in the module fixture: the runtime (and its mining admission) is per test.
    assert pipeline.warmup_layer_variants(prefill_layer.up)
    device = prefill_layer.up.weight.device
    pipeline.hit_signal_for(device)
    graph_replay.prime_moe_launches(device)


def _inputs(tokens: int, seed: int, active: int = _E):
    """Gathered rows and global router ids hitting ``active`` of the local experts (the rest
    of the routes go to other ranks' experts)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(tokens, _H, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    scores = torch.rand(tokens, _G, device="cuda", generator=g)
    scores[:, torch.randperm(_E, device="cuda", generator=g)[active:]] = -1.0
    top = scores.topk(_TOP_K, dim=1)
    return x, top.indices.to(torch.int32), torch.softmax(top.values, dim=1)


def _rel_l2(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.float() - want.float()).norm() / want.float().norm()).item()


def _exact(layer, x, local, weights) -> torch.Tensor:
    """The opened weights' FP32 MoE of this rank's routes."""
    out = torch.zeros(x.shape[0], _H, device="cuda")
    for expert in range(_E):
        token, slot = (local == expert).nonzero(as_tuple=True)
        if token.numel():
            gate_up = x[token].float() @ layer.w13[expert].cuda().T
            hidden = torch.nn.functional.silu(gate_up[:, :_I]) * gate_up[:, _I:]
            out.index_add_(
                0, token, weights[token, slot, None] * (hidden @ layer.w2[expert].cuda().T)
            )
    return out


def _assert_like_unmined(layer, x, ids, weights, got, label) -> None:
    """Compare ``got`` against the unmined B' serve of the same rows."""
    from vllm_miner.act_quant import quantize_per_token

    a_prime, x_scale = quantize_per_token(x)
    unmined = layer.method._serve(a_prime, x_scale.reshape(-1), weights, ids)
    exact = _exact(layer, x, layer.local_ids[ids.long()], weights)
    torch.cuda.synchronize()
    cos = torch.nn.functional.cosine_similarity(got.float().flatten(), unmined.float().flatten(), 0)
    ours, served = _rel_l2(got, exact), _rel_l2(unmined, exact)
    assert cos.item() > 0.99 and ours < 1.1 * served, (cos.item(), ours, served)


def _credited_rows(layer, local: torch.Tensor) -> int:
    """The whole lottery tiles of the launch's routed rows (what its epilogue credits)."""
    from vllm_miner.pipeline import lottery_tile

    tile = lottery_tile(layer.up).rows
    counts = torch.bincount(local.reshape(-1).long(), minlength=_E + 1)[:_E]
    return int((counts // tile * tile).sum())


def _capture(fn, full: bool):
    """``fn`` captured in a fresh pool inside the miner's window: a plain FULL graph, or the
    way vLLM's V2 runner captures prefill steps -- a breakable PIECEWISE graph with eager
    breaks around it. Returns ``(graph, result, GiB the capture took)``."""
    from vllm_miner import graph_replay

    torch.cuda.synchronize()
    before = torch.cuda.mem_get_info()[0]
    if full:
        graph = torch.cuda.CUDAGraph()
        with graph_replay.capture_window(), torch.cuda.graph(graph):
            result = fn()
    else:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            graph_replay.capture_window(),
            graph_replay.full_graph_capture(False),
            BreakableCUDAGraphCapture(pool=torch.cuda.graph_pool_handle()) as graph,
        ):
            graph.add_eager(lambda: None)
            result = fn()
            graph.add_eager(lambda: None)
        torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph, result, (before - torch.cuda.mem_get_info()[0]) / 2**30


def _replay(graph, counter, out, times: int = 2):
    rows, outs = [], []
    for _ in range(times):
        counter.zero_()
        graph.replay()
        torch.cuda.synchronize()
        rows.append(int(counter.item()))
        outs.append(out.clone())
    return rows, outs


def _mined_forward(layer, x, ids, weights, launch_rows: int):
    from vllm_miner.linear_op import prepare_moe_planes

    planes = prepare_moe_planes(layer.up, x, launch_rows)
    assert planes is not None
    return layer.method._mine_prefill_rows(planes, weights, ids)


@pytest.mark.parametrize("full", [True, False], ids=["FULL", "PIECEWISE"])
def test_prefill_graph_mines_gathered_rows_and_matches_the_unmined_serve(prefill_layer, full):
    """A graph of 8192 gathered rows (1024 tokens per rank at DP8): planes in, the captured
    grouped gate/up mines and credits the real rows' whole lottery tiles on every replay,
    the down projection serves from B2'; replays are bit-identical, and the output is as
    accurate as the unmined B' serve the same rows take unmined."""
    from vllm_miner import graph_replay

    layer = prefill_layer
    x, ids, weights = _inputs(_ROWS, seed=_ROWS)
    start = graph_replay.begin_capture_manifest()
    graph, out, _ = _capture(lambda: _mined_forward(layer, x, ids, weights, _ROWS), full)
    assert graph_replay.capture_manifest_since(start) == ((layer.up.layer_id, 0),)
    counter = graph_replay.moe_tile_rows_counter(layer.up.layer_id)
    rows, outs = _replay(graph, counter, out)
    want = _credited_rows(layer, layer.local_ids[ids.long()])
    assert rows == [want, want] and want > 0, (rows, want)
    assert torch.equal(outs[0], outs[1])
    _assert_like_unmined(
        layer, x, ids, weights, outs[0], f"mined prefill {'FULL' if full else 'PW'}"
    )


def test_planes_and_bf16_rows_record_the_same_launch(prefill_layer):
    """The launch over a rank's planes (zero rows padding them to the bucket) is the launch
    over its BF16 rows (zero rows padding them before ``pre_quant``): the same gate/up
    output and the same credited rows."""
    from vllm_miner import graph_replay
    from vllm_miner.linear_op import prepare_moe_planes
    from vllm_miner.pipeline import MoeCapture, mine_moe_launch_captured

    layer = prefill_layer
    tokens = _ROWS - 100
    x, ids, _ = _inputs(tokens, seed=3)
    local = layer.local_ids[ids.long()]
    capture = MoeCapture.primed(layer.up, layer.up.job_ctx)
    assert capture is not None
    outputs = []
    for planes in (False, True):

        def launch(planes=planes):
            source = prepare_moe_planes(layer.up, x, _ROWS) if planes else x
            assert source is not None
            out, _ = mine_moe_launch_captured(layer.up, _ROWS, source, local, capture)
            return out

        graph, out, _ = _capture(launch, full=False)
        rows, _ = _replay(graph, graph_replay.moe_tile_rows_counter(layer.up.layer_id), out[0], 1)
        outputs.append((rows, out[0].clone(), out[1].clone()))
    (rows_a, codes_a, scales_a), (rows_b, codes_b, scales_b) = outputs
    assert rows_a == rows_b and rows_a[0] == _credited_rows(layer, local)
    assert torch.equal(codes_a.view(torch.uint8), codes_b.view(torch.uint8))
    assert torch.equal(scales_a, scales_b)


def test_large_prefill_mines_in_launches_of_the_cap_and_shares_their_scratch(prefill_layer):
    """32768 gathered rows with the per-launch cap at 8192: four launches, each crediting its
    rows, whose scratch the graph pool reuses -- the capture takes about what one 8192-row
    launch does, not four times it."""
    from vllm_miner import graph_replay

    layer = prefill_layer
    sizes, graphs = {}, {}
    for tokens in (_ROWS, 4 * _ROWS):
        x, ids, weights = _inputs(tokens, seed=tokens)
        start = graph_replay.begin_capture_manifest()
        graph, out, gib = _capture(
            lambda x=x, ids=ids, weights=weights: _mined_forward(layer, x, ids, weights, _ROWS),
            full=False,
        )
        launches = graph_replay.capture_manifest_since(start)
        assert launches == ((layer.up.layer_id, 0),) * (tokens // _ROWS), launches
        sizes[tokens] = gib
        graphs[tokens] = (graph, out, x, ids, weights)
    assert sizes[4 * _ROWS] < sizes[_ROWS] + 1.0, sizes

    graph, out, x, ids, weights = graphs[4 * _ROWS]
    counter = graph_replay.moe_tile_rows_counter(layer.up.layer_id)
    rows, outs = _replay(graph, counter, out)
    local = layer.local_ids[ids.long()]
    want = sum(_credited_rows(layer, local[s : s + _ROWS]) for s in range(0, 4 * _ROWS, _ROWS))
    assert rows == [want, want], (rows, want)
    assert torch.equal(outs[0], outs[1])
    _assert_like_unmined(layer, x, ids, weights, outs[0], f"mined prefill 4x{_ROWS}")


def test_a_span_under_the_floor_serves_unmined(prefill_layer):
    """8192 + 512 gathered rows: the first launch mines, the 512-row remainder is under the
    floor and serves from B' within the same output."""
    from vllm_miner import graph_replay

    layer = prefill_layer
    tokens = _ROWS + 512
    x, ids, weights = _inputs(tokens, seed=5)
    start = graph_replay.begin_capture_manifest()
    graph, out, _ = _capture(lambda: _mined_forward(layer, x, ids, weights, _ROWS), full=False)
    assert graph_replay.capture_manifest_since(start) == ((layer.up.layer_id, 0),)
    counter = graph_replay.moe_tile_rows_counter(layer.up.layer_id)
    rows, outs = _replay(graph, counter, out)
    assert rows[0] == _credited_rows(layer, layer.local_ids[ids[:_ROWS].long()])
    _assert_like_unmined(layer, x, ids, weights, outs[0], "mined prefill + unmined tail")
