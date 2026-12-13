"""The captured decode LPS launch and its down launch, recorded standalone in
one CUDA graph per gathered-token count: the layer's output against the
opened weights' MoE and the unmined B' serve, the pad rows credited, the routes
of padding rows dropped; and the captured grouped launch over BF16 rows."""

import pytest
import torch
from pearl_gemm._utils._arch import Arch, arch_of

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.moe,
    pytest.mark.skipif(
        not torch.cuda.is_available() or arch_of(torch.device("cuda")) is not Arch.SM100,
        reason="LPS is SM100-only",
    ),
]

_EXPERTS, _TOP_K, _H, _I = 32, 8, 2048, 2048
_BLOCK = 256  # launch rows per expert


@pytest.fixture(scope="module")
def layer(request):
    """A mined MoE layer: its gate/up and down states, linked and prepared
    for a job no tile wins, warmed for the decode buckets."""
    from test_runtime_gpu import _job
    from vllm_miner import lps, runtime, w2_lps, zero_pad
    from vllm_miner import settings as settings_module
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.settings import RuntimeSettings
    from vllm_miner.state import create_layer_state, register_state, unregister_state

    patch = pytest.MonkeyPatch()
    patch.setattr(
        settings_module, "_settings", RuntimeSettings(min_mining_tokens=4, warmup_compile=False)
    )
    # The links and warm-ups outlive each test's runtime teardown; this
    # fixture's own teardown resets them.
    patch.setattr(runtime, "_reset_loaded_launch_caches", lambda: None)
    torch.manual_seed(5)
    up = create_layer_state(
        "model.layers.3.mlp.experts",
        (torch.randn(_EXPERTS * 2 * _I, _H, dtype=torch.bfloat16) * 1.5).cuda(),
        experts=_EXPERTS,
        top_k=_TOP_K,
        serve_from_published_weights=True,
    )
    down = create_layer_state(
        w2_lps.down_name("model.layers.3.mlp.experts"),
        (torch.randn(_EXPERTS * _H, _I, dtype=torch.bfloat16) * 1.5).cuda(),
        experts=_EXPERTS,
        top_k=_TOP_K,
        serve_from_published_weights=True,
    )
    for state in (up, down):
        register_state(state)
        assert prepare_layer(state, _job()) is not None
    w2_lps.link(up, down)
    id_map = _id_map()
    lps.warm_lps(up, id_map)
    assert lps.is_warm(up)
    yield up, down, id_map
    for state in (up, down):
        unregister_state(state)
    lps.reset()
    w2_lps.reset()
    zero_pad.reset()
    patch.undo()


def _id_map() -> torch.Tensor:
    """Global ids to local; the last entry (read for id -1) drops the route."""
    return torch.arange(_EXPERTS + 1, dtype=torch.int32, device="cuda")


def _capture_slot(states):
    from pearl_gemm import MoeFreezeSlot
    from vllm_miner.lps import PAD_ROWS
    from vllm_miner.pipeline import MoeCapture

    slot = MoeFreezeSlot(PAD_ROWS, _H, PAD_ROWS * _EXPERTS, _EXPERTS, torch.device("cuda"))
    return [
        MoeCapture(state.job_ctx, slot, torch.zeros(1, dtype=torch.int64, device="cuda"))
        for state in states
    ]


def _unmined_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token dynamic FP8 rows: the dispatch's unpeeled unmined A."""
    scale = (x.float().abs().amax(dim=1) / 448.0).clamp(min=1e-12)
    return (x.float() / scale[:, None]).to(torch.float8_e4m3fn), scale


def _reference(up, down, x, ids, weights):
    from miner_base.prequant import PrequantMatrix

    w13 = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    w13, w2 = w13.view(_EXPERTS, 2 * _I, _H), w2.view(_EXPERTS, _H, _I)
    out = torch.zeros(x.shape[0], _H)
    for t in range(x.shape[0]):
        for j in range(_TOP_K):
            e = int(ids[t, j])
            if e < 0:
                continue
            gate_up = w13[e] @ x[t]
            hidden = torch.nn.functional.silu(gate_up[:_I]) * gate_up[_I:]
            out[t] += float(weights[t, j]) * (w2[e] @ hidden)
    return out


def _record(up, down, captures, a_prime, x_scale, ids, weights, id_map):
    from vllm_miner import lps

    device = a_prime.device
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = lps.fork_captured_pad(
            up, captures[0], a_prime.shape[0], down_capture=captures[1]
        )
        assert captured is not None and captured.down is not None
        launch = captured.mine(a_prime, x_scale, ids, id_map)
        assert launch is not None and launch.down is not None
        out = captured.mine_down(launch, weights)
        lps.join_pad_stream(device)
    return graph, launch, out


def _routed(ids, id_map) -> tuple[torch.Tensor, int]:
    """Each local expert's routed rows (its block keeps the first ``_BLOCK``) and
    the routes dropped past a full block. Id -1 reads the map's last entry, the
    dropped route."""
    local = id_map.cpu()[ids.cpu().long()]
    counts = torch.bincount(local[local < _EXPERTS], minlength=_EXPERTS)
    kept = counts.clamp(max=_BLOCK)
    return kept, int((counts - kept).sum())


def _credited_rows(state, ids, id_map) -> int:
    """The pad rows one launch credits: each active expert's block past its
    routed rows (rounded up to the lottery tile), in whole lottery tiles."""
    from vllm_miner.pipeline import lottery_tile

    tile = lottery_tile(state).rows
    kept, _ = _routed(ids, id_map)
    pad = _BLOCK - (kept + tile - 1) // tile * tile
    return int(torch.where(kept > 0, pad // tile * tile, 0).sum())


def _replay(graph):
    from vllm_miner import zero_pad

    zero_pad.stage_replay()
    graph.replay()
    zero_pad.prefetch_replay()
    torch.cuda.synchronize()


@pytest.mark.parametrize("tokens", [64, 200, 384, 512])
def test_captured_layer_is_the_moe_of_its_routed_tokens(layer, tokens):
    """Each replay reads the graph's static inputs: the combined output is the
    opened weights' MoE of the routed tokens (padding rows, routed nowhere,
    come out zero), and every replay credits the same whole pad tiles."""
    up, down, id_map = layer
    captures = _capture_slot((up, down))
    g = torch.Generator(device="cuda").manual_seed(tokens)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    ids = torch.rand(tokens, _EXPERTS, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = ids.to(torch.int32)
    padding = tokens // 8
    ids[tokens - padding :] = -1
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    graph, _, out = _record(up, down, captures, a_prime, x_scale, ids, weights, id_map)

    _replay(graph)
    credited = [int(c.tile_rows) for c in captures]
    want = _reference(up, down, (a_prime.float() * x_scale[:, None]).cpu(), ids.cpu(), weights)
    got = out.float().cpu()
    assert not got[tokens - padding :].any()
    live = got[: tokens - padding]
    cos = torch.nn.functional.cosine_similarity(
        live.flatten(), want[: tokens - padding].flatten(), 0
    )
    assert cos.item() > 0.99
    assert credited == [_credited_rows(up, ids, id_map)] * 2

    # A replay with new routing and inputs reads them through the same graph.
    ids.copy_(ids.roll(1, dims=0))
    _replay(graph)
    want = _reference(up, down, (a_prime.float() * x_scale[:, None]).cpu(), ids.cpu(), weights)
    cos = torch.nn.functional.cosine_similarity(out.float().cpu().flatten(), want.flatten(), 0)
    assert cos.item() > 0.99
    rolled = _credited_rows(up, ids, id_map)
    assert [int(c.tile_rows) for c in captures] == [c + rolled for c in credited]


def test_captured_layer_output_is_the_eager_launch(layer):
    """The captured gate/up and down launches compute the eager launches'
    output over the same inputs: the gate/up rows at every routed launch row
    bit for bit, and the combined output up to the order the down GEMM's
    epilogue reduces a token's routes in (it adds them as their tiles finish)."""
    from vllm_miner import lps, w2_lps, zero_pad
    from vllm_miner.pipeline import hit_signal_for

    up, down, id_map = layer
    captures = _capture_slot((up, down))
    tokens = 128
    g = torch.Generator(device="cuda").manual_seed(41)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    ids = torch.rand(tokens, _EXPERTS, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = ids.to(torch.int32)
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    graph, captured, out = _record(up, down, captures, a_prime, x_scale, ids, weights, id_map)
    _replay(graph)
    live = captured.positions[captured.positions < captured.out.shape[0]].long()
    assert live.numel() == ids.numel()
    captured_rows, captured_out = captured.out[live].clone(), out.clone()

    zero_pad.stage_replay()
    ws = zero_pad.workspace(up, max(lps.DECODE_BUCKETS), lps.PAD_ROWS)
    down_ws = zero_pad.workspace(down, w2_lps.source_rows(down), lps.PAD_ROWS)
    eager_down = w2_lps.CapturedDown(
        down,
        None,
        down_ws,
        zero_pad.prepare_pad(down_ws, down, lps.PAD_ROWS),
        torch.zeros(tokens, down.lottery_n, dtype=torch.bfloat16, device="cuda"),
    )
    ws.source.a_prime[:tokens].copy_(a_prime)
    launch = lps.mine_lps_launch(
        up,
        ids,
        id_map,
        zero_pad.prepare_pad(ws, up, lps.PAD_ROWS),
        hit_signal_for(a_prime.device),
        ws.source,
        x_scale,
        ws.launch_flags,
        record_hits=False,
        down=eager_down,
    )
    eager = w2_lps._down_launch(up, launch, eager_down, weights, record_hits=False)
    torch.cuda.synchronize()
    assert torch.equal(launch.positions, captured.positions)
    assert torch.equal(launch.out[live].view(torch.int16), captured_rows.view(torch.int16))
    # Eight bf16 roundings of partial sums at most: a few ulps of the largest output.
    bound = 2.0**-6 * eager.float().abs().max()
    assert (captured_out.float() - eager.float()).abs().max() <= bound


def test_a_packed_source_takes_the_gather_in_place(layer):
    """With a packed source the dispatch's all-gather writes the launch's real
    rows (CapturedLps.stage_packed) and the launch copies nothing: it reads
    the packed rows' strided codes, scales and ids, and computes the launch
    over unpacked copies of them (gate/up rows bit for bit)."""
    from vllm_miner import lps, zero_pad
    from vllm_miner.dispatch_pack import packed_views, quant_pack_rows, row_words

    up, down, id_map = layer
    tokens, device = 96, torch.device("cuda")
    words = row_words(_H, _TOP_K, torch.float32)
    # Allocated before the capture, as the warm-up does (lps.warm_lps(row_words=)).
    zero_pad.workspace(up, max(lps.DECODE_BUCKETS), lps.PAD_ROWS, words)
    g = torch.Generator(device="cuda").manual_seed(77)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.rand(tokens, _EXPERTS, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = ids.to(torch.int32)
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    gathered = torch.empty(tokens, words, dtype=torch.int32, device=device)
    quant_pack_rows(x, weights, ids, gathered)
    codes, scale, w, i = packed_views(gathered, _H, _TOP_K, torch.float32)
    a_copy = codes.view(torch.float8_e4m3fn).contiguous()
    copied = (a_copy, scale.contiguous(), i.contiguous(), w.contiguous())

    graph, copy_launch, copy_out = _record(
        up, down, _capture_slot((up, down)), *copied[:2], copied[2], copied[3], id_map
    )
    _replay(graph)
    live = copy_launch.positions[copy_launch.positions < copy_launch.out.shape[0]].long()
    want_rows, want_out = copy_launch.out[live].clone(), copy_out.float().clone()

    captures = _capture_slot((up, down))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = lps.fork_captured_pad(
            up, captures[0], tokens, down_capture=captures[1], row_words=words
        )
        assert captured is not None
        target = captured.stage_packed(tokens, words)
        assert target is not None and captured.stage_packed(tokens, words + 4) is None
        target.copy_(gathered)  # the all-gather's write
        codes, scale, w, i = packed_views(target, _H, _TOP_K, torch.float32)
        launch = captured.mine(codes.view(torch.float8_e4m3fn), scale, i, id_map)
        assert launch is not None
        out = captured.mine_down(launch, w)
        lps.join_pad_stream(device)
    assert captured.ws.source.a_prime.data_ptr() == target.data_ptr()
    _replay(graph)
    assert int(captures[0].tile_rows) == _credited_rows(up, ids, id_map)
    assert torch.equal(launch.out[live].view(torch.int16), want_rows.view(torch.int16))
    bound = 2.0**-6 * want_out.abs().max()
    assert (out.float() - want_out).abs().max() <= bound


def _graph_kernels(graph) -> tuple[dict, dict]:
    """A kept graph's kernel nodes in capture order, by kernel name, and each
    node's transitive upstream set (every node it depends on)."""
    from cuda.bindings import driver

    def ok(result):
        assert result[0] == driver.CUresult.CUDA_SUCCESS, result[0]
        return result[1:]

    raw = driver.CUgraph(graph.raw_cuda_graph())
    nodes, count = ok(driver.cuGraphGetNodes(raw, ok(driver.cuGraphGetNodes(raw, 0))[1]))
    nodes = list(nodes)[:count]
    deps = {}
    for node in nodes:
        n_deps = ok(driver.cuGraphNodeGetDependencies(node, 0))[2]
        found = ok(driver.cuGraphNodeGetDependencies(node, n_deps))[0] if n_deps else []
        deps[int(node)] = [int(d) for d in list(found)[:n_deps]]
    names = {}
    for node in nodes:
        (kind,) = ok(driver.cuGraphNodeGetType(node))
        if kind != driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            continue
        (params,) = ok(driver.cuGraphKernelNodeGetParams(node))
        if int(params.func):
            (name,) = ok(driver.cuFuncGetName(params.func))
        else:
            (name,) = ok(driver.cuKernelGetName(params.kern))
        names[int(node)] = name.decode() if isinstance(name, bytes) else str(name)

    def upstream(node: int) -> set[int]:
        seen: set[int] = set()
        stack = list(deps[node])
        while stack:
            dep = stack.pop()
            if dep not in seen:
                seen.add(dep)
                stack.extend(deps[dep])
        return seen

    return names, {node: upstream(node) for node in names}


def test_captured_layers_share_the_workspace_in_order(layer):
    """Three gate/up launches recorded in one graph share one workspace: each
    pad chain (its pad-plane ``noisy_quant``, which scatters the staged record
    first) forks after everything the serving stream issued before it -- the
    previous launch's epilogue and the layer's tail."""
    from vllm_miner import lps

    up, down, id_map = layer
    capture = _capture_slot((up,))[0]
    tokens = 64
    x = torch.randn(tokens, _H, device="cuda").to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    ids = torch.rand(tokens, _EXPERTS, device="cuda").topk(_TOP_K, dim=1).indices.int()
    marker = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        for _ in range(3):
            # One layer stands in for three: forget that it already recorded
            # its launch in this graph (a layer records one per graph).
            lps.forget_recorded(a_prime.device)
            captured = lps.fork_captured_pad(up, capture, tokens)
            assert captured is not None and captured.down is None
            assert captured.mine(a_prime, x_scale, ids, id_map) is not None
            marker.sin_()  # the layer's tail and the attention after it
    names, upstream = _graph_kernels(graph)
    pads = [n for n, name in names.items() if "noisy" in name.lower()]
    epilogues = [n for n, name in names.items() if "_epilogue_kernel" in name]
    markers = [n for n, name in names.items() if "sin_kernel" in name]
    assert len(pads) == len(epilogues) == len(markers) == 3, sorted(set(names.values()))
    for later in (1, 2):
        assert epilogues[later - 1] in upstream[pads[later]]
        assert markers[later - 1] in upstream[pads[later]]
    graph.instantiate()
    _replay(graph)
    assert int(capture.tile_rows) == 3 * _credited_rows(up, ids, id_map)


def test_lps_reserve_covers_the_warm_up_and_a_capture(layer, monkeypatch):
    """``lps_reserve_bytes`` covers what LPS allocates after vLLM's profile
    run: the warm-up (workspaces, record staging, one launch per bucket) and
    one captured layer, from a cold start."""
    from test_runtime_gpu import _job
    from vllm_miner import graph_replay, lps, w2_lps
    from vllm_miner.job_prep import prepare_layer

    up, down, id_map = layer
    for state in (up, down):
        assert prepare_layer(state, _job()) is not None
    captures = _capture_slot((up, down))
    tokens = max(lps.DECODE_BUCKETS)
    x = torch.randn(tokens, _H, device="cuda").to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    ids = torch.rand(tokens, _EXPERTS, device="cuda").topk(_TOP_K, dim=1).indices.int()
    weights = torch.rand(tokens, _TOP_K, device="cuda")
    lps.reset()
    w2_lps.link(up, down)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    lps.warm_lps(up, id_map)
    assert lps.is_warm(up) and w2_lps.is_warm(up)
    _record(up, down, captures, a_prime, x_scale, ids, weights, id_map)
    torch.cuda.synchronize()
    used = torch.cuda.max_memory_allocated() - base
    # The reserve charges only layers admitted to mining in CUDA graphs.
    monkeypatch.setattr(graph_replay, "enabled", lambda: True)
    assert 0 < used <= lps.lps_reserve_bytes([up, down])


@pytest.mark.parametrize("slots", [256, 2048], ids=["row-peel", "block-peel"])
def test_serve_down_projects_each_routed_row_on_its_expert(layer, slots):
    """The unmined B2' serve of an expert-parallel rank's routing (routes to
    other ranks dropped, some local experts empty): every routed row is its
    expert's opened down projection of the row, to FP8 rounding."""
    from miner_base.prequant import PrequantMatrix
    from vllm_miner.moe import MoeRouting
    from vllm_miner.w2_lps import serve_down

    _, down, _ = layer
    g = torch.Generator(device="cuda").manual_seed(slots)
    counts = torch.randint(0, 2 * slots // (3 * _EXPERTS), (_EXPERTS,), generator=g, device="cuda")
    counts[torch.randperm(_EXPERTS, generator=g, device="cuda")[: _EXPERTS // 4]] = 0
    m_indptr = torch.zeros(_EXPERTS + 1, dtype=torch.int32, device="cuda")
    m_indptr[1:] = counts.cumsum(0)
    routed = int(m_indptr[-1])
    assert 0 < routed < slots
    routing = MoeRouting(
        _EXPERTS,
        _TOP_K,
        torch.zeros(routed, dtype=torch.int32, device="cuda"),
        m_indptr,
        counts.to(torch.int32),
        torch.zeros(routed, dtype=torch.int64, device="cuda"),
        torch.zeros(64, dtype=torch.uint8, device="cuda"),
    )
    hidden = torch.randn(slots, _I, device="cuda", generator=g).to(torch.bfloat16)
    out = serve_down(down, hidden, routing, slots // _TOP_K, global_experts=4 * _EXPERTS)

    w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    w2 = w2.view(_EXPERTS, _H, _I)
    rows, bounds = hidden.float().cpu(), m_indptr.tolist()
    want = torch.cat([rows[bounds[e] : bounds[e + 1]] @ w2[e].T for e in range(_EXPERTS)])
    got = out[:routed].float().cpu()
    rel = (got - want).norm(dim=1) / want.norm(dim=1)
    assert out.shape == (slots, _H)
    assert rel.max().item() < 0.08, rel.max().item()


def test_an_overflowing_expert_counts_its_dropped_routes(layer):
    """At 512 tokens an expert routing more rows than its 256-row block keeps
    the block's first rows; the routes past it add to the overflow word."""
    from vllm_miner import lps

    up, down, id_map = layer
    captures = _capture_slot((up, down))
    tokens = 512
    g = torch.Generator(device="cuda").manual_seed(17)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    scores = torch.rand(tokens, _EXPERTS, device="cuda", generator=g)
    scores[:, 0] = -1.0
    ids = scores.topk(_TOP_K, dim=1).indices.to(torch.int32)
    ids[:, 0] = 0  # every token routes expert 0: 512 routes for its 256-row block
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    graph, _, _ = _record(up, down, captures, a_prime, x_scale, ids, weights, id_map)
    before = sum(int(w) for w in lps._ROUTE_OVERFLOW.values())
    _replay(graph)
    _, dropped = _routed(ids, id_map)
    assert dropped == tokens - lps.PAD_ROWS
    assert sum(int(w) for w in lps._ROUTE_OVERFLOW.values()) - before == dropped


def _assert_hit_proves(signal, hit, job) -> None:
    """The graph winner check opens the frozen launch of ``hit`` (at the leaf
    its launch committed A at) and the proof built from its opening verifies."""
    from types import SimpleNamespace

    from miner_base.block_submission import create_proof
    from pearl_mining import (
        CERT_VERSION_PLAIN_FP8,
        IncompleteBlockHeader,
        verify_plain_proof_for_cert_version,
    )
    from vllm_miner.winners import WinnerCheckCallback

    openings = []
    manager = SimpleNamespace(
        get_mining_job=lambda: job,
        handle_submit_block=lambda opening, _job, timeout: openings.append(opening) or True,
    )
    check = WinnerCheckCallback(
        signal,
        SimpleNamespace(release=lambda: None),
        manager,
        graph=True,
    )
    check._handle_hit(hit)
    assert len(openings) == 1, f"the layer {hit.layer_id} hit was dropped"
    header = IncompleteBlockHeader.from_bytes(job.incomplete_header_bytes)
    proof = create_proof(openings[0], header, job.parent_header)
    accepted, message = verify_plain_proof_for_cert_version(CERT_VERSION_PLAIN_FP8, header, proof)
    assert accepted, message


def test_a_pad_plane_hit_freezes_and_proves(layer):
    """Under a job every tile wins, a replay's first hit is on a pad plane:
    the epilogue freezes that plane with its routing, and the winner check's
    opening of it (the 1024-byte leaf the job commits A at) verifies."""
    from test_runtime_gpu import _always_win_job, _job
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.lps import PAD_ROWS
    from vllm_miner.pipeline import hit_signal_for

    up, down, id_map = layer
    job = _always_win_job()
    for state in (up, down):
        prepare_layer(state, job)
    try:
        captures = _capture_slot((up, down))
        tokens = 64
        x = torch.randn(tokens, _H, device="cuda").to(torch.bfloat16)
        a_prime, x_scale = _unmined_rows(x)
        ids = torch.rand(tokens, _EXPERTS, device="cuda").topk(_TOP_K, dim=1).indices.int()
        weights = torch.rand(tokens, _TOP_K, device="cuda")
        graph, _, _ = _record(up, down, captures, a_prime, x_scale, ids, weights, id_map)
        signal = hit_signal_for(a_prime.device)
        signal.discard_hit()
        _replay(graph)
        hit = signal.take_owned_hit(moe_slot=captures[0].slot)
        assert hit is not None and hit.valid and hit.moe_launch is not None
        frozen = hit.moe_launch
        assert frozen.codes.shape[0] == PAD_ROWS
        assert frozen.m_indptr.tolist() == list(range(0, (_EXPERTS + 1) * PAD_ROWS, PAD_ROWS))
        _assert_hit_proves(signal, hit, job)
    finally:
        for state in (up, down):
            prepare_layer(state, _job())


@pytest.mark.parametrize("passes", [1, 2])
def test_pad_plane_hits_arrive_at_the_jobs_rate(layer, passes):
    """Under a job whose lottery a replay wins ~1/40 of the time, the captured
    LPS launch hits at that rate, each hit reported once under its own pad
    key. A graph that forwards the layer ``passes`` times per replay (an MTP
    drafter's passes, which all read the one record staged per replay)
    records the LPS launch once: the later passes serve unmined, so no pad plane
    is mined or credited twice."""
    from test_runtime_gpu import _job
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.pipeline import hit_signal_for, lottery_tile

    up, down, id_map = layer
    captures = _capture_slot((up, down))
    tokens = 64
    g = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    a_prime, x_scale = _unmined_rows(x)
    ids = torch.rand(tokens, _EXPERTS, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = ids.int()
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    per_pass = _credited_rows(up, ids, id_map)
    tile = lottery_tile(up)
    # Every routed tile's lottery evaluations (pad and real rows), per pass.
    evals = (per_pass + tokens * _TOP_K) // tile.rows * (up.lottery_n // tile.cols)
    replays, rate = 400, 1 / 40
    target = int(2**256 * rate / (evals * tile.rows * tile.cols * up.k))
    job = _job(target)
    for state in (up, down):
        prepare_layer(state, job)
    try:
        from vllm_miner import lps

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forked = [
                lps.fork_captured_pad(up, captures[0], tokens, down_capture=captures[1])
                for _ in range(passes)
            ]
            assert forked[0] is not None and forked[1:] == [None] * (passes - 1)
            launch = forked[0].mine(a_prime, x_scale, ids, id_map)
            forked[0].mine_down(launch, weights)
            lps.join_pad_stream(a_prime.device)
        signal = hit_signal_for(a_prime.device)
        signal.discard_hit()
        keys, hits = set(), 0
        for c in captures:
            c.tile_rows.zero_()
        for _ in range(replays):
            _replay(graph)
            hit = signal.take_owned_hit(moe_slot=captures[0].slot)
            if hit is not None:
                hits += 1
                keys.add(bytes(hit.commitment_hash_A))
            signal.discard_hit()
        assert int(captures[0].tile_rows) == replays * per_pass
        # Poisson(10): far below 40 with overwhelming probability; a hit re-reported or
        # a stale pad mined again shows up as a multiple of the rate or repeated keys.
        assert hits < 4 * replays * rate, hits
        assert len(keys) == hits
    finally:
        for state in (up, down):
            prepare_layer(state, _job())


def _record_moe_launch(up, capture, x, ids, bucket):
    from vllm_miner.pipeline import mine_moe_launch_captured

    # An eager launch first: it compiles the bucket's kernels outside the capture.
    mine_moe_launch_captured(up, bucket, x, ids, capture)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        c, routing = mine_moe_launch_captured(up, bucket, x, ids, capture)
    return graph, c, routing


def test_captured_moe_launch_credits_every_replay(layer):
    """A captured gate/up launch over BF16 rows (zero-padded to its bucket):
    every replay credits the routed experts' whole lottery tiles and rebuilds
    the routing from the router ids the graph then reads; its permuted output
    is the opened weights' projection of each routed token."""
    from miner_base.prequant import PrequantMatrix
    from test_runtime_gpu import _job
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.pipeline import lottery_tile

    up, _, _ = layer
    assert prepare_layer(up, _job()) is not None
    capture = _capture_slot((up,))[0]
    tokens, bucket = 48, 64
    g = torch.Generator(device="cuda").manual_seed(23)
    x = torch.randn(tokens, _H, device="cuda", generator=g).to(torch.bfloat16)
    ids = torch.rand(tokens, _EXPERTS, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = ids.int()
    graph, c, routing = _record_moe_launch(up, capture, x, ids, bucket)
    tile = lottery_tile(up).rows
    w13 = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    w13 = w13.view(_EXPERTS, 2 * _I, _H)
    for replay in range(2):
        capture.tile_rows.zero_()
        graph.replay()
        torch.cuda.synchronize()
        valid = routing.m_valid.cpu()
        assert int(capture.tile_rows) == int((valid // tile * tile).sum())
        indptr, tokens_of = routing.m_indptr.tolist(), routing.tokens.cpu().long()
        want = torch.cat(
            [
                x.float().cpu()[tokens_of[indptr[e] : indptr[e + 1]]] @ w13[e].T
                for e in range(_EXPERTS)
            ]
        )
        cos = torch.nn.functional.cosine_similarity(c.float().cpu().flatten(), want.flatten(), 0)
        assert cos.item() > 0.99, replay
        ids.copy_(ids.roll(1, dims=0))  # the next replay reads new routes


def test_a_captured_moe_launch_hit_freezes_and_proves(layer):
    """Under a job every tile wins, a captured launch's hit freezes its
    unpermuted planes and routing, and the winner check's opening verifies."""
    from test_runtime_gpu import _always_win_job, _job
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.pipeline import hit_signal_for

    up, _, _ = layer
    job = _always_win_job()
    prepare_layer(up, job)
    try:
        capture = _capture_slot((up,))[0]
        x = torch.randn(64, _H, device="cuda").to(torch.bfloat16)
        ids = torch.rand(64, _EXPERTS, device="cuda").topk(_TOP_K, dim=1).indices.int()
        graph, _, _ = _record_moe_launch(up, capture, x, ids, 64)
        signal = hit_signal_for(x.device)
        signal.discard_hit()
        graph.replay()
        torch.cuda.synchronize()
        hit = signal.take_owned_hit(moe_slot=capture.slot)
        assert hit is not None and hit.valid and hit.moe_launch is not None
        assert hit.layer_id == up.layer_id and hit.moe_launch.codes.shape[0] == 64
        _assert_hit_proves(signal, hit, job)
    finally:
        prepare_layer(up, _job())


_RANKS = 4  # the EP id map's global experts: this rank owns [_EXPERTS, 2 * _EXPERTS)


@pytest.fixture(scope="module")
def served_layer(layer):
    """Gate/up and down states as ``PearlFp8MoEMethod`` installs them: fused-SwiGLU
    gate/up rows interleaved, serving from B', EP global ids; linked, prepared
    and LPS-warmed under the identity and EP id maps. With the opened weights
    in checkpoint order (gate rows, then up rows). Under ``layer``'s settings."""
    from miner_base.prequant import PrequantMatrix
    from pearl_gemm.grouped_mixed_gemm import interleave_gate_up
    from test_runtime_gpu import _job
    from vllm_miner import lps, w2_lps
    from vllm_miner.job_prep import prepare_layer
    from vllm_miner.state import create_layer_state, register_state, unregister_state

    prefix = "model.layers.5.mlp.experts"
    common = {"experts": _EXPERTS, "top_k": _TOP_K, "serve_from_published_weights": True}
    common["global_experts"] = _RANKS * _EXPERTS
    torch.manual_seed(17)
    w13 = (torch.randn(_EXPERTS * 2 * _I, _H, dtype=torch.bfloat16) * 1.5).cuda()
    w2 = (torch.randn(_EXPERTS * _H, _I, dtype=torch.bfloat16) * 1.5).cuda()
    up = create_layer_state(prefix, w13, swiglu=True, **common)
    down = create_layer_state(w2_lps.down_name(prefix), w2, **common)
    for state in (up, down):
        register_state(state)
        assert prepare_layer(state, _job()) is not None
    w2_lps.link(up, down)
    for id_map in _id_maps().values():
        lps.warm_lps(up, id_map)
    order = interleave_gate_up(torch.arange(2 * _I).view(1, 2 * _I, 1)).view(-1)
    opened = PrequantMatrix(up.weight_cpu, up.weight_scale_cpu).open().float()
    opened = opened.view(_EXPERTS, 2 * _I, _H)[:, order.argsort()]
    opened_w2 = PrequantMatrix(down.weight_cpu, down.weight_scale_cpu).open().float()
    yield up, down, opened.cuda(), opened_w2.view(_EXPERTS, _H, _I).cuda()
    for state in (up, down):
        unregister_state(state)


def _id_maps() -> dict[str, torch.Tensor]:
    """Without EP the identity; under EP this rank's slice of the global experts
    (``PearlFp8MoEMethod._map_local_ids``). The last entry drops the route."""
    ep = torch.full((_RANKS * _EXPERTS + 1,), _EXPERTS, dtype=torch.int32)
    ep[_EXPERTS : 2 * _EXPERTS] = torch.arange(_EXPERTS, dtype=torch.int32)
    return {"local": _id_map(), "ep": ep.cuda()}


@pytest.mark.parametrize("tokens", [64, 256, 512])
@pytest.mark.parametrize("ids_kind", ["local", "ep", "remote"])
def test_the_captured_layer_serves_the_unmined_layer(served_layer, tokens, ids_kind):
    """On fused-SwiGLU states under EP ids, one graph records the layer twice
    (a decode step with an MTP drafter pass): the LPS launches, then the unmined
    serve the second forward declines to. The LPS output's error against the
    FP32 MoE stays within 1.1x the unmined B' serve's; a token without local routes,
    or a rank with none at all (``remote``), comes out zero and credits nothing."""
    from vllm_miner import lps
    from vllm_miner.fp8_moe import _serve_rows

    up, down, w13, w2 = served_layer
    id_map = _id_maps()["local" if ids_kind == "local" else "ep"]
    g = torch.Generator(device="cuda").manual_seed(tokens)
    a_prime, x_scale = _unmined_rows(torch.randn(tokens, _H, device="cuda", generator=g).bfloat16())
    choices = _EXPERTS if ids_kind == "local" else 2 * _EXPERTS
    ids = torch.rand(tokens, choices, device="cuda", generator=g).topk(_TOP_K, dim=1).indices
    ids = (ids + (2 * _EXPERTS if ids_kind == "remote" else 0)).int()
    ids[tokens - tokens // 8 :] = -1
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    local = id_map[ids.long()]

    def silu_mul(gate_up, _routing):
        gate, up_rows = gate_up.float().chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * up_rows).bfloat16()

    unmined = _serve_rows(up, down, a_prime, x_scale, weights, local, silu_mul)
    captures = _capture_slot((up, down))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = lps.fork_captured_pad(up, captures[0], tokens, down_capture=captures[1])
        mined = captured.mine_down(captured.mine(a_prime, x_scale, ids, id_map), weights)
        assert lps.fork_captured_pad(up, captures[0], tokens, down_capture=captures[1]) is None
        second = _serve_rows(up, down, a_prime, x_scale, weights, local, silu_mul)
        lps.join_pad_stream(a_prime.device)
    _replay(graph)
    assert torch.equal(second, unmined)
    assert not mined[(local == _EXPERTS).all(dim=1)].any()
    if ids_kind == "remote":
        assert not mined.any() and int(captures[0].tile_rows) == 0
        return
    x = a_prime.float() * x_scale[:, None]
    exact = torch.zeros(tokens, _H, device="cuda")
    for e in range(_EXPERTS):
        token, slot = (local == e).nonzero(as_tuple=True)
        gate_up = x[token] @ w13[e].T
        hidden = torch.nn.functional.silu(gate_up[:, :_I]) * gate_up[:, _I:]
        exact.index_add_(0, token, weights[token, slot, None] * (hidden @ w2[e].T))

    def rel(out):
        return ((out.float() - exact).norm() / exact.norm()).item()

    assert rel(unmined) < 0.1
    assert rel(mined) <= 1.1 * rel(unmined), (rel(mined), rel(unmined))
