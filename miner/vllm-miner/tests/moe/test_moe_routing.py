"""MoE routing on CUDA: ``count_routing``'s stable-sort routing table bit for bit (negative
router ids included), the routing ``route_tokens`` commits with it, the combine's and the
per-device caches' device checks, and the unmined EP dispatch's packed rows (round-trip bit for
bit, equal to the grouped dispatch)."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.moe,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routing kernels"),
]


def _sorted_table(ids: torch.Tensor, experts: int):
    columns = ids.shape[1]
    expert_of_slot, slots = torch.sort(ids.reshape(-1), stable=True)
    tokens = torch.div(slots, columns, rounding_mode="floor").to(torch.int32)
    arange = torch.arange(experts + 1, device=ids.device, dtype=expert_of_slot.dtype)
    m_indptr = torch.searchsorted(expert_of_slot, arange, out_int32=True)
    positions = torch.empty_like(slots, dtype=torch.int32)
    positions[slots] = torch.arange(slots.numel(), dtype=torch.int32, device=ids.device)
    return tokens, slots, m_indptr, m_indptr.diff(), positions


def _router(m: int, experts: int, global_experts: int, seed: int) -> torch.Tensor:
    """An EP rank's ``(m, 8)`` local ids: routes to other ranks' experts are
    the marker ``experts``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    top = torch.rand(m, global_experts, device="cuda", generator=g).topk(8, dim=1).indices
    return torch.where(top < experts, top, torch.full_like(top, experts)).to(torch.int32)


@pytest.mark.parametrize("experts", [8, 32, 33, 64])
@pytest.mark.parametrize("m", [1, 7, 300, 4096, 16384])
def test_count_routing_is_the_stable_sort_table(experts, m):
    from vllm_miner.moe.route_table import count_routing

    ids = _router(m, experts, max(256, experts), seed=m * 131 + experts)
    names = ("tokens", "slots", "m_indptr", "m_valid", "positions")
    for name, want, got in zip(
        names, _sorted_table(ids, experts), count_routing(ids, experts), strict=True
    ):
        assert want.dtype == got.dtype, name
        assert torch.equal(want, got), name


def test_count_routing_empty_table():
    from vllm_miner.moe.route_table import count_routing

    ids = torch.empty(0, 8, dtype=torch.int32, device="cuda")
    tokens, slots, m_indptr, m_valid, positions = count_routing(ids, 32)
    assert tokens.numel() == slots.numel() == positions.numel() == 0
    assert m_indptr.tolist() == [0] * 33 and m_valid.tolist() == [0] * 32


@pytest.mark.parametrize("experts", [32, 65])
def test_route_tokens_commits_the_sort_routing(experts):
    """``route_tokens`` (counting up to 64 experts, sorting past) builds the
    clamped ids' stable-sort table, the marker routes (other ranks' experts)
    last, and commits ``HR`` over the routed prefix and ``HO`` over the
    offsets."""
    from vllm_miner.moe.routing import _commit_u32, route_tokens

    ids = _router(2048, experts, 256, seed=7)
    ids[3, 0] = -5  # out of range: clamped onto expert 0
    ids[5, 1] = experts + 9  # out of range: clamped onto the marker
    key = torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda")
    routing = route_tokens(ids, experts, key)
    tokens, _, m_indptr, m_valid, _ = _sorted_table(ids.clamp(0, experts), experts)
    assert torch.equal(routing.tokens, tokens)
    assert torch.equal(routing.m_indptr, m_indptr) and torch.equal(routing.m_valid, m_valid)
    routed = int(m_indptr[-1])
    assert 0 < routed < tokens.numel()
    want = torch.empty(64, dtype=torch.uint8, device="cuda")
    _commit_u32(tokens[:routed], key, want[:32])
    _commit_u32(m_indptr[1:], key, want[32:])
    assert torch.equal(routing.commitments, want)


@pytest.mark.parametrize("chunk_size", [256, 1024])
def test_route_tokens_commits_at_the_launch_leaf(chunk_size):
    """The routing roots follow the launch's A leaf: ``commit_routing`` /
    ``hash_offsets`` at that leaf, over the routed prefix."""
    from miner_base.commitment import commit_routing, hash_offsets
    from miner_base.protocol import hash_id_for_leaf
    from vllm_miner.moe.routing import route_tokens

    ids = _router(300, 32, 256, seed=11)
    key = torch.randint(0, 256, (32,), dtype=torch.uint8, device="cuda")
    routing = route_tokens(ids, 32, key, chunk_size=chunk_size)
    hash_id = hash_id_for_leaf(chunk_size)
    key_bytes = bytes(key.cpu().tolist())
    routed = routing.tokens[: int(routing.m_indptr[-1])].tolist()
    hr = bytes(commit_routing(routed, key_bytes, hash_id).root)
    ho = hash_offsets(routing.m_indptr[1:].tolist(), key_bytes, hash_id)
    assert bytes(routing.commitments.cpu().tolist()) == hr + ho


@pytest.mark.parametrize("m", [1, 37, 512, 3000])
@pytest.mark.parametrize("experts", [4, 32, 64])
def test_negative_ids_are_dropped_routes(m, experts):
    """A -1 router id (a padding row's dropped route) groups with the dropped
    ids, last and in slot order, instead of indexing before its block's base."""
    from vllm_miner.moe.route_table import count_routing

    g = torch.Generator(device="cuda").manual_seed(m * 131 + experts)
    ids = torch.randint(0, experts + 1, (m, 8), device="cuda", generator=g, dtype=torch.int32)
    ids[torch.rand(m, 8, device="cuda", generator=g) < 0.3] = -1
    ids[: max(1, m // 4)] = -1
    got = count_routing(ids, experts)
    want = _sorted_table(torch.where(ids < 0, experts, ids), experts)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    positions = got[4]
    assert int(positions.min()) >= 0 and int(positions.max()) < m * 8


@pytest.mark.parametrize("experts", [0, -1, 65])
def test_count_routing_rejects_expert_counts_out_of_range(experts):
    from vllm_miner.moe.route_table import count_routing

    with pytest.raises(ValueError, match="experts"):
        count_routing(torch.zeros(4, 8, dtype=torch.int32, device="cuda"), experts)


def test_combine_rejects_out_on_another_device():
    from vllm_miner.moe.row_kernels import combine_committed_rows

    rows = torch.zeros(16, 64, dtype=torch.bfloat16, device="cuda")
    position = torch.zeros(2, 8, dtype=torch.int32, device="cuda")
    weights = torch.zeros(2, 8, dtype=torch.float32, device="cuda")
    limit = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.empty(2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cuda"):
        combine_committed_rows(rows, position, weights, limit, 8, out=out)


def test_indexless_cuda_device_keys_the_current_device():
    """``torch.device("cuda")`` and ``cuda:<current>`` share one per-device entry."""
    from vllm_miner.moe import decode_pad as lps
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    index = torch.cuda.current_device()
    try:
        assert lps.const_blocks(torch.device("cuda"), 4) is lps.const_blocks(
            torch.device("cuda", index), 4
        )
        dispatch_pack.allocate_staging(torch.device("cuda"), 64, 8, 1)
        assert dispatch_pack.staged_rows(torch.device("cuda", index), 1, 1, 32) is not None
    finally:
        lps._CONST_BLOCKS.clear()
        lps._ROUTE_OVERFLOW.clear()
        dispatch_pack.reset()


# --------------------------------------------------------------------------- #
# dispatch_pack: the unmined EP dispatch's packed rows
# --------------------------------------------------------------------------- #

_H, _TOP_K = 6144, 8


def _requires_sm100() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the CuTe quant_pack kernel is SM100-only")


def _operands(tokens: int, weight_dtype: torch.dtype, ids_dtype: torch.dtype, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(tokens, _H, device="cuda", generator=g)
    x = x * torch.rand(tokens, 1, device="cuda", generator=g).mul(60).exp2().mul(2**-40)
    x = x.to(torch.bfloat16)
    edges = (0.0, 1e-38, -448.0, 3e38)
    for row, value in enumerate(edges[: min(tokens, len(edges))]):
        x[row, ::7] = value
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g).to(weight_dtype)
    ids = torch.randint(-1, 256, (tokens, _TOP_K), device="cuda", generator=g).to(ids_dtype)
    return x, weights, ids


def _pack(x, weights, ids):
    from pearl_gemm.quant_pack import quant_pack_rows
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    words = dispatch_pack.row_words(_H, _TOP_K, weights.dtype)
    out = torch.empty(x.shape[0], words, dtype=torch.int32, device=x.device)
    return quant_pack_rows(x, weights, ids, out)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    )


def _vllm_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm import _custom_ops as ops

    if x.shape[0] == 0:
        return torch.empty(0, _H, dtype=torch.uint8, device=x.device), torch.empty(
            0, device=x.device
        )
    codes, scale = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    return codes.view(torch.uint8), scale.reshape(-1)


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_gathered_packed_rows_unpack_to_each_field_gathered(weight_dtype, ids_dtype):
    """Ranks of unequal sizes (zero included) pack their rows; the concatenation (an
    all-gather's output) unpacks to vLLM's per-token FP8 quant of each rank's activations and
    to the router fields, bit for bit, in their own dtypes; rows are 16-byte aligned."""
    _requires_sm100()
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    ranks = [_operands(n, weight_dtype, ids_dtype, seed) for seed, n in enumerate((20, 0, 7, 36))]
    for operands in ranks:
        assert dispatch_pack.packable(*operands)
    packed = [_pack(*operands) for operands in ranks]
    assert packed[0].shape[1] * 4 % 16 == 0
    codes, scale, weights, ids = dispatch_pack.unpack_rows(
        torch.cat(packed), _H, _TOP_K, weight_dtype, ids_dtype
    )
    quantized = [_vllm_quant(x) for x, _, _ in ranks]
    assert _same(codes, torch.cat([q[0] for q in quantized]))
    assert _same(scale, torch.cat([q[1] for q in quantized]))
    assert _same(weights, torch.cat([r[1] for r in ranks]))
    assert _same(ids, torch.cat([r[2] for r in ranks]))
    assert codes.is_contiguous() and scale.is_contiguous() and weights.is_contiguous()


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_packed_views_are_the_unpacked_fields(weight_dtype):
    """:func:`packed_views` reads the fields in place: the unpacked codes, scale and weights
    bit for bit, the ids as int32, all views of the rows."""
    _requires_sm100()
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    packed = _pack(*_operands(37, weight_dtype, torch.int64, 9))
    want = dispatch_pack.unpack_rows(packed, _H, _TOP_K, weight_dtype, torch.int32)
    got = dispatch_pack.packed_views(packed, _H, _TOP_K, weight_dtype)
    for g, w in zip(got, want, strict=True):
        assert _same(g.contiguous(), w)
        assert g.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()


def test_unpackable_operands_are_refused():
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    x, weights, ids = _operands(4, torch.float32, torch.int64, 1)
    assert not dispatch_pack.packable(x[:, :-1], weights, ids)
    assert not dispatch_pack.packable(x.float(), weights, ids)
    assert not dispatch_pack.packable(x, weights[:, :3].to(torch.bfloat16), ids[:, :3])


class _FakePyNccl:
    """vLLM's pynccl surface the packed gather uses: into a caller-owned output."""

    disabled = False

    def __init__(self, group) -> None:
        self.group, self.outputs = group, []

    def all_gather(self, output, input_tensor, stream=None):
        self.group.calls.append("pynccl")
        self.outputs.append(output.data_ptr())
        output.copy_(self.group.gather(input_tensor))

    def all_gatherv(self, output, input_tensor, sizes, stream=None):
        self.all_gather(output, input_tensor, stream)


class _FakeAllGatherGroup:
    """An EP group whose all-gather concatenates ``world`` copies of the caller's rows."""

    def __init__(self, world: int) -> None:
        self.world_size, self.rank_in_group, self.calls = world, 0, []
        self.device_communicator = SimpleNamespace(pynccl_comm=_FakePyNccl(self))

    def gather(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t] * self.world_size)

    def all_gatherv(self, inputs, dim=0, sizes=None):
        self.calls.append(1 if isinstance(inputs, torch.Tensor) else len(inputs))
        if isinstance(inputs, torch.Tensor):
            return self.gather(inputs)
        return [self.gather(t) for t in inputs]


@pytest.fixture
def ag_rs_ep(monkeypatch):
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager

    group = _FakeAllGatherGroup(3)
    manager = object.__new__(AgRsAll2AllManager)
    monkeypatch.setattr(manager, "_get_comm_group", lambda is_sp: group, raising=False)
    monkeypatch.setattr(manager, "_get_sizes", lambda n, g: [n] * g.world_size, raising=False)
    ep = SimpleNamespace(
        device_communicator=SimpleNamespace(all2all_manager=manager),
        dispatch=lambda *a, **k: manager.dispatch(*a, **k),
    )
    return ep, manager, group


@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_packed_unmined_dispatch_matches_the_grouped_dispatch(monkeypatch, ag_rs_ep, ids_dtype):
    """Under vLLM's all-gather all-to-all, one pynccl all-gather of packed rows into the
    device's persistent staging (the same buffer every call), whose unpacked fields equal bit
    for bit what the grouped four-tensor dispatch returns; without the staging, past the
    per-rank token cap or under another all-to-all backend the grouped dispatch runs."""
    _requires_sm100()
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    ep, manager, group = ag_rs_ep
    g = torch.Generator(device="cuda").manual_seed(3)
    tokens = 20
    x = (torch.randn(tokens, _H, device="cuda", generator=g) * 3).to(torch.bfloat16)
    weights = torch.rand(tokens, _TOP_K, device="cuda", generator=g)
    ids = torch.randint(0, 256, (tokens, _TOP_K), device="cuda", generator=g).to(ids_dtype)

    dispatch_pack.reset()
    grouped = dispatch_pack.dispatch_unmined(ep, x, weights, ids, False)
    assert group.calls == [4]
    group.calls.clear()
    dispatch_pack.allocate_staging(x.device, _H, _TOP_K, 3)
    recv = dispatch_pack._STAGING[x.device.index or 0][1]
    packed = dispatch_pack.dispatch_unmined(ep, x, weights, ids, False)
    dispatch_pack.dispatch_unmined(ep, x, weights, ids, False)
    assert group.calls == ["pynccl", "pynccl"]
    assert group.device_communicator.pynccl_comm.outputs == [recv.data_ptr()] * 2
    group.calls.clear()
    for got, want in zip(packed, grouped, strict=True):
        assert _same(got, want)

    monkeypatch.setattr(dispatch_pack, "MAX_TOKENS", tokens - 1)
    dispatch_pack.dispatch_unmined(ep, x, weights, ids, False)
    assert group.calls == [4]

    monkeypatch.setattr(dispatch_pack, "MAX_TOKENS", 512)
    other = SimpleNamespace(
        device_communicator=SimpleNamespace(all2all_manager=object()),
        dispatch=lambda *a, **k: manager.dispatch(*a, **k),
    )
    dispatch_pack.dispatch_unmined(other, x, weights, ids, False)
    assert group.calls == [4, 4]


def test_packed_dispatch_into_a_launch_source_returns_views_of_it(ag_rs_ep):
    """With ``into`` naming rows (a captured LPS launch's source) the gather lands there and
    the four operands are strided views of it, ids as int32."""
    _requires_sm100()
    from vllm_miner.moe import ep_dispatch as dispatch_pack

    ep, _, group = ag_rs_ep
    x, weights, ids = _operands(12, torch.float32, torch.int64, 5)
    dispatch_pack.allocate_staging(x.device, _H, _TOP_K, 3)
    words = dispatch_pack.row_words(_H, _TOP_K, weights.dtype)
    source = torch.empty(64, words, dtype=torch.int32, device="cuda")

    def into(tokens, words):
        return source[:tokens].view(tokens, words)

    codes, got_weights, got_ids, scale = dispatch_pack.dispatch_unmined(
        ep, x, weights, ids, False, into=into
    )
    assert group.device_communicator.pynccl_comm.outputs == [source.data_ptr()]
    for view in (codes, got_weights, got_ids, scale):
        assert view.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
    want_codes, want_scale = _vllm_quant(x)
    assert _same(codes.contiguous(), torch.cat([want_codes] * 3))
    assert _same(scale.contiguous(), torch.cat([want_scale] * 3))
    assert _same(got_weights.contiguous(), torch.cat([weights] * 3))
    assert torch.equal(got_ids, torch.cat([ids] * 3).to(torch.int32))
