"""Unmined EP dispatch: packed rows round-trip bit for bit and equal the grouped dispatch."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.moe,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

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
    from vllm_miner import dispatch_pack

    words = dispatch_pack.row_words(_H, _TOP_K, weights.dtype)
    out = torch.empty(x.shape[0], words, dtype=torch.int32, device=x.device)
    return dispatch_pack.quant_pack_rows(x, weights, ids, out)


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
    from vllm_miner import dispatch_pack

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
    from vllm_miner import dispatch_pack

    packed = _pack(*_operands(37, weight_dtype, torch.int64, 9))
    want = dispatch_pack.unpack_rows(packed, _H, _TOP_K, weight_dtype, torch.int32)
    got = dispatch_pack.packed_views(packed, _H, _TOP_K, weight_dtype)
    for g, w in zip(got, want, strict=True):
        assert _same(g.contiguous(), w)
        assert g.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()


def test_unpackable_operands_are_refused():
    from vllm_miner import dispatch_pack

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
    from vllm_miner import dispatch_pack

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
    from vllm_miner import dispatch_pack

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
