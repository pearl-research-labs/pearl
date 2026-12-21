"""``PearlFp8MoEMethod``'s unmined serve on GPU: the B' serve of real gate/up and B2' states
against the opened weights' MoE, and ``decode_pad_down.quantize_down_rows`` (the serve's B2' operands, by
row and in prefill-sized peel blocks, from bf16 or FP8 group-scaled rows)."""

import pytest
import torch
from _moe_layers import (
    MOE_PREFIX,
    bare_method,
    drop_moe_layer,
    make_moe_layer,
    moe_reference,
    open_moe_weights,
    sm100,
)

_EXPERTS, _TOP_K, _H, _I = 32, 8, 2048, 2048

gpu = pytest.mark.skipif(not sm100(), reason="the B2' down serve is SM100-only")


@pytest.fixture(scope="module")
def served_layer():
    """A fused-SwiGLU layer's gate/up and B2' states on GPU, B' published for a job, as
    ``PearlFp8MoEMethod`` installs them; and the opened checkpoint-order weights."""
    from vllm_miner.moe import decode_pad_down

    up, down = make_moe_layer(
        MOE_PREFIX,
        seed=11,
        experts=_EXPERTS,
        hidden=_H,
        inter=_I,
        swiglu=True,
        global_experts=4 * _EXPERTS,
    )
    yield (up, down, *open_moe_weights(up, down, swiglu=True))
    drop_moe_layer(up, down)
    decode_pad_down.reset()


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
    from vllm_miner.moe.fp8_method import _serve_rows

    a_prime, x_scale = _unmined_rows(x)
    return _serve_rows(up, down, a_prime, x_scale, weights, ids, None)


def _fp8_rows(rows: torch.Tensor) -> torch.Tensor:
    """``rows`` through per-row FP8 quantization (the stock FP8 GEMM's operands), dequantized."""
    scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
    return (rows / scale).to(torch.float8_e4m3fn).float() * scale


@gpu
@pytest.mark.parametrize("tokens", [1, 64, 512, 4096])
def test_the_unmined_serve_is_the_opened_weights_moe(served_layer, tokens):
    """The B' serve of gathered FP8 rows is the opened weights' MoE of this rank's routes in
    a stock per-token FP8 MoE's error class (as the dense B' fallback is): dropped routes (other ranks' experts) contribute nothing, and a
    token with no local route comes out exactly zero."""
    up, down, w13, w2 = served_layer
    x, ids, weights = _routed(tokens, tokens, dropped=0.1)
    out = _serve(up, down, x, ids, weights)
    exact = moe_reference(w13, w2, x, ids, weights)
    # A stock per-token FP8 MoE: every GEMM operand through per-row FP8.
    stock = moe_reference(w13, w2, x, ids, weights, quant=_fp8_rows)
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
    from vllm_miner.moe import fp8_method

    up, down, _, _ = served_layer
    x, ids, weights = _routed(3000, 3)
    whole = _serve(up, down, x, ids, weights)
    spans = [slice(0, 1000), slice(1000, 2100), slice(2100, 3000)]
    alone = torch.cat([_serve(up, down, x[s], ids[s], weights[s]) for s in spans])
    monkeypatch.setattr(fp8_method, "_serve_spans", lambda m: spans)
    split = _serve(up, down, x, ids, weights)
    assert torch.equal(split, alone)
    assert ((split.float() - whole.float()).norm() / whole.float().norm()) < 1e-2


@gpu
@pytest.mark.parametrize("tokens", [64, 512])
def test_the_unmined_serve_replays_bit_identically_in_a_graph(served_layer, tokens):
    """The serve records into a CUDA graph (nothing reads the device on the host) and each
    replay of new inputs reproduces the eager serve of them."""
    from vllm_miner.moe.fp8_method import _serve_rows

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
    from vllm_miner.b_side.proof_rows import BlockFp8Rows

    torch.manual_seed(2)
    data = (torch.randn(2, 256, 384, device="cuda") * 100).to(torch.float8_e4m3fn)
    scale = torch.rand(2, 2, 3, device="cuda") * 1e-2 + 1e-3
    kept = data.clone(), scale.clone()
    for ue8m0 in (False, True):
        method = bare_method(monkeypatch)
        monkeypatch.setattr(method, "_uses_ue8m0_weight_requant", lambda u=ue8m0: u)
        out = method._served_bf16(data, scale)
        want_data, want_scale = data.flatten(0, 1).clone(), scale.flatten(0, 1).clone()
        if ue8m0:
            requant_weight_ue8m0_inplace(want_data, want_scale, block_size=[128, 128])
        assert torch.equal(out, BlockFp8Rows(want_data, want_scale, 128, 128)[0:512])
        assert torch.equal(data.view(torch.uint8), kept[0].view(torch.uint8))
        assert torch.equal(scale, kept[1])


# --------------------------------------------------------------------------- #
# decode_pad_down.quantize_down_rows: the serve's B2' operands
# --------------------------------------------------------------------------- #

_R = 32  # down rows' ``R``


def _operands(slots: int):
    return (
        torch.full((slots, _I), 7, dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn),
        torch.full((slots, 2 * _R), 3.0, dtype=torch.bfloat16, device="cuda"),
        torch.full((slots,), 5.0, dtype=torch.bfloat16, device="cuda"),
    )


class TestQuantizeDownRows:
    pytestmark = [
        pytest.mark.gpu,
        pytest.mark.moe,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ]

    @pytest.mark.parametrize(("slots", "routed"), [(1024, 1024), (2048, 1500), (4096, 63)])
    def test_blocked_peel_writes_the_row_peels_codes_and_scales(self, slots, routed):
        """Codes and ``alpha`` are the per-row kernel's bytes; the peel is the
        same exact e4m3 products summed in another fp32 order (within one bf16
        ulp); rows at or past the routed count are not written."""
        from vllm_miner.moe.decode_pad_down import quantize_down_rows

        torch.manual_seed(slots + routed)
        f2 = (torch.randn(_R, _I, device="cuda") * 8).to(torch.float8_e4m3fn)
        x = (torch.randn(slots, _I, device="cuda") * 2).to(torch.bfloat16)
        end = torch.tensor([routed], dtype=torch.int32, device="cuda")
        rows, blocked = _operands(slots), _operands(slots)
        quantize_down_rows(x, end, f2, rows)
        quantize_down_rows(x, end, f2, blocked, block_peel=True)
        assert torch.equal(blocked[0].view(torch.uint8), rows[0].view(torch.uint8))
        assert torch.equal(blocked[2], rows[2])
        got, want = blocked[1][:routed].float(), rows[1][:routed].float()
        assert torch.equal(got[:, :_R], want[:, :_R])
        # Both sum the same exact products in fp32: apart from one bf16 ulp of the
        # larger magnitude, they differ by fp32 accumulation over sum |a_k f_k|.
        _, exponent = torch.frexp(torch.maximum(got[:, _R:].abs(), want[:, _R:].abs()))
        ulp = torch.ldexp(torch.ones_like(got[:, _R:]), exponent - 8)
        magnitude = rows[0][:routed].float().abs() @ f2.float().abs().T
        assert ((got[:, _R:] - want[:, _R:]).abs() <= ulp + magnitude * 2.0**-20).all()
        for out, fresh in zip(blocked, _operands(slots), strict=True):
            assert torch.equal(out[routed:].view(torch.uint8), fresh[routed:].view(torch.uint8))

    @pytest.mark.parametrize("block_peel", [False, True], ids=["row-peel", "blocked-peel"])
    @pytest.mark.parametrize(("slots", "routed"), [(1024, 1024), (4096, 2900)])
    def test_group_scaled_fp8_rows_are_their_bf16_rows(self, slots, routed, block_peel):
        """FP8 SwiGLU codes with 1x128 FP32 group scales (``x_scale``) give the
        bytes their dequantized bf16 rows give: codes, peel and ``alpha``, rows
        past the routed count unwritten."""
        from vllm_miner.moe.decode_pad_down import quantize_down_rows

        torch.manual_seed(slots + routed)
        f2 = (torch.randn(_R, _I, device="cuda") * 8).to(torch.float8_e4m3fn)
        codes = (torch.randn(slots, _I, device="cuda") * 100).to(torch.float8_e4m3fn)
        scales = torch.rand(slots, _I // 128, device="cuda") * 1e-2 + 1e-4
        bf16 = (codes.float() * scales.repeat_interleave(128, dim=1)).to(torch.bfloat16)
        end = torch.tensor([routed], dtype=torch.int32, device="cuda")
        want, got = _operands(slots), _operands(slots)
        quantize_down_rows(bf16, end, f2, want, block_peel=block_peel)
        quantize_down_rows(codes, end, f2, got, block_peel=block_peel, x_scale=scales)
        for g, w in zip(got, want, strict=True):
            assert torch.equal(g.view(torch.uint8), w.view(torch.uint8))
        for out, fresh in zip(got, _operands(slots), strict=True):
            assert torch.equal(out[routed:].view(torch.uint8), fresh[routed:].view(torch.uint8))

    def test_misshaped_group_scales_are_refused(self):
        from vllm_miner.moe.decode_pad_down import quantize_down_rows

        codes = torch.zeros(64, _I, device="cuda").to(torch.float8_e4m3fn)
        f2 = torch.zeros(_R, _I, device="cuda").to(torch.float8_e4m3fn)
        end = torch.tensor([64], dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="group scales"):
            quantize_down_rows(
                codes, end, f2, _operands(64), x_scale=torch.ones(64, 3, device="cuda")
            )

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="the CuTe down rows are SM100-only",
    )
    def test_cute_and_triton_down_rows_share_codes_and_scale_at_every_bf16_amax(self):
        """The captured launch's CuTe down rows (early start and folded weights, as
        ``decode_pad_down`` launches them) and the serve's Triton rows give the same codes for a row
        of every non-negative finite bf16 amax, and the CuTe row scale (scale times a unit
        weight) is vLLM's dynamic per-token scale (``silu(88) * u`` is ``88 u`` in fp32: the
        row's amax spans the bf16 grid through ``u``)."""
        pytest.importorskip("vllm._custom_ops")
        from pearl_gemm.down_rows import DownRowsEarly, DownRowsFoldWeight, down_rows
        from vllm import _custom_ops as vllm_ops
        from vllm_miner.moe.decode_pad_down import quantize_down_rows

        u = (
            torch.arange(1 << 15, dtype=torch.int32, device="cuda")
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        u = u[u.isfinite()]
        u = torch.cat([u, u[: (-u.numel()) % 128]])
        rows = u.numel()
        gate_up = torch.zeros(rows, 2 * _I, dtype=torch.bfloat16, device="cuda")
        gate_up[:, 0] = 88.0
        gate_up[:, _I] = u
        hidden = torch.empty(rows, _I, dtype=torch.bfloat16, device="cuda")
        torch.ops._C.silu_and_mul(hidden, gate_up)
        end = torch.tensor([rows], dtype=torch.int32, device="cuda")
        f2 = torch.zeros(_R, _I, device="cuda").to(torch.float8_e4m3fn)
        want = _operands(rows)
        quantize_down_rows(hidden, end, f2, want)
        got = _operands(rows)
        # The gate/up launch's side of the early protocol: every 256-row group's tiles
        # stored and the tables published.
        i32 = {"dtype": torch.int32, "device": "cuda"}
        group_rows = torch.full((-(-rows // 256),), 256, **i32)
        group_rows[-1] = rows - 256 * (group_rows.numel() - 1)
        early = DownRowsEarly(
            stored=3 * ((group_rows + 127) // 128),
            tables=torch.full((1,), group_rows.numel(), **i32),
            store_rows=group_rows,
            done=torch.zeros(1, **i32),
            w13_n_tiles=3,
        )
        # Row r is token r // 8's choice r % 8, at weight 1.
        arange = torch.arange(rows, **i32)
        fold = DownRowsFoldWeight(
            arange // 8,
            arange.view(-1, 8),
            torch.ones(rows // 8, 8, dtype=torch.float32, device="cuda"),
            torch.zeros(rows, dtype=torch.float32, device="cuda"),
        )
        down_rows(
            gate_up, end, arange, (got[0], got[2]),
            interleave=0, pdl=True, early=early, fold_weight=fold,
        )  # fmt: skip
        torch.cuda.synchronize()
        assert torch.equal(got[0].view(torch.uint8), want[0].view(torch.uint8))
        _, scale = vllm_ops.scaled_fp8_quant(hidden, use_per_token_if_dynamic=True)
        differ = fold.row_scale.view(torch.int32) != scale.reshape(-1).view(torch.int32)
        differ = differ.nonzero().flatten()
        assert not differ.numel(), (differ.numel(), hidden[differ[:4], 0].tolist())
