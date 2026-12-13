"""Opaque ``pearl::apply_linear`` torch custom op and eager MoE mining entry point.

When the worker captures CUDA graphs, mining runs only inside captured graphs
(``graph_replay``): eager forwards serve unmined, and a dense layer's captured
launch records the mined pipeline within its capture bounds.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from miner_utils import get_logger

from . import graph_replay
from .capture import (
    gpu_mining_producer,
    in_graph_setup_no_mining,
    mining_attempt,
    mining_launches_suspended,
)
from .settings import miner_settings, runtime_settings
from .state import JobContext, LayerState, fp8_fallback_gemm, lookup_state

if TYPE_CHECKING:
    from .moe import MoeRouting
    from .pipeline import MoeCapture, MoeOutput, PlanesInput

_LOGGER = get_logger(__name__)


def _eager_mining_blocked(state: LayerState, m_tokens: int) -> bool:
    return (
        not state.mineable
        or miner_settings().no_mining
        or graph_replay.enabled()
        or m_tokens < runtime_settings().min_mining_tokens
        or in_graph_setup_no_mining()
        or mining_launches_suspended()
    )


def _eager_bucket(state: LayerState, m_tokens: int) -> int | None:
    from .pipeline import pick_bucket, variant_ready

    settings = runtime_settings()
    bucket = pick_bucket(m_tokens)
    if bucket is None:
        _LOGGER.warning(
            f"{m_tokens} tokens exceeds the largest PEARL_M_BUCKETS entry "
            f"({settings.m_buckets[-1]}); such forwards serve without mining.",
        )
        return None
    if settings.warmup_compile and not variant_ready(bucket, state):
        return None
    return bucket


def _captured_admission(state: LayerState, m_tokens: int) -> tuple[int, JobContext] | None:
    """The ``(bucket, context)`` a captured dense launch records against, or None when the
    graph records the unmined path: only inside :func:`graph_replay.capture_window`, within
    the dense capture bounds, and at a variant warmup compiled."""
    if not graph_replay.in_capture_window() or not state.mineable or state.experts:
        return None
    from .pipeline import pick_bucket, variant_ready

    floor, ceiling = graph_replay.capture_bounds("dense")
    bucket = pick_bucket(m_tokens)
    if m_tokens < floor or bucket is None or bucket > ceiling:
        return None
    if not variant_ready(bucket, state):
        _LOGGER.warning(
            f"pipeline variant m={bucket}, n={state.n}, k={state.k} not compiled at capture; "
            f"this graph serves {state.layer_name} unmined."
        )
        return None
    with state.lock:
        ctx = state.job_ctx
    return None if ctx is None else (bucket, ctx)


def captured_moe_admission(
    state: LayerState, m_tokens: int, *, rows: bool = False
) -> tuple[int, JobContext] | None:
    """The ``(bucket, context)`` a captured MoE launch of ``m_tokens`` gathered rows records
    against, or None: inside :func:`graph_replay.capture_window` and the kind's bounds; the
    decode LPS launch in FULL graphs only, ``rows`` (gathered-row) launches also in PIECEWISE
    graphs at a compiled variant."""
    if not graph_replay.in_capture_window() or not state.mineable or not state.experts:
        return None
    if not rows and not graph_replay.recording_full_graph():
        return None
    from .pipeline import pick_bucket, variant_ready

    floor, ceiling = graph_replay.capture_bounds("moe_rows" if rows else "moe", state.layer_name)
    bucket = pick_bucket(m_tokens)
    if m_tokens < floor or bucket is None or bucket > ceiling:
        return None
    if rows and not variant_ready(bucket, state):
        _LOGGER.warning(
            f"pipeline variant m={bucket}, n={state.n}, k={state.k} not compiled at capture; "
            f"this graph serves {state.layer_name} unmined."
        )
        return None
    with state.lock:
        ctx = state.job_ctx
    return None if ctx is None else (bucket, ctx)


def _try_mine_captured(
    state: LayerState, x2d: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    admitted = _captured_admission(state, x2d.shape[0])
    if admitted is None:
        return None
    from .pipeline import mine_launch_captured

    bucket, ctx = admitted
    return mine_launch_captured(state, ctx, bucket, x2d.contiguous(), bias)


def _try_mine(
    state: LayerState, x2d: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    if torch.cuda.is_current_stream_capturing():
        return _try_mine_captured(state, x2d, bias)
    from .pipeline import run_mining_forward

    return _mine_eager(
        state,
        x2d.shape[0],
        lambda ctx, bucket: run_mining_forward(state, ctx, x2d.contiguous(), bias, bucket),
    )


def moe_launch_admissible(state: LayerState, m_tokens: int) -> bool:
    """Whether :func:`try_mine_moe` would record a captured launch over
    ``m_tokens`` gathered rows right now, judged on the host alone: what a
    caller checks before paying for the launch's input (the planes all-gather
    of an EP group)."""
    if not torch.cuda.is_current_stream_capturing():
        return False
    return _captured_moe_capture(state, m_tokens) is not None


def _captured_moe_capture(state: LayerState, m_tokens: int) -> "tuple[int, MoeCapture] | None":
    """The ``(bucket, capture)`` a captured gathered-row launch records with, or
    None (not admitted, or no freeze slot / tile counter primed that holds it)."""
    admitted = captured_moe_admission(state, m_tokens, rows=True)
    if admitted is None:
        return None
    from .pipeline import MoeCapture

    bucket, ctx = admitted
    capture = MoeCapture.primed(state, ctx)
    if capture is None or not capture.slot.fits(
        bucket, state.k, bucket * state.top_k, state.experts
    ):
        _LOGGER.warning(
            f"{state.layer_name}: no primed MoE freeze slot holds a {bucket}-row launch; "
            "this graph serves it unmined."
        )
        return None
    return bucket, capture


def prepare_moe_planes(state: LayerState, x: torch.Tensor, m_tokens: int) -> "PlanesInput | None":
    """This rank's rows ``x`` quantized to their committed planes, for an EP
    group's planes all-gather, when ``state`` would mine a captured launch of
    ``m_tokens`` gathered rows (:func:`moe_launch_admissible`); else None."""
    if x.shape[0] <= 0 or not moe_launch_admissible(state, m_tokens):
        return None
    from pearl_gemm import pre_quant, pre_quant_output_shapes

    from .pipeline import PlanesInput

    x2d = x.contiguous()
    codes_shape, scales_shape = pre_quant_output_shapes(*x2d.shape)
    codes = torch.empty(codes_shape, dtype=torch.int8, device=x.device)
    scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=x.device)
    pre_quant(x2d, codes, scales)
    return PlanesInput(codes, scales)


def try_mine_moe[T](
    state: LayerState,
    x2d: "torch.Tensor | PlanesInput",
    topk_ids: torch.Tensor,
    tail: "Callable[[MoeOutput, MoeRouting], T]",
) -> T | None:
    """Mine one MoE layer's first grouped GEMM when admissible; else return None.

    Under a capture: a launch over gathered real rows (kind ``moe_rows``; BF16
    rows or their committed planes, :class:`.pipeline.PlanesInput`) and its
    ``tail`` are recorded into the graph (``pipeline.mine_moe_launch_captured``);
    every replay rebuilds the routing on the device. In eager mode, the launch
    uses BF16 rows."""
    from .moe import topk_ids_shape_error
    from .pipeline import PlanesInput, run_mining_moe_forward

    planes = isinstance(x2d, PlanesInput)
    rows = x2d.codes if isinstance(x2d, PlanesInput) else x2d
    m_tokens = rows.shape[0]
    problem = topk_ids_shape_error(topk_ids, m_tokens, state.top_k)
    if problem is None and topk_ids.device != rows.device:
        problem = f"topk_ids on {topk_ids.device} but activations on {rows.device}"
    if problem is not None:
        _LOGGER.warning(f"{state.layer_name}: {problem}; serving this forward unmined")
        return None
    if torch.cuda.is_current_stream_capturing():
        admitted = _captured_moe_capture(state, m_tokens)
        if admitted is None:
            return None
        from .pipeline import mine_moe_launch_captured

        bucket, capture = admitted
        c, routing = mine_moe_launch_captured(state, bucket, x2d, topk_ids, capture)
        return tail(c, routing)
    if planes:
        raise ValueError("an eager MoE launch takes BF16 rows")
    x = rows
    return _mine_eager(
        state,
        m_tokens,
        lambda ctx, bucket: run_mining_moe_forward(
            state, ctx, x.contiguous(), topk_ids, bucket, tail=tail
        ),
    )


def _mine_eager[T](
    state: LayerState, m_tokens: int, launch: Callable[[JobContext, int], T | None]
) -> T | None:
    if _eager_mining_blocked(state, m_tokens):
        return None
    bucket = _eager_bucket(state, m_tokens)
    if bucket is None:
        return None

    from .job_prep import current_context, current_job

    try:
        with gpu_mining_producer() as admitted:
            if not admitted:
                return None
            with mining_attempt(state.weight.device) as attempt:
                if not attempt:
                    return None
                ctx = current_context(state, current_job())
                if ctx is None:
                    return None
                out = launch(ctx, bucket)
                attempt.mark_success(out is not None)
                return out
    except torch.cuda.OutOfMemoryError:
        _LOGGER.warning(
            f"mining OOM on {state.weight.device}; suspending device mining for "
            f"{runtime_settings().oom_cooldown_s}s while serving uses fallback",
        )
        return None
    except Exception as exc:
        state.disable_mining(f"deterministic forward failure ({type(exc).__name__})")
        return None


_LIB = torch.library.Library("pearl", "DEF")
_LIB.define("apply_linear(Tensor x, Tensor weight, Tensor? bias) -> Tensor")


def _validate_bf16_contract(x: torch.Tensor, bias: torch.Tensor | None) -> None:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"pearl::apply_linear requires bfloat16 activations, got {x.dtype}")
    if bias is not None and bias.dtype != torch.bfloat16:
        raise TypeError(f"pearl::apply_linear requires bfloat16 bias, got {bias.dtype}")


@torch.library.impl(_LIB, "apply_linear", "CUDA")
def _apply_linear_impl(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    _validate_bf16_contract(x, bias)
    state = lookup_state(weight)
    x2d = x.reshape(-1, x.shape[-1])
    if x2d.shape[1] != state.k or x2d.device != state.weight.device:
        raise ValueError(
            f"pearl::apply_linear expected (*, {state.k}) on {state.weight.device}, "
            f"got {tuple(x2d.shape)} on {x2d.device}"
        )

    out = _try_mine(state, x2d, bias)
    if out is None:
        out = _fallback(state, x2d, bias)
    return out.reshape(*x.shape[:-1], out.shape[-1])


def _fallback(state: LayerState, x2d: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """The unmined forward: the FP8 weight copy, else the published B'."""
    if state.w_fp8 is not None and state.w_fp8_scale is not None:
        return fp8_fallback_gemm(x2d, state.w_fp8, state.w_fp8_scale, bias, torch.bfloat16)
    if state.unmined_workspace is None:
        raise ValueError(f"pearl::apply_linear does not serve MoE layer {state.layer_name}")
    if not state.b_prime_published:
        # Load-time publication installs the FP8 copy when it cannot publish B'.
        raise RuntimeError(f"pearl::apply_linear: {state.layer_name} has no published B'")
    from .unmined_gemm import unmined_dense_forward

    return unmined_dense_forward(state, x2d, bias)


@torch.library.register_fake("pearl::apply_linear")
def _apply_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    _validate_bf16_contract(x, bias)
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
