"""Per-forward A-side pipeline: pre_quant -> tensor_hash_plus_stats -> noisy_quant -> (grouped_)mixed_gemm."""

import math
import queue
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from miner_base.async_loop_manager import AsyncLoopManager, MiningLaunchDecision
from miner_base.protocol import Device, local_device
from miner_utils import get_logger

from . import graph_replay
from .capture import (
    cuda_device_index,
    mining_launches_suspended,
    mining_producer_admission_open,
    register_mining_completion,
    report_device_oom,
)
from .graph_config import GRAPH_REPLAY
from .mining_config import (
    LotteryTileSpec,
    activation_commit_leaf,
    effective_work_per_matmul,
    max_mineable_k,
    mining_configuration,
    select_tile,
)
from .moe import MoeLaunch, MoeRouting, round_robin_routing, route_tokens
from .runtime import get_async_manager, try_get_async_manager
from .settings import runtime_settings
from .state import (
    JobContext,
    LayerBuffers,
    LayerState,
    all_states,
    device_config_name,
    tuned,
    with_committed_leaf,
)
from .zero_pad import _ZERO_SCALE_BITS

if TYPE_CHECKING:
    from miner_base.protocol import MiningConfiguration
    from pearl_gemm import HitSignal, MoeFreezeSlot

type WinnerCallbackFactory = Callable[..., Callable[[], None]]
# A mined MoE launch's gate/up output: BF16 rows, or a fused-SwiGLU launch's FP8
# codes with their 1x128 group scales.
type MoeOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
type MoeTail = Callable[[MoeOutput, MoeRouting], object]

_LOGGER = get_logger(__name__)

_ready_variants: set[tuple[int, int, int, int, int]] = set()
_failed_variants: set[tuple[int, int, int, int, int]] = set()
_variant_lock = threading.Lock()

_HIT_SIGNALS: dict[int, "HitSignal"] = {}
_hit_signal_lock = threading.Lock()
_completion_cond = threading.Condition()
_worker_lock = threading.Lock()
_pending_completions_count = 0
_completion_thread: threading.Thread | None = None
_MAX_COMPLETION_QUEUE = 256


class LeasePool:
    """Thread-safe bounded counter for in-flight completion and winner-check leases."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._lock = threading.Lock()
        self._held = 0

    def try_acquire(self, limit: int) -> bool:
        with self._lock:
            if self._held >= limit:
                return False
            self._held += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._held <= 0:
                raise RuntimeError(f"{self._name} lease underflow")
            self._held -= 1

    def held(self) -> int:
        with self._lock:
            return self._held


_COMPLETION_LEASES = LeasePool("mining completion")
WINNER_LEASES = LeasePool("winner-check")


def completions_idle() -> bool:
    with _completion_cond:
        return _pending_completions_count == 0


def wait_for_mining_continuations_idle(timeout: float) -> bool:
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError(f"timeout must be finite and non-negative, got {timeout!r}")
    with _completion_cond:
        return _completion_cond.wait_for(lambda: _pending_completions_count == 0, timeout)


class _CompletionToken:
    def __init__(self) -> None:
        self.done = threading.Event()

    def query(self) -> bool:
        return self.done.is_set()


@dataclass(frozen=True)
class _CompletionWork:
    event: torch.cuda.Event
    callback: Callable[[], None]
    release: Callable[[], None]
    token: _CompletionToken
    manager: AsyncLoopManager | None = None
    credited_hashes: int | Callable[[], int] = 0
    state: LayerState | None = None
    device: torch.device | None = None
    holds_completion_lease: bool = False


_completion_queue: queue.Queue[_CompletionWork] = queue.Queue(maxsize=_MAX_COMPLETION_QUEUE)


def _noop() -> None:
    pass


def _run_completion_work(work: _CompletionWork) -> None:
    global _pending_completions_count
    callback_entered = False
    try:
        work.event.synchronize()
        credited = (
            work.credited_hashes() if callable(work.credited_hashes) else work.credited_hashes
        )
        if work.manager is not None and credited:
            work.manager.increment_credited_hashes(credited)
        callback_entered = True
        work.callback()
    except BaseException as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError) and work.device is not None:
            report_device_oom(work.device)
        elif work.state is not None:
            work.state.disable_mining(
                f"asynchronous launch completion failed ({type(exc).__name__})"
            )
        _LOGGER.opt(exception=True).warning("mining completion callback crashed")
    finally:
        try:
            if not callback_entered:
                work.release()
        except BaseException:
            _LOGGER.opt(exception=True).warning("mining completion release callback crashed")
        finally:
            if work.holds_completion_lease:
                _COMPLETION_LEASES.release()
            with _completion_cond:
                _pending_completions_count -= 1
                _completion_cond.notify_all()
            work.token.done.set()


def _completion_worker() -> None:
    while True:
        _run_completion_work(_completion_queue.get())


def _ensure_completion_worker_started() -> None:
    global _completion_thread
    with _worker_lock:
        if _completion_thread is not None:
            if not _completion_thread.is_alive():
                raise RuntimeError("mining completion worker stopped unexpectedly")
            return
        thread = threading.Thread(target=_completion_worker, name="mining-completion", daemon=True)
        thread.start()
        _completion_thread = thread


def _start_launch_completion(
    event: torch.cuda.Event,
    callback: Callable[[], None],
    release: Callable[[], None],
    *,
    manager: AsyncLoopManager | None = None,
    credited_hashes: int | Callable[[], int] = 0,
    state: LayerState | None = None,
    device: torch.device | None = None,
    holds_completion_lease: bool = False,
) -> None:
    global _pending_completions_count
    with _completion_cond:
        _pending_completions_count += 1
    token = _CompletionToken()
    work = _CompletionWork(
        event=event,
        callback=callback,
        release=release,
        token=token,
        manager=manager,
        credited_hashes=credited_hashes,
        state=state,
        device=device,
        holds_completion_lease=holds_completion_lease,
    )
    try:
        register_mining_completion(token)
        _completion_queue.put_nowait(work)
    except BaseException as exc:
        _LOGGER.warning(
            f"mining completion publication failed ({type(exc).__name__}); running synchronously"
        )
        _run_completion_work(work)


def hit_signal_for(device: torch.device) -> "HitSignal":
    """One persistent hit signal per CUDA device, sized for the full protocol-legal domain."""
    from pearl_gemm import HitSignal, HitSignalConfig

    index = cuda_device_index(device)
    max_m = graph_replay.hit_signal_rows(runtime_settings().m_buckets)
    max_k = max_mineable_k()
    signal = _HIT_SIGNALS.get(index)
    if signal is not None:
        if signal.cfg.max_m < max_m or signal.cfg.max_k < max_k:
            raise RuntimeError(
                f"mining hit signal capacity={signal.cfg} is below "
                f"configured capacity=({max_m}, {max_k})"
            )
        return signal

    with _hit_signal_lock:
        signal = _HIT_SIGNALS.get(index)
        if signal is None:
            with torch.inference_mode(False):
                signal = HitSignal(HitSignalConfig(max_m=max_m, max_k=max_k), device=device)
            _HIT_SIGNALS[index] = signal
        return signal


def mining_buckets() -> tuple[int, ...]:
    """Padded launch row counts: the graph buckets when mining runs in captured
    graphs, else the configured eager buckets."""
    return GRAPH_REPLAY.buckets if graph_replay.enabled() else runtime_settings().m_buckets


def reserve_hit_signals() -> None:
    """Allocate every mining device's persistent hit signal before CUDA-graph
    capture: graphs keep the signal's address, and one allocated inside a
    capture would live in the graph's private pool."""
    devices = {cuda_device_index(state.weight.device) for state in all_states() if state.mineable}
    for index in sorted(devices):
        hit_signal_for(torch.device("cuda", index))


def pick_bucket(m_tokens: int) -> int | None:
    for bucket in mining_buckets():
        if m_tokens <= bucket:
            return bucket
    return None


def lottery_tile(state: LayerState) -> LotteryTileSpec:
    tile = select_tile(state.lottery_n, state.k, device=state.committed_device)
    if tile is None:
        raise RuntimeError(
            f"{state.layer_name}: no lottery tile for n_e={state.lottery_n}, k={state.k}"
        )
    return tile


def moe_launch_credit(state: LayerState, expert_rows: Sequence[int]) -> int:
    """Credited effective work for an MoE launch's whole per-expert lottery tiles."""
    tile = lottery_tile(state)
    rows = sum(int(count) // tile.rows for count in expert_rows) * tile.rows
    if not rows:
        return 0
    return effective_work_per_matmul(rows, state.lottery_n, state.k, device=state.committed_device)


class _DeferredMoeCredit:
    """Non-blocking pinned D2H copy of per-expert counts, reduced after event completion."""

    def __init__(self, state: LayerState, m_valid: torch.Tensor) -> None:
        self.state = state
        self.counts = torch.empty_like(m_valid, device="cpu", pin_memory=True)
        self.counts.copy_(m_valid, non_blocking=True)

    def __call__(self) -> int:
        return moe_launch_credit(self.state, self.counts.tolist())


class _StepCredit:
    """One serving step's replay credit, readable once its event completed:
    the dense launches' drained manifest credit plus the exact credit of the
    captured MoE launches replayed since the last drain.

    Each MoE replay's epilogue added its whole-tile rows (the rows
    :func:`moe_launch_credit` counts) to its layer's device counter; credit
    is linear in rows, so one reduction per layer covers every replay.
    """

    def __init__(self, dense: int, moe_rows: "graph_replay.MoeTileRows | None") -> None:
        self.dense = dense
        self.moe_rows = moe_rows

    def __call__(self) -> int:
        from .state import lookup_state_by_layer_id

        credited = self.dense
        drained = self.moe_rows
        if drained is None:
            return credited
        for layer_id, rows in zip(drained.layer_ids, drained.rows.tolist(), strict=True):
            if not rows or layer_id not in drained.creditable:
                continue
            try:
                state = lookup_state_by_layer_id(layer_id)
            except RuntimeError:
                continue
            credited += effective_work_per_matmul(
                rows, state.lottery_n, state.k, device=state.committed_device
            )
        return credited


def _variant_key(m_bucket: int, state: LayerState) -> tuple[int, int, int, int, int]:
    return (m_bucket, state.n, state.k, state.experts, state.top_k)


def variant_ready(m_bucket: int, state: LayerState) -> bool:
    with _variant_lock:
        return _variant_key(m_bucket, state) in _ready_variants


def _mixed_gemm_record_is_legal(m: int, n: int, k: int, kwargs: dict, *, device: Device) -> bool:
    from pearl_gemm import default_mixed_gemm_config, validate_mixed_gemm_config

    tile = select_tile(n, k, device=device)
    if tile is None:
        return False
    if kwargs.get("ltile_cols", tile.cols) != tile.cols:
        return False
    if kwargs.get("ltile_rows", tile.rows) != tile.rows:
        return False
    try:
        config = replace(
            default_mixed_gemm_config(),
            **{**kwargs, "ltile_cols": tile.cols, "ltile_rows": tile.rows},
        )
        validate_mixed_gemm_config(m, n, k, config)
    except (TypeError, ValueError):
        return False
    return True


@lru_cache(maxsize=256)
def _configs(
    config_name: str,
    m: int,
    n: int,
    k: int,
    *,
    device: Device | None = None,
    a_leaf: int | None = None,
):
    from pearl_gemm import (
        PreQuantConfig,
        TensorHashConfig,
        default_mixed_gemm_config,
        default_noisy_quant_config,
        tensor_hash_plus_stats_record_is_legal,
        validate_mixed_gemm_config,
        validate_noisy_quant_config,
    )
    from pearl_gemm.autotune import route_small_m_mixed_gemm

    if device is None:
        device = local_device()
    tile = select_tile(n, k, device=device)
    if tile is None:
        raise ValueError(f"({n}, {k}) is not mineable by any committed lottery tile")

    prequant = PreQuantConfig(**tuned(config_name, "pre_quant", m=m, k=k))
    committed_leaf = a_leaf or mining_configuration(k, n, device=device).a_chunk_size
    assert committed_leaf is not None
    commit = TensorHashConfig(
        **with_committed_leaf(
            tuned(
                config_name,
                "tensor_hash_plus_stats",
                legal=tensor_hash_plus_stats_record_is_legal,
                m=m,
                k=k,
            ),
            committed_leaf,
        )
    )
    prepare = replace(default_noisy_quant_config(), **tuned(config_name, "noisy_quant", m=m, k=k))
    validate_noisy_quant_config(m, k, prepare)

    def gemm_legal(kwargs: dict) -> bool:
        return _mixed_gemm_record_is_legal(m, n, k, kwargs, device=device)

    gemm_kwargs = tuned(config_name, "mixed_gemm", legal=gemm_legal, exact=True, m=m, n=n, k=k)
    if not gemm_kwargs:
        gemm_kwargs = route_small_m_mixed_gemm(m, n, k, ltile_rows=tile.rows, ltile_cols=tile.cols)
    if gemm_kwargs is None:
        gemm_kwargs = tuned(
            config_name, "mixed_gemm", legal=gemm_legal, require_legal=True, m=m, n=n, k=k
        )
    gemm = replace(
        default_mixed_gemm_config(),
        **{**gemm_kwargs, "ltile_cols": tile.cols, "ltile_rows": tile.rows},
    )
    validate_mixed_gemm_config(m, n, k, gemm)
    return prequant, commit, prepare, gemm


@dataclass(frozen=True)
class PlanesInput:
    """A launch's committed FP10 planes (``pre_quant``'s int8 codes and BF16
    scales), quantized before the launch: an EP rank quantizes its own rows and
    the group all-gathers the planes instead of BF16 rows."""

    codes: torch.Tensor
    scales: torch.Tensor


def _prepare_planes(
    a: torch.Tensor | PlanesInput, m: int, k: int, device: torch.device, prequant_cfg: object
) -> tuple[torch.Tensor, torch.Tensor]:
    """The launch's ``(m, k)`` committed planes: ``pre_quant`` of BF16 ``a``, or
    ``a``'s planes padded with zero rows (the planes ``pre_quant`` writes for
    them) to ``m`` rows."""
    from pearl_gemm import pre_quant, pre_quant_output_shapes

    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    if not isinstance(a, PlanesInput):
        if a.shape[0] != m:
            raise ValueError(f"a BF16 launch input has {a.shape[0]} rows, the launch {m}")
        codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
        scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
        pre_quant(a, codes, scales, config=prequant_cfg)
        return codes, scales
    if a.codes.shape[0] == m:
        return a.codes, a.scales
    rows = a.codes.shape[0]
    codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
    scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
    codes[:rows].copy_(a.codes)
    codes[rows:].zero_()
    scales[:rows].copy_(a.scales)
    scales[rows:].view(torch.int16).fill_(_ZERO_SCALE_BITS)
    return codes, scales


def _launch_stages(
    buffers: LayerBuffers,
    config: "MiningConfiguration",
    a: torch.Tensor | PlanesInput,
    hit_signal: "HitSignal",
    *,
    layer_id: int,
    record_hits: bool,
    routing: MoeRouting | None = None,
    a_leaf: int | None = None,
    m: int | None = None,
    swiglu: bool = False,
    indexed_a: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MoeOutput]:
    """Launch all four GPU stages without host synchronization; return (codes, scales, a_keys, c).

    ``a`` is the BF16 activation, or its committed planes (:class:`PlanesInput`);
    either is zero-padded to ``m`` rows (default: ``a``'s). ``a_leaf``
    overrides the committed A-tree leaf (a captured launch's
    :func:`activation_commit_leaf`); the decode leaves take the single-launch
    commit kernel. MoE only: ``swiglu`` fuses the activation into the grouped
    GEMM's output, ``indexed_a`` reads the A side by ``routing.tokens`` in the
    kernel where the tile can (:func:`_grouped_mixed_gemm`).
    """
    from pearl_gemm import (
        R,
        mixed_gemm,
        noisy_quant,
        noisy_quant_workspace_shapes,
        tensor_hash_decode_commit_leaf,
        tensor_hash_plus_stats,
        tensor_hash_workspace_bytes,
    )

    first = a.codes if isinstance(a, PlanesInput) else a
    device, k = first.device, first.shape[1]
    if m is None:
        m = first.shape[0]
    n = buffers.b_prime.shape[0]
    experts = config.experts
    if (routing is None) != (experts == 0):
        raise ValueError("MoE layers launch with routing, dense layers without")
    lottery_n = n // experts if experts else n
    if a_leaf is not None:
        config = replace(config, a_chunk_size=a_leaf)
    prequant_cfg, commit_cfg, prepare_cfg, gemm_cfg = _configs(
        device_config_name(device), m, lottery_n, k, device=config.device, a_leaf=a_leaf
    )

    codes, scales = _prepare_planes(a, m, k, device, prequant_cfg)

    root_codes = torch.zeros(32, dtype=torch.uint8, device=device)
    root_scales = torch.zeros(32, dtype=torch.uint8, device=device)
    roots = torch.zeros(
        tensor_hash_workspace_bytes(m, k, commit_cfg), dtype=torch.uint8, device=device
    )
    a_keys = torch.zeros(96, dtype=torch.uint8, device=device)
    stats = torch.zeros(2 * (m * k // 512), dtype=torch.float32, device=device)
    # The decode kernel's arrival counter; the kernel leaves it zeroed.
    commit_counter = (
        torch.zeros(1, dtype=torch.int32, device=device)
        if a_leaf is not None and a_leaf == tensor_hash_decode_commit_leaf(m, k, device)
        else None
    )
    tensor_hash_plus_stats(
        codes,
        scales,
        buffers.key_a_dev,
        buffers.seed_b_dev,
        root_codes,
        root_scales,
        roots,
        a_keys,
        stats,
        p_a=config.p_a(m),
        config=commit_cfg,
        routing_commitments=None if routing is None else routing.commitments,
        counter=commit_counter,
    )

    alpha_a = torch.empty(m, dtype=torch.bfloat16, device=device)
    beta_a = torch.empty_like(alpha_a)
    e1 = torch.empty(m, R, dtype=torch.float8_e4m3fn, device=device)
    a_prime = torch.empty(m, k, dtype=torch.float8_e4m3fn, device=device)
    a_peel = torch.empty(m, 2 * R, dtype=torch.bfloat16, device=device)
    # The k-slice rendezvous workspaces: per-slice A'@F2^T partials and the
    # row blocks' arrival counters (zeroed here; the kernel leaves them zeroed).
    partial_shape, counter_shape = noisy_quant_workspace_shapes(m, k, prepare_cfg)
    af2_partials = torch.empty(partial_shape, dtype=torch.float32, device=device)
    counters = torch.zeros(counter_shape, dtype=torch.int32, device=device)
    noisy_quant(
        codes,
        scales,
        a_keys[32:64],
        stats,
        buffers.f1_hl,
        buffers.f2,
        alpha_a,
        beta_a,
        e1,
        a_prime,
        a_peel,
        af2_partials,
        counters,
        config=prepare_cfg,
    )

    pow_key = a_keys[64:96]
    if routing is not None:
        out = _grouped_mixed_gemm(
            buffers,
            routing,
            a_prime,
            a_peel,
            alpha_a,
            pow_key,
            hit_signal,
            m,
            committed_device=config.device,
            layer_id=layer_id,
            record_hits=record_hits,
            swiglu=swiglu,
            indexed_a=indexed_a,
        )
        return codes, scales, a_keys, out

    c = torch.empty(m, lottery_n, dtype=torch.bfloat16, device=device)
    mixed_gemm(
        a_prime,
        buffers.b_prime,
        a_peel,
        buffers.b_peel,
        alpha_a,
        buffers.inv_alpha_b,
        pow_key,
        buffers.threshold_dev,
        c,
        hit_signal,
        codes,
        scales,
        buffers.seed_b_dev,
        config=gemm_cfg,
        layer_id=layer_id,
        record_hits=record_hits,
    )
    return codes, scales, a_keys, c


# Maximum per-rank slot share used to downsize the grouped GEMM tile for sparse EP batches.
_SERVE_SHARE_SLOTS_MAX = 2048


def serve_tile_rows(slots: int, experts: int, global_experts: int | None) -> int:
    """The tile-sizing rows of an unmined grouped serve over a bucket's ``slots`` router
    slots: this rank's share (``experts`` of ``global_experts``) while it is at most
    ``_SERVE_SHARE_SLOTS_MAX``, else ``slots``. Any tile serves the same bytes."""
    if global_experts and global_experts > experts:
        share = -(-slots * experts // global_experts)
        if share <= _SERVE_SHARE_SLOTS_MAX:
            return share
    return slots


def _allocate_moe_output(
    rows: int, n_e: int, device: torch.device, swiglu: bool, tile_n: int
) -> MoeOutput:
    """A grouped launch's output: the gate/up rows, or with ``swiglu`` the fused
    activation, FP8 codes plus 1x128 group scales where the tile spans one
    group pair (256 columns), else BF16. ``swiglu`` needs B committed in
    interleaved gate/up order."""
    from pearl_gemm.grouped_fp8_gemm import SCALE_GRANULARITY_MNK

    group = SCALE_GRANULARITY_MNK[2]
    width = n_e // 2 if swiglu else n_e
    fp8 = swiglu and tile_n == 2 * group
    output = torch.empty(
        rows, width, dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16, device=device
    )
    if fp8:
        return output, torch.empty(rows, width // group, dtype=torch.float32, device=device)
    return output


def _grouped_mixed_gemm(
    buffers: LayerBuffers,
    routing: MoeRouting,
    a_prime: torch.Tensor,
    a_peel: torch.Tensor,
    alpha_a: torch.Tensor,
    pow_key: torch.Tensor,
    hit_signal: "HitSignal",
    m_bucket: int,
    *,
    committed_device: Device,
    layer_id: int,
    record_hits: bool,
    swiglu: bool = False,
    indexed_a: bool = False,
) -> MoeOutput:
    """The MoE tail of ``_launch_stages``: ``grouped_mixed_gemm`` of the noised
    A-side rows in expert order (``routing.tokens``) against the stacked B'
    viewed per expert. ``indexed_a``, where the tile takes it: the kernel reads
    A, its peel and row scale by index, the gathered copy's bytes, so the same
    output and lottery; otherwise the routed rows are gathered first. The
    tile follows the bucket's ``m_bucket * top_k`` rows, not this launch's
    ``cum_m``, so the variant is fixed per bucket (and warmed). Rows past
    ``m_indptr[-1]`` (dropped routes) are neither gathered nor stored."""
    from pearl_gemm import GroupedMixedGemmConfig, grouped_mixed_gemm
    from pearl_gemm._utils._arch import arch_of
    from pearl_gemm.grouped_mixed_gemm import supports_a_rows

    from ._moe_rows import gather_committed_rows

    experts, n_e, k = routing.experts, buffers.b_prime.shape[0] // routing.experts, a_prime.shape[1]
    tile = select_tile(n_e, k, device=committed_device)
    if tile is None:
        raise RuntimeError(f"no lottery tile for n_e={n_e}, k={k}")
    device = a_prime.device
    config = GroupedMixedGemmConfig.auto(
        m_bucket * routing.top_k,
        experts,
        n=n_e,
        device=device,
        ltile_rows=tile.rows,
        ltile_cols=tile.cols,
    )
    out = _allocate_moe_output(routing.cum_m, n_e, device, swiglu, config.tile_n)
    output, swiglu_scales = out if isinstance(out, tuple) else (out, None)
    index = None
    if indexed_a and supports_a_rows(config, routing.cum_m, experts, arch_of(device)):
        index = routing.tokens
    else:
        a_prime, a_peel, alpha_a = gather_committed_rows(
            routing.tokens, routing.m_indptr[-1:], a_prime, a_peel, alpha_a
        )
    grouped_mixed_gemm(
        a_prime,
        buffers.b_prime.view(experts, n_e, k),
        a_peel,
        buffers.b_peel.view(experts, n_e, -1),
        alpha_a,
        buffers.inv_alpha_b.view(experts, n_e),
        pow_key,
        buffers.threshold_dev,
        output,
        routing.m_indptr,
        hit_signal,
        None,
        None,
        buffers.seed_b_dev,
        routing.m_valid,
        config=config,
        layer_id=layer_id,
        record_hits=record_hits,
        swiglu=swiglu,
        swiglu_scales=swiglu_scales,
        a_rows=index,
    )
    return out


def _register_launch_event(event: torch.cuda.Event) -> None:
    try:
        register_mining_completion(event)
    except BaseException as exc:
        event.synchronize()
        _LOGGER.warning(
            f"mining completion registration failed ({type(exc).__name__}); "
            "launch completed synchronously"
        )


@dataclass
class _OwnedRecordDiscard:
    """Drain only a failed launch's own published hit record so the shared latch never wedges."""

    signal: "HitSignal"
    a_keys: torch.Tensor
    pow_key_host: torch.Tensor | None
    leases: LeasePool

    def __call__(self) -> None:
        try:
            owner = (
                bytes(self.pow_key_host.tolist())
                if self.pow_key_host is not None
                else bytes(self.a_keys[64:96].cpu().tolist())
            )
            if self.signal.take_owned_hit(owner) is not None:
                _LOGGER.warning("dropped the hit record of a launch whose continuation failed")
        except Exception as exc:
            from pearl_gemm import HitSignalPoisonedError

            if isinstance(exc, HitSignalPoisonedError):
                from .winners import disable_mining_after_poisoning

                disable_mining_after_poisoning(self.signal)
            else:
                _LOGGER.opt(exception=True).warning(
                    "failed launch's hit record could not be inspected"
                )
        finally:
            self.leases.release()


def _fence_abandoned_launch(
    state: LayerState,
    published: tuple["HitSignal", torch.Tensor, torch.Tensor | None] | None,
    holds_completion_lease: bool,
) -> bool:
    device = state.weight.device
    cleanup_event: torch.cuda.Event | None = None
    try:
        cleanup_event = torch.cuda.Event()
        cleanup_event.record()
        _register_launch_event(cleanup_event)
    except BaseException:
        cleanup_event = None
        torch.cuda.current_stream(device).synchronize()
    if published is None:
        return False
    signal, a_keys, key_copy = published
    discard = _OwnedRecordDiscard(signal, a_keys, key_copy, WINNER_LEASES)
    if cleanup_event is None:
        discard()
        if holds_completion_lease:
            _COMPLETION_LEASES.release()
        return True
    _start_launch_completion(
        cleanup_event,
        discard,
        WINNER_LEASES.release,
        state=state,
        device=device,
        holds_completion_lease=holds_completion_lease,
    )
    return True


@dataclass(frozen=True)
class _MinedLaunch:
    output: torch.Tensor
    routing: MoeRouting | None
    result: object = None


def _acquire_leases(
    decision: MiningLaunchDecision,
) -> tuple[bool, WinnerCallbackFactory | None] | None:
    winner_callback_factory: WinnerCallbackFactory | None = None
    if decision.retain_winner:
        from .winners import WinnerCheckCallback

        winner_callback_factory = WinnerCheckCallback
    if not _COMPLETION_LEASES.try_acquire(runtime_settings().completion_inflight_limit):
        return None
    if decision.retain_winner and not WINNER_LEASES.try_acquire(
        runtime_settings().winner_check_inflight_limit
    ):
        _COMPLETION_LEASES.release()
        return None
    return decision.retain_winner, winner_callback_factory


def _prepare_routing_and_moe_credit(
    state: LayerState, buffers: LayerBuffers, topk_ids: torch.Tensor | None
) -> tuple[MoeRouting | None, _DeferredMoeCredit | None]:
    if state.experts:
        if topk_ids is None:
            raise ValueError(f"MoE layer {state.layer_name} launches with the router's topk_ids")
        routing = route_tokens(topk_ids, state.experts, buffers.key_a_dev)
        return routing, _DeferredMoeCredit(state, routing.m_valid)
    if topk_ids is not None:
        raise ValueError(f"dense layer {state.layer_name} takes no topk_ids")
    return None, None


def _build_winner_callback(
    leased: bool,
    factory: WinnerCallbackFactory | None,
    hit_signal: "HitSignal",
    manager: AsyncLoopManager,
    pow_key_host: torch.Tensor | None,
    routing: MoeRouting | None,
    codes: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[Callable[[], None], Callable[[], None]]:
    if not leased:
        return _noop, _noop
    assert factory is not None and pow_key_host is not None
    cb = factory(
        signal=hit_signal,
        leases=WINNER_LEASES,
        manager=manager,
        pow_key_host=pow_key_host,
        moe=None if routing is None else MoeLaunch(routing, codes, scales),
    )
    return cb, WINNER_LEASES.release


def _mine_admitted_launch(
    manager: AsyncLoopManager,
    decision: MiningLaunchDecision,
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    m_tokens: int,
    fill: Callable[[torch.Tensor], object],
    *,
    bias: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    tail: MoeTail | None = None,
) -> _MinedLaunch | None:
    _ensure_completion_worker_started()
    if bias is not None and state.experts:
        raise ValueError("an MoE launch returns the permuted expert output; add bias per expert")
    acquired = _acquire_leases(decision)
    if acquired is None:
        return None
    leased, winner_callback_factory = acquired
    holds_completion = True

    device = state.weight.device
    buffers = state.buffers
    assert buffers is not None
    work_may_be_enqueued = False
    completion_published = False
    published: tuple[HitSignal, torch.Tensor, torch.Tensor | None] | None = None
    try:
        pow_key_host = torch.empty(32, dtype=torch.uint8, pin_memory=True) if leased else None
        a_launch = torch.empty(m_bucket, state.k, dtype=torch.bfloat16, device=device)
        work_may_be_enqueued = True

        routing, moe_credit = _prepare_routing_and_moe_credit(state, buffers, topk_ids)
        fill(a_launch[:m_tokens])
        if m_tokens < m_bucket:
            a_launch[m_tokens:].zero_()
        hit_signal = hit_signal_for(device)
        codes, scales, a_keys, c = _launch_stages(
            buffers,
            ctx.config,
            a_launch,
            hit_signal,
            layer_id=state.layer_id,
            record_hits=leased,
            routing=routing,
        )
        if pow_key_host is not None:
            published = (hit_signal, a_keys, None)
            pow_key_host.copy_(a_keys[64:96], non_blocking=True)
            published = (hit_signal, a_keys, pow_key_host)
        if bias is not None:
            c[:m_tokens].add_(bias)
        if tail is not None and routing is None:
            raise ValueError("a launch tail needs an MoE launch")
        result = tail(c, routing) if tail is not None and routing is not None else None
        credit: int | Callable[[], int] = (
            effective_work_per_matmul(m_bucket, state.n, state.k, device=state.committed_device)
            if moe_credit is None
            else moe_credit
        )

        signal_event = torch.cuda.Event()
        signal_event.record()
        _register_launch_event(signal_event)
        callback, release = _build_winner_callback(
            leased,
            winner_callback_factory,
            hit_signal,
            manager,
            pow_key_host,
            routing,
            codes,
            scales,
        )

        _start_launch_completion(
            signal_event,
            callback,
            release,
            manager=manager,
            credited_hashes=credit,
            state=state,
            device=device,
            holds_completion_lease=holds_completion,
        )
        holds_completion = False
        leased = False
        completion_published = True
        return _MinedLaunch(c, routing, result)
    finally:
        try:
            if (
                work_may_be_enqueued
                and not completion_published
                and _fence_abandoned_launch(state, published, holds_completion)
            ):
                leased = False
                holds_completion = False
        finally:
            if leased:
                WINNER_LEASES.release()
            if holds_completion:
                _COMPLETION_LEASES.release()


def _mine_launch(
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    m_tokens: int,
    fill: Callable[[torch.Tensor], object],
    *,
    bias: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    tail: MoeTail | None = None,
) -> _MinedLaunch | None:
    if mining_launches_suspended():
        return None
    manager = get_async_manager()
    with manager.mining_launch_admission(ctx.job) as decision:
        if not decision.launch:
            return None
        return _mine_admitted_launch(
            manager,
            decision,
            state,
            ctx,
            m_bucket,
            m_tokens,
            fill,
            bias=bias,
            topk_ids=topk_ids,
            tail=tail,
        )


def mine_launch(
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    m_tokens: int,
    fill: Callable[[torch.Tensor], object],
    *,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if state.experts:
        raise ValueError(f"MoE layer {state.layer_name} launches through mine_moe_launch")
    launched = _mine_launch(state, ctx, m_bucket, m_tokens, fill, bias=bias)
    return None if launched is None else launched.output


def mine_moe_launch(
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    m_tokens: int,
    fill: Callable[[torch.Tensor], object],
    topk_ids: torch.Tensor,
    tail: MoeTail | None = None,
) -> _MinedLaunch | None:
    if not state.experts:
        raise ValueError(f"dense layer {state.layer_name} launches through mine_launch")
    return _mine_launch(
        state, ctx, m_bucket, m_tokens, fill, bias=None, topk_ids=topk_ids, tail=tail
    )


def run_mining_forward(
    state: LayerState,
    ctx: JobContext,
    x2d: torch.Tensor,
    bias: torch.Tensor | None,
    m_bucket: int,
) -> torch.Tensor | None:
    m_tokens = x2d.shape[0]
    c = mine_launch(state, ctx, m_bucket, m_tokens, lambda a: a[:m_tokens].copy_(x2d), bias=bias)
    return None if c is None else c[:m_tokens]


def run_mining_moe_forward(
    state: LayerState,
    ctx: JobContext,
    x2d: torch.Tensor,
    topk_ids: torch.Tensor,
    m_bucket: int,
    tail: MoeTail | None = None,
) -> object | None:
    m_tokens = x2d.shape[0]
    launched = mine_moe_launch(
        state, ctx, m_bucket, m_tokens, lambda a: a[:m_tokens].copy_(x2d), topk_ids, tail=tail
    )
    if launched is None:
        return None
    if launched.routing is None:
        raise RuntimeError("an admitted MoE serving launch emits its routing")
    return (launched.output, launched.routing) if tail is None else launched.result


def _check_captured_x2d(state: LayerState, m_bucket: int, x2d: torch.Tensor) -> None:
    if x2d.dim() != 2 or x2d.shape[1] != state.k:
        raise ValueError(f"expected x2d of shape [tokens, {state.k}], got {tuple(x2d.shape)}")
    if x2d.dtype != torch.bfloat16:
        raise ValueError(f"captured mining requires BF16 input, got {x2d.dtype}")
    if x2d.shape[0] > m_bucket:
        raise ValueError(f"{x2d.shape[0]} tokens exceed the {m_bucket} capture bucket")
    if x2d.device != state.weight.device:
        raise ValueError(f"x2d on {x2d.device}, layer on {state.weight.device}")


def mine_launch_captured(
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    x2d: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Record one mined dense launch of a BF16 ``(tokens <= m_bucket, k)`` activation into
    the CUDA graph being captured. Host-side credit and winner checks run per step instead
    (:func:`graph_replay_step_completion`). Bad inputs fail before any kernel is recorded;
    later failures propagate so the capture fails closed."""
    if state.experts:
        raise ValueError(f"MoE layer {state.layer_name} does not record a dense launch")
    _check_captured_x2d(state, m_bucket, x2d)
    if bias is not None and bias.device != state.weight.device:
        raise ValueError(f"bias on {bias.device}, layer on {state.weight.device}")
    assert state.buffers is not None
    m_tokens = x2d.shape[0]
    a_launch = x2d
    # A full-bucket activation is read in place; a shorter one is padded with
    # zero rows to the compiled bucket.
    if m_tokens < m_bucket or not x2d.is_contiguous():
        a_launch = torch.empty(m_bucket, state.k, dtype=torch.bfloat16, device=x2d.device)
        a_launch[:m_tokens].copy_(x2d)
        a_launch[m_tokens:].zero_()
    _, _, _, c = _launch_stages(
        state.buffers,
        ctx.config,
        a_launch,
        hit_signal_for(state.weight.device),
        layer_id=state.layer_id,
        record_hits=True,
        a_leaf=activation_commit_leaf(m_bucket, state.k, state.weight.device),
    )
    if bias is not None:
        c[:m_tokens].add_(bias)
    credit = effective_work_per_matmul(m_bucket, state.n, state.k, device=state.committed_device)
    graph_replay.record_captured_launch(state.layer_id, credit, bucket=m_bucket)
    return c[:m_tokens]


def replay_manifest_credit(manifest: "graph_replay.Manifest", job: object) -> int:
    """Credit of one replay of a graph with this launch manifest under ``job``: each launch
    credits only while its layer is mineable and published for ``job`` (otherwise it mines
    the previous job). An MoE launch credits through its tile counter; a replay that finds
    the layer not live taints that counter until the next drain."""
    from .state import lookup_state_by_layer_id

    credited = 0
    for layer_id, credit in manifest:
        try:
            state = lookup_state_by_layer_id(layer_id)
        except RuntimeError:
            continue
        ctx = state.job_ctx
        if state.mineable and ctx is not None and ctx.job is job:
            credited += credit
        elif state.experts:
            graph_replay.taint_moe_layer(layer_id)
    return credited


def graph_replay_step_completion(device: torch.device) -> None:
    """Credit the step's mined replays and consume any published hit, off-graph, behind one
    event on the serving stream. Only the live job's credit counts; a winner check attaches
    whenever a mined graph replayed. When the completion cannot attach, the credit is
    requeued under its job and a pending hit goes to a background sweep."""
    manager = try_get_async_manager()
    job = None if manager is None else manager.get_mining_job()
    credit = graph_replay.take_replay_credit(job)
    mined_replays = graph_replay.take_mined_replays()
    signal = _HIT_SIGNALS.get(cuda_device_index(device))
    hit_pending = signal is not None and (mined_replays > 0 or signal.doorbell())
    if not credit and not hit_pending:
        return
    if manager is None or job is None:
        if hit_pending:
            _schedule_graph_hit_sweep(device)
        return
    _ensure_completion_worker_started()
    if not _COMPLETION_LEASES.try_acquire(GRAPH_REPLAY.completion_inflight_limit):
        # The MoE counters keep accumulating under their replays' jobs.
        graph_replay.add_replay_credit(credit, job)
        graph_replay.note_mined_replays(mined_replays)
        if hit_pending:
            _schedule_graph_hit_sweep(device)
        return
    callback: Callable[[], None] = _noop
    release: Callable[[], None] = _noop
    moe_rows = None
    try:
        moe_rows = graph_replay.drain_moe_tile_rows(job)
        event = torch.cuda.Event()
        event.record()
        if hit_pending:
            assert signal is not None
            callback, release = _graph_winner_check(signal, manager, device)
    except BaseException:
        _COMPLETION_LEASES.release()
        graph_replay.add_replay_credit(credit, job)
        graph_replay.note_mined_replays(mined_replays)
        if moe_rows is not None:
            # Already zeroed on the device: only a setup failure after the drain loses them.
            _LOGGER.warning("step completion setup failed; dropping drained MoE tile rows")
        raise
    _start_launch_completion(
        event,
        callback,
        release,
        manager=manager,
        credited_hashes=_StepCredit(credit, moe_rows),
        device=device,
        holds_completion_lease=True,
    )


def _graph_winner_check(
    signal: "HitSignal", manager: AsyncLoopManager, device: torch.device
) -> tuple[Callable[[], None], Callable[[], None]]:
    """The step's event-gated winner check, or a background sweep when the
    winner slots are exhausted (the inspection must not wait another step)."""
    if WINNER_LEASES.try_acquire(runtime_settings().winner_check_inflight_limit):
        from .winners import WinnerCheckCallback

        callback = WinnerCheckCallback(
            signal=signal, leases=WINNER_LEASES, manager=manager, graph=True
        )
        return callback, WINNER_LEASES.release
    _schedule_graph_hit_sweep(device)
    return _noop, _noop


_HIT_SWEEP_TIMEOUT_S = 30.0
_HIT_SWEEP_POLL_S = 0.01
_hit_sweep_lock = threading.Lock()
_hit_sweep_active: set[int] = set()


def _schedule_graph_hit_sweep(device: torch.device) -> None:
    """Single-flight, event-gated background inspection of the hit signal.

    Covers mined replays whose step could not attach the winner check: the
    sweep waits for the enqueued GPU work, then inspects and re-arms the
    signal without another serving step. One sweep per device at a time; it
    gives up with a warning after ``_HIT_SWEEP_TIMEOUT_S``. Drains wait for it
    through the completion count.
    """
    global _pending_completions_count
    index = cuda_device_index(device)
    signal = _HIT_SIGNALS.get(index)
    if signal is None:
        return
    with _hit_sweep_lock:
        if index in _hit_sweep_active:
            return
    event = torch.cuda.Event()
    event.record()
    with _hit_sweep_lock:
        if index in _hit_sweep_active:
            return
        _hit_sweep_active.add(index)
    with _completion_cond:
        _pending_completions_count += 1

    def finish() -> None:
        global _pending_completions_count
        with _hit_sweep_lock:
            _hit_sweep_active.discard(index)
        with _completion_cond:
            _pending_completions_count -= 1
            _completion_cond.notify_all()

    def sweep() -> None:
        try:
            torch.cuda.set_device(index)
            event.synchronize()
            _sweep_hit_signal(signal)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            _LOGGER.opt(exception=True).warning("graph hit sweep failed; hit dropped")
        finally:
            finish()

    try:
        threading.Thread(target=sweep, name="graph-hit-sweep", daemon=True).start()
    except BaseException:
        finish()
        raise


def _sweep_hit_signal(signal: "HitSignal") -> None:
    """Poll for a winner slot until the hit is inspected or the deadline passes."""
    from .winners import WinnerCheckCallback

    deadline = time.monotonic() + _HIT_SWEEP_TIMEOUT_S
    while signal.doorbell():
        if WINNER_LEASES.try_acquire(runtime_settings().winner_check_inflight_limit):
            manager = try_get_async_manager()
            if manager is not None and manager.get_mining_job() is not None:
                # The callback releases its winner lease itself.
                WinnerCheckCallback(
                    signal=signal, leases=WINNER_LEASES, manager=manager, graph=True
                )()
                return
            try:
                # No live job: nothing could open this record, so drop it and
                # keep the shared latch open.
                if signal.discard_hit():
                    _LOGGER.info("dropped a graph hit with no live mining job")
            finally:
                WINNER_LEASES.release()
            return
        if time.monotonic() >= deadline:
            _LOGGER.warning("graph hit sweep gave up: winner slots stayed busy")
            return
        time.sleep(_HIT_SWEEP_POLL_S)


_ready_fallbacks: set[tuple[int, int, int]] = set()


def fallback_ready(m_bucket: int, state: LayerState) -> bool:
    """Whether warmup compiled ``state``'s B' fallback at ``m_bucket``."""
    with _variant_lock:
        return (m_bucket, state.n, state.k) in _ready_fallbacks


def warm_unmined_gemm(state: LayerState) -> bool:
    """Compile the B' fallback at every graph bucket, so no capture compiles it."""
    from .unmined_gemm import unmined_dense_forward

    device = state.weight.device
    for m_bucket in GRAPH_REPLAY.buckets:
        if fallback_ready(m_bucket, state):
            continue
        if not mining_producer_admission_open():
            return False
        unmined_dense_forward(
            state, torch.zeros(m_bucket, state.k, dtype=torch.bfloat16, device=device), None
        )
        torch.cuda.current_stream(device).synchronize()
        with _variant_lock:
            _ready_fallbacks.add((m_bucket, state.n, state.k))
    return True


@dataclass(frozen=True)
class MoeCapture:
    """What a captured MoE launch's epilogue needs, primed before the capture
    (a capture allocates nothing): the admitted job, the device's MoE freeze
    slot and the layer's tile-rows counter, which the step completion credits."""

    ctx: JobContext
    slot: "MoeFreezeSlot"
    tile_rows: torch.Tensor  # (1,) int64

    @classmethod
    def primed(cls, state: LayerState, ctx: JobContext) -> "MoeCapture | None":
        """The capture of ``state``'s launches against ``ctx`` from the
        device's primed slot and the layer's tile counter
        (``graph_replay.prime_moe_launches``), or None when either is missing:
        nothing may be allocated inside a capture."""
        slot = graph_replay.moe_freeze_slot(state.weight.device)
        tile_rows = graph_replay.moe_tile_rows_counter(state.layer_id)
        if slot is None or tile_rows is None:
            return None
        return cls(ctx, slot, tile_rows)


def _check_captured_planes(state: LayerState, m_bucket: int, planes: PlanesInput) -> None:
    from pearl_gemm import pre_quant_output_shapes

    rows = planes.codes.shape[0]
    codes_shape, scales_shape = pre_quant_output_shapes(rows, state.k)
    if planes.codes.shape != codes_shape or planes.scales.shape != scales_shape:
        raise ValueError(
            f"expected planes {codes_shape} / {scales_shape}, "
            f"got {tuple(planes.codes.shape)} / {tuple(planes.scales.shape)}"
        )
    if planes.codes.dtype != torch.int8 or planes.scales.dtype != torch.bfloat16:
        raise ValueError("captured planes require int8 codes and bfloat16 scales")
    if rows > m_bucket:
        raise ValueError(f"{rows} tokens exceed the {m_bucket} capture bucket")
    if planes.codes.device != state.weight.device or planes.scales.device != state.weight.device:
        raise ValueError(f"planes on {planes.codes.device}, layer on {state.weight.device}")


def mine_moe_launch_captured(
    state: LayerState,
    m_bucket: int,
    x2d: torch.Tensor | PlanesInput,
    topk_ids: torch.Tensor,
    capture: MoeCapture,
) -> tuple[MoeOutput, MoeRouting]:
    """Record one mined MoE launch and its epilogue into the graph being captured, over
    ``x2d`` (BF16 rows or committed planes, zero-padded to ``m_bucket``) and local
    ``topk_ids`` (id ``state.experts`` is a dropped route). Returns the permuted expert
    output and its routing. The epilogue credits through ``capture.tile_rows`` and freezes a
    hit into ``capture.slot``. Bad inputs fail before any kernel is recorded."""
    from pearl_gemm import moe_launch_epilogue

    if not state.experts:
        raise ValueError(f"dense layer {state.layer_name} records no MoE launch")
    if isinstance(x2d, PlanesInput):
        _check_captured_planes(state, m_bucket, x2d)
        m_tokens, launch_input = x2d.codes.shape[0], x2d
    else:
        _check_captured_x2d(state, m_bucket, x2d)
        m_tokens, launch_input = x2d.shape[0], x2d
        if m_tokens < m_bucket or not x2d.is_contiguous():
            launch_input = torch.zeros(m_bucket, state.k, dtype=torch.bfloat16, device=x2d.device)
            launch_input[:m_tokens].copy_(x2d)
    if topk_ids.shape != (m_tokens, state.top_k):
        raise ValueError(f"topk_ids {tuple(topk_ids.shape)} for {m_tokens} tokens")
    if not capture.slot.fits(m_bucket, state.k, m_bucket * state.top_k, state.experts):
        raise ValueError(f"{state.layer_name}: the MoE freeze slot cannot hold this launch")
    buffers = state.buffers
    assert buffers is not None
    device = state.weight.device
    leaf = activation_commit_leaf(m_bucket, state.k, device)
    routing = route_tokens(topk_ids, state.experts, buffers.key_a_dev, chunk_size=leaf)
    signal = hit_signal_for(device)
    codes, scales, a_keys, c = _launch_stages(
        buffers,
        capture.ctx.config,
        launch_input,
        signal,
        layer_id=state.layer_id,
        record_hits=True,
        routing=routing,
        a_leaf=leaf,
        m=m_bucket,
        swiglu=state.swiglu,
        indexed_a=True,
    )
    moe_launch_epilogue(
        signal,
        a_keys[64:96],
        codes=codes,
        scales=scales,
        tokens=routing.tokens,
        m_indptr=routing.m_indptr,
        m_valid=routing.m_valid,
        commitments=routing.commitments,
        tile_rows=lottery_tile(state).rows,
        tile_rows_total=capture.tile_rows,
        slot=capture.slot,
    )
    # Credited from the tile counter at the step drain, not the manifest.
    graph_replay.record_captured_launch(state.layer_id, 0, bucket=m_bucket)
    return c, routing


def _warm_moe_kernels(state: LayerState, buckets: tuple[int, ...]) -> None:
    """Compile an MoE gate/up's captured kernels outside any capture: the decode LPS
    launch's (gate/up and down) and, with gathered-row buckets, the B2' down quantization
    of the FP8 SwiGLU rows that launch emits."""
    if graph_replay.enabled():
        from .lps import warm_layer

        warm_layer(state)
    if buckets:
        from .w2_lps import linked_down, warm_scaled_rows

        down = linked_down(state)
        if down is not None:
            warm_scaled_rows(down)


def warmup_layer_variants(state: LayerState) -> bool:
    """Compile ``state``'s pipeline variants (and its B' fallback) off the serving path."""
    assert state.buffers is not None
    device = state.weight.device
    config = mining_configuration(state.k, state.n, state.experts, device=state.committed_device)
    buckets = graph_replay.layer_buckets(state, runtime_settings().m_buckets)
    for m_bucket in buckets:
        if not mining_producer_admission_open():
            return False
        variant = _variant_key(m_bucket, state)
        with _variant_lock:
            if variant in _ready_variants or variant in _failed_variants:
                continue
        try:
            dummy = torch.zeros(m_bucket, state.k, dtype=torch.bfloat16, device=device)
            # For mining in CUDA graphs, use the captured launch variant
            # (mine_launch_captured / mine_moe_launch_captured).
            captured = graph_replay.enabled()
            leaf = activation_commit_leaf(m_bucket, state.k, device) if captured else None
            routing = (
                round_robin_routing(
                    m_bucket,
                    state.experts,
                    state.top_k,
                    state.buffers.key_a_dev,
                    **({} if leaf is None else {"chunk_size": leaf}),
                )
                if state.experts
                else None
            )
            _launch_stages(
                state.buffers,
                config,
                dummy,
                hit_signal_for(device),
                layer_id=state.layer_id,
                record_hits=False,
                routing=routing,
                a_leaf=leaf,
                swiglu=captured and state.swiglu,
                indexed_a=captured,
            )
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
            if not mining_producer_admission_open():
                return False
        except torch.cuda.OutOfMemoryError:
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
            raise
        except Exception:
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
            with _variant_lock:
                _failed_variants.add(variant)
            _LOGGER.opt(exception=True).warning(
                f"pipeline variant m={m_bucket}, n={state.n}, k={state.k} failed to "
                f"compile; {state.layer_name} will not mine at this bucket"
            )
            continue
        with _variant_lock:
            _ready_variants.add(variant)
        _LOGGER.info(
            f"pipeline variant ready: m={m_bucket}, n={state.n}, k={state.k} ({state.layer_name})"
        )
    if state.experts:
        _warm_moe_kernels(state, buckets)
    # An MoE layer's B' serve compiles in vLLM's eager warm-up forward of each graph size.
    if state.unmined_workspace is not None and not state.experts and not warm_unmined_gemm(state):
        return False
    return all(variant_ready(m_bucket, state) for m_bucket in buckets)
