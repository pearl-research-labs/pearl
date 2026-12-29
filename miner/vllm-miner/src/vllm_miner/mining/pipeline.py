"""The mined launch: pre_quant -> tensor_hash_plus_stats -> noisy_quant -> (grouped_)mixed_gemm,
recorded into captured graphs, and the per-step completion that credits replays and checks
the hit signal for winners."""

import math
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from miner_base.async_loop_manager import AsyncLoopManager
from miner_base.protocol import Device, local_device
from miner_utils import get_logger

from ..layer_state import (
    JobContext,
    LayerBuffers,
    LayerState,
    all_states,
    commit_and_prepare_configs,
    device_config_name,
    lookup_state_by_layer_id,
    tuned,
)
from ..moe.pad_plane import ZERO_SCALE_BITS
from ..moe.routing import MoeRouting, round_robin_routing, route_tokens
from ..plugin.runtime import try_get_async_manager
from ..settings import runtime_settings
from ..winners import WinnerCheckCallback
from . import graphs
from .gate import (
    LeasePool,
    cuda_device_index,
    mining_producer_admission_open,
    register_mining_completion,
    report_device_oom,
)
from .lottery import (
    LotteryTileSpec,
    activation_commit_leaf,
    effective_work_per_matmul,
    max_mineable_k,
    mining_configuration,
    select_tile,
)

if TYPE_CHECKING:
    from miner_base.protocol import MiningConfiguration
    from pearl_gemm import HitSignal, MoeFreezeSlot

# A mined MoE launch's gate/up output: BF16 rows, or a fused-SwiGLU launch's FP8
# codes with their 1x128 group scales.
type MoeOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]

_LOGGER = get_logger(__name__)

# (m_bucket, n, k, experts, top_k) pipeline variants and (m_bucket, n, k) B' fallbacks.
_ready_variants: set[tuple[int, int, int, int, int]] = set()
_failed_variants: set[tuple[int, int, int, int, int]] = set()
_ready_fallbacks: set[tuple[int, int, int]] = set()
_variant_lock = threading.Lock()

_HIT_SIGNALS: dict[int, "HitSignal"] = {}
_hit_signal_lock = threading.Lock()
# Counts the event-gated host continuations in flight: step completions and hit sweeps.
_completion_cond = threading.Condition()
_pending_completions_count = 0
_worker_lock = threading.Lock()
_completion_thread: threading.Thread | None = None

_COMPLETION_LEASES = LeasePool("mining completion")
WINNER_LEASES = LeasePool("winner-check")


def wait_for_mining_continuations_idle(timeout: float) -> bool:
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError(f"timeout must be finite and non-negative, got {timeout!r}")
    with _completion_cond:
        return _completion_cond.wait_for(lambda: _pending_completions_count == 0, timeout)


@dataclass
class _CompletionWork:
    """One step's event-gated completion; it holds a ``_COMPLETION_LEASES`` lease."""

    event: torch.cuda.Event
    callback: Callable[[], None]
    release: Callable[[], None]
    manager: AsyncLoopManager
    credited_hashes: Callable[[], int]
    device: torch.device
    done: threading.Event = field(default_factory=threading.Event)

    def query(self) -> bool:
        return self.done.is_set()


_completion_queue: queue.Queue[_CompletionWork] = queue.Queue(maxsize=256)


def _noop() -> None:
    pass


def _run_completion_work(work: _CompletionWork) -> None:
    global _pending_completions_count
    callback_entered = False
    try:
        work.event.synchronize()
        credited = work.credited_hashes()
        if credited:
            work.manager.increment_credited_hashes(credited)
        callback_entered = True
        work.callback()
    except BaseException as exc:
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            report_device_oom(work.device)
        _LOGGER.opt(exception=True).warning("mining completion callback crashed")
    finally:
        try:
            if not callback_entered:
                work.release()
        except BaseException:
            _LOGGER.opt(exception=True).warning("mining completion release callback crashed")
        finally:
            _COMPLETION_LEASES.release()
            with _completion_cond:
                _pending_completions_count -= 1
                _completion_cond.notify_all()
            work.done.set()


def _completion_worker() -> None:
    while True:
        _run_completion_work(_completion_queue.get())


def _ensure_completion_worker_started() -> None:
    global _completion_thread
    with _worker_lock:
        if _completion_thread is None:
            thread = threading.Thread(
                target=_completion_worker, name="mining-completion", daemon=True
            )
            thread.start()
            _completion_thread = thread
        elif not _completion_thread.is_alive():
            raise RuntimeError("mining completion worker stopped unexpectedly")


def _start_launch_completion(work: _CompletionWork) -> None:
    """Hand ``work`` to the completion worker, or run it here when that fails."""
    global _pending_completions_count
    with _completion_cond:
        _pending_completions_count += 1
    try:
        register_mining_completion(work)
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
    max_m = graphs.hit_signal_rows()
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


def reserve_hit_signals() -> None:
    """Allocate the hit signals before capture: one allocated inside a capture would live in
    the graph's private pool."""
    devices = {cuda_device_index(state.weight.device) for state in all_states() if state.mineable}
    for index in sorted(devices):
        hit_signal_for(torch.device("cuda", index))


def pick_bucket(m_tokens: int) -> int | None:
    """The smallest graph bucket holding ``m_tokens`` rows, or None."""
    return next((bucket for bucket in graphs.BUCKETS if m_tokens <= bucket), None)


def lottery_tile(state: LayerState) -> LotteryTileSpec:
    tile = select_tile(state.lottery_n, state.k, device=state.committed_device)
    if tile is None:
        raise RuntimeError(
            f"{state.layer_name}: no lottery tile for n_e={state.lottery_n}, k={state.k}"
        )
    return tile


def _step_credit(dense: int, drained: "graphs.MoeTileRows | None") -> Callable[[], int]:
    """One serving step's replay credit, readable once its event completed: the dense
    launches' manifest credit plus the MoE launches' credit from their drained tile-row
    counters (credit is linear in rows, so one reduction per layer covers every replay)."""

    def credited_hashes() -> int:
        credited = dense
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

    return credited_hashes


def variant_ready(m_bucket: int, state: LayerState) -> bool:
    with _variant_lock:
        return (m_bucket, state.n, state.k, state.experts, state.top_k) in _ready_variants


@lru_cache(maxsize=256)
def pipeline_configs(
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
        default_mixed_gemm_config,
        validate_mixed_gemm_config,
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
    commit, prepare = commit_and_prepare_configs(config_name, m, k, committed_leaf)

    def gemm_legal(kwargs: dict) -> bool:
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
    """A launch's committed FP10 planes (``pre_quant``'s int8 codes and BF16 scales),
    quantized before the launch: an EP group all-gathers these instead of BF16 rows."""

    codes: torch.Tensor
    scales: torch.Tensor


def _prepare_planes(
    a: torch.Tensor | PlanesInput, m: int, k: int, device: torch.device, prequant_cfg: object
) -> tuple[torch.Tensor, torch.Tensor]:
    """The launch's ``(m, k)`` committed planes: ``pre_quant`` of BF16 ``a``, or
    ``a``'s planes padded with zero rows (the planes ``pre_quant`` writes for
    them) to ``m`` rows."""
    from pearl_gemm import pre_quant, pre_quant_output_shapes

    if isinstance(a, PlanesInput) and a.codes.shape[0] == m:
        return a.codes, a.scales
    if isinstance(a, torch.Tensor) and a.shape[0] != m:
        raise ValueError(f"a BF16 launch input has {a.shape[0]} rows, the launch {m}")
    codes_shape, scales_shape = pre_quant_output_shapes(m, k)
    codes = torch.empty(codes_shape, dtype=torch.int8, device=device)
    scales = torch.empty(scales_shape, dtype=torch.bfloat16, device=device)
    if isinstance(a, torch.Tensor):
        pre_quant(a, codes, scales, config=prequant_cfg)
        return codes, scales
    rows = a.codes.shape[0]
    codes[:rows].copy_(a.codes)
    codes[rows:].zero_()
    scales[:rows].copy_(a.scales)
    scales[rows:].view(torch.int16).fill_(ZERO_SCALE_BITS)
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, MoeOutput]:
    """Launch the four stages without host synchronization; return (codes, scales, a_keys, c).
    ``a`` is the BF16 activation or its committed planes, zero-padded to ``m`` rows (default:
    ``a``'s); ``a_leaf`` overrides the committed A-tree leaf (the decode leaves take the
    single-launch commit kernel); MoE ``swiglu`` fuses the activation into the output."""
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
    prequant_cfg, commit_cfg, prepare_cfg, gemm_cfg = pipeline_configs(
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
) -> MoeOutput:
    """The MoE tail of ``_launch_stages``: the noised A rows, read by ``routing.tokens`` in
    expert order, against the stacked B' per expert. The tile follows the bucket's
    ``m_bucket * top_k`` rows, not ``cum_m``, so the variant is fixed per bucket (and
    warmed); dropped routes past ``m_indptr[-1]`` are not stored. The output is the gate/up
    rows, or with ``swiglu`` the fused activation: FP8 codes plus 1x128 group scales where
    the tile spans one group pair (256 columns), else BF16."""
    from pearl_gemm import GroupedMixedGemmConfig, grouped_mixed_gemm
    from pearl_gemm._utils._arch import arch_of
    from pearl_gemm.grouped_fp8_gemm import SCALE_GRANULARITY_MNK
    from pearl_gemm.grouped_mixed_gemm import ASide, BSide, Groups, Lottery, SwiGLU

    from ..moe.row_kernels import indexed_rows_config

    experts, n_e, k = routing.experts, buffers.b_prime.shape[0] // routing.experts, a_prime.shape[1]
    tile = select_tile(n_e, k, device=committed_device)
    if tile is None:
        raise RuntimeError(f"no lottery tile for n_e={n_e}, k={k}")
    device = a_prime.device
    config = indexed_rows_config(
        GroupedMixedGemmConfig.auto(
            m_bucket * routing.top_k,
            experts,
            n=n_e,
            device=device,
            ltile_rows=tile.rows,
            ltile_cols=tile.cols,
        ),
        routing.cum_m,
        experts,
        arch_of(device),
    )
    group = SCALE_GRANULARITY_MNK[2]
    width = n_e // 2 if swiglu else n_e
    fp8 = swiglu and config.tile_n == 2 * group
    output = torch.empty(
        routing.cum_m, width, dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16, device=device
    )
    swiglu_scales = (
        torch.empty(routing.cum_m, width // group, dtype=torch.float32, device=device)
        if fp8
        else None
    )
    grouped_mixed_gemm(
        ASide(a_prime, a_peel, alpha_a, rows=routing.tokens),
        BSide(
            buffers.b_prime.view(experts, n_e, k),
            buffers.b_peel.view(experts, n_e, -1),
            buffers.inv_alpha_b.view(experts, n_e),
        ),
        Groups(routing.m_indptr, routing.m_valid),
        SwiGLU(output, swiglu_scales) if swiglu else output,
        Lottery(
            pow_key,
            buffers.threshold_dev,
            hit_signal,
            buffers.seed_b_dev,
            layer_id=layer_id,
            record_hits=record_hits,
        ),
        config=config,
    )
    return output if swiglu_scales is None else (output, swiglu_scales)


def mine_launch_captured(
    state: LayerState,
    ctx: JobContext,
    m_bucket: int,
    x2d: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Record one mined dense launch of a BF16 ``(tokens <= m_bucket, k)`` activation, on the
    layer's device (``pearl::apply_linear`` checked it), into the CUDA graph being captured;
    credit and winner checks run per step (:func:`replay_step_completion`). Failures
    propagate so the capture fails closed."""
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
    graphs.record_captured_launch(state.layer_id, credit, bucket=m_bucket)
    return c[:m_tokens]


def replay_manifest_credit(manifest: "graphs.Manifest", job: object) -> int:
    """Credit of one replay of this manifest under ``job``: a launch credits only while its
    layer is mineable and published for ``job``. An MoE launch credits through its tile
    counter instead, which a replay finding the layer not live taints until the next drain."""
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
            graphs.taint_moe_layer(layer_id)
    return credited


def replay_step_completion(device: torch.device) -> None:
    """Credit the step's mined replays and check for a hit behind one event on the serving
    stream. When no completion slot is free, the credit is requeued under its job and a
    pending hit goes to a background sweep."""
    manager = try_get_async_manager()
    job = None if manager is None else manager.get_mining_job()
    credit = graphs.take_replay_credit(job)
    mined_replays = graphs.take_mined_replays()
    signal = _HIT_SIGNALS.get(cuda_device_index(device))
    hit_pending = signal is not None and (mined_replays > 0 or signal.doorbell())
    if not credit and not hit_pending:
        return
    if manager is None or job is None:
        if hit_pending:
            _schedule_graph_hit_sweep(device)
        return
    _ensure_completion_worker_started()
    if not _COMPLETION_LEASES.try_acquire(graphs.COMPLETION_INFLIGHT_LIMIT):
        # The MoE counters keep accumulating under their replays' jobs.
        graphs.add_replay_credit(credit, job)
        graphs.note_mined_replays(mined_replays)
        if hit_pending:
            _schedule_graph_hit_sweep(device)
        return
    callback: Callable[[], None] = _noop
    release: Callable[[], None] = _noop
    moe_rows = None
    try:
        moe_rows = graphs.drain_moe_tile_rows(job)
        event = torch.cuda.Event()
        event.record()
        if hit_pending:
            assert signal is not None
            # With every winner slot busy, a background sweep inspects the hit instead:
            # the inspection must not wait another step.
            if WINNER_LEASES.try_acquire(runtime_settings().winner_check_inflight_limit):
                callback = WinnerCheckCallback(signal=signal, leases=WINNER_LEASES, manager=manager)
                release = WINNER_LEASES.release
            else:
                _schedule_graph_hit_sweep(device)
    except BaseException:
        _COMPLETION_LEASES.release()
        graphs.add_replay_credit(credit, job)
        graphs.note_mined_replays(mined_replays)
        if moe_rows is not None:
            # Already zeroed on the device: only a setup failure after the drain loses them.
            _LOGGER.warning("step completion setup failed; dropping drained MoE tile rows")
        raise
    _start_launch_completion(
        _CompletionWork(event, callback, release, manager, _step_credit(credit, moe_rows), device)
    )


_HIT_SWEEP_TIMEOUT_S = 30.0
_HIT_SWEEP_POLL_S = 0.01
_hit_sweep_lock = threading.Lock()
_hit_sweep_active: set[int] = set()
# Per device, the latest GPU work enqueued while its sweep ran: the sweep inspects again
# once that work completes, so a hit it publishes is not left for the next step.
_hit_sweep_latest: dict[int, torch.cuda.Event] = {}


def _schedule_graph_hit_sweep(device: torch.device) -> None:
    """Inspect and re-arm the hit signal on a background thread once the enqueued GPU work
    completes, for mined replays whose step could not attach the winner check. One sweep
    per device at a time, which also covers work enqueued while it runs; it counts as a
    pending continuation."""
    global _pending_completions_count
    index = cuda_device_index(device)
    signal = _HIT_SIGNALS.get(index)
    if signal is None:
        return
    event = torch.cuda.Event()
    event.record()
    with _hit_sweep_lock:
        if index in _hit_sweep_active:
            _hit_sweep_latest[index] = event
            return
        _hit_sweep_active.add(index)
    with _completion_cond:
        _pending_completions_count += 1

    def finish(release: bool) -> None:
        global _pending_completions_count
        if release:
            with _hit_sweep_lock:
                _hit_sweep_active.discard(index)
                _hit_sweep_latest.pop(index, None)
        with _completion_cond:
            _pending_completions_count -= 1
            _completion_cond.notify_all()

    def sweep() -> None:
        released = False
        try:
            torch.cuda.set_device(index)
            released = _sweep_until_caught_up(index, signal, event)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            _LOGGER.opt(exception=True).warning("graph hit sweep failed; hit dropped")
        finally:
            finish(not released)

    try:
        threading.Thread(target=sweep, name="graph-hit-sweep", daemon=True).start()
    except BaseException:
        finish(True)
        raise


def _sweep_until_caught_up(index: int, signal: "HitSignal", event: torch.cuda.Event) -> bool:
    """Inspect once ``event``'s work completes, then again after any work enqueued meanwhile,
    and release the device's sweep; True once released."""
    pending: torch.cuda.Event | None = event
    while pending is not None:
        pending.synchronize()
        _sweep_hit_signal(signal)
        with _hit_sweep_lock:
            pending = _hit_sweep_latest.pop(index, None)
            if pending is None:
                _hit_sweep_active.discard(index)
    return True


def _sweep_hit_signal(signal: "HitSignal") -> None:
    """Poll for a winner slot until the hit is inspected or the deadline passes."""
    deadline = time.monotonic() + _HIT_SWEEP_TIMEOUT_S
    while signal.doorbell():
        if WINNER_LEASES.try_acquire(runtime_settings().winner_check_inflight_limit):
            manager = try_get_async_manager()
            if manager is not None and manager.get_mining_job() is not None:
                # The callback releases its winner lease itself.
                WinnerCheckCallback(signal=signal, leases=WINNER_LEASES, manager=manager)()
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


def fallback_ready(m_bucket: int, state: LayerState) -> bool:
    """Whether warmup compiled ``state``'s B' fallback at ``m_bucket``."""
    with _variant_lock:
        return (m_bucket, state.n, state.k) in _ready_fallbacks


def warm_unmined_gemm(state: LayerState) -> bool:
    """Compile the B' fallback at every graph bucket, so no capture compiles it."""
    from ..serving import unmined_dense_forward

    device = state.weight.device
    for m_bucket in graphs.BUCKETS:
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
    """A captured MoE launch's admitted job, the device's freeze slot and the layer's
    tile-rows counter, all primed before the capture (a capture allocates nothing)."""

    ctx: JobContext
    slot: "MoeFreezeSlot"
    tile_rows: torch.Tensor  # (1,) int64

    @classmethod
    def primed(cls, state: LayerState, ctx: JobContext) -> "MoeCapture | None":
        """None when ``graphs.prime_moe_launches`` primed no slot or counter for it."""
        slot = graphs.moe_freeze_slot(state.weight.device)
        tile_rows = graphs.moe_tile_rows_counter(state.layer_id)
        if slot is None or tile_rows is None:
            return None
        return cls(ctx, slot, tile_rows)


def mine_moe_launch_captured(
    state: LayerState,
    m_bucket: int,
    planes: PlanesInput,
    topk_ids: torch.Tensor,
    capture: MoeCapture,
) -> tuple[MoeOutput, MoeRouting]:
    """Record one mined MoE launch and its epilogue into the graph being captured, over
    committed ``planes`` (zero-padded to ``m_bucket``) and local ``topk_ids`` (id
    ``state.experts`` is a dropped route); ``capture`` was admitted for this bucket. Returns
    the permuted expert output and its routing. The epilogue credits through
    ``capture.tile_rows`` and freezes a hit into ``capture.slot``. Bad planes fail before
    any kernel is recorded."""
    from pearl_gemm import moe_launch_epilogue, pre_quant_output_shapes

    rows = planes.codes.shape[0]
    codes_shape, scales_shape = pre_quant_output_shapes(rows, state.k)
    if planes.codes.shape != codes_shape or planes.scales.shape != scales_shape:
        raise ValueError(
            f"expected planes {codes_shape} / {scales_shape}, "
            f"got {tuple(planes.codes.shape)} / {tuple(planes.scales.shape)}"
        )
    if planes.codes.dtype != torch.int8 or planes.scales.dtype != torch.bfloat16:
        raise ValueError("captured planes require int8 codes and bfloat16 scales")
    if planes.codes.device != state.weight.device or planes.scales.device != state.weight.device:
        raise ValueError(f"planes on {planes.codes.device}, layer on {state.weight.device}")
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
        planes,
        signal,
        layer_id=state.layer_id,
        record_hits=True,
        routing=routing,
        a_leaf=leaf,
        m=m_bucket,
        swiglu=state.swiglu,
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
    graphs.record_captured_launch(state.layer_id, 0, bucket=m_bucket)
    return c, routing


def _warm_moe_kernels(state: LayerState, *, gathered_rows: bool) -> None:
    """The decode pad launches (gate/up and down) and, with gathered-row buckets, the B2'
    down quantization of the FP8 SwiGLU rows they emit."""
    from ..moe.decode_pad import linked_down, warm_layer, warm_scaled_rows

    if graphs.enabled():
        warm_layer(state)
    down = linked_down(state) if gathered_rows else None
    if down is not None:
        warm_scaled_rows(down)


def warmup_layer_variants(state: LayerState) -> bool:
    """Compile ``state``'s pipeline variants (and its B' fallback) off the serving path."""
    assert state.buffers is not None
    device = state.weight.device
    config = mining_configuration(state.k, state.n, state.experts, device=state.committed_device)
    buckets = graphs.layer_buckets(state)
    for m_bucket in buckets:
        if not mining_producer_admission_open():
            return False
        variant = (m_bucket, state.n, state.k, state.experts, state.top_k)
        with _variant_lock:
            if variant in _ready_variants or variant in _failed_variants:
                continue
        failure: Exception | None = None
        try:
            dummy = torch.zeros(m_bucket, state.k, dtype=torch.bfloat16, device=device)
            leaf = activation_commit_leaf(m_bucket, state.k, device)
            routing = (
                round_robin_routing(
                    m_bucket, state.experts, state.top_k, state.buffers.key_a_dev, chunk_size=leaf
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
                swiglu=state.swiglu,
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            failure = exc
        finally:
            ev = torch.cuda.Event()
            ev.record()
            ev.synchronize()
        if failure is not None:
            with _variant_lock:
                _failed_variants.add(variant)
            _LOGGER.opt(exception=failure).warning(
                f"pipeline variant m={m_bucket}, n={state.n}, k={state.k} failed to "
                f"compile; {state.layer_name} will not mine at this bucket"
            )
            continue
        if not mining_producer_admission_open():
            return False
        with _variant_lock:
            _ready_variants.add(variant)
        _LOGGER.info(
            f"pipeline variant ready: m={m_bucket}, n={state.n}, k={state.k} ({state.layer_name})"
        )
    if state.experts:
        _warm_moe_kernels(state, gathered_rows=bool(buckets))
    # An MoE layer's B' serve compiles in vLLM's eager warm-up forward of each graph size.
    if state.unmined_workspace is not None and not state.experts and not warm_unmined_gemm(state):
        return False
    return all(variant_ready(m_bucket, state) for m_bucket in buckets)
