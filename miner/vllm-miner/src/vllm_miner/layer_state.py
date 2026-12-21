"""Per-layer GPU mining state, FP8 serving fallback, autotune lookup, and dispatch registry."""

import itertools
import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from typing import Any, NamedTuple

import torch
from miner_base.block_submission import PrebuiltCommitment, RegeneratedB
from miner_base.commitment import (
    PlanarCommitment,
    RetainedPlanarCommitment,
    RowsReader,
    commit_planes,
)
from miner_base.prequant import PrequantMatrix
from miner_base.protocol import (
    COMMITMENT_CHUNK_SIZE,
    Device,
    MiningConfiguration,
    local_device,
    noise_seed_b,
)
from miner_utils import get_logger
from pearl_gateway.comm.dataclasses import MiningJob

from .act_quant import open_rows, quantize_per_token
from .b_side.cpu_service import shared_copy
from .mining.gate import cuda_device_index
from .mining.lottery import (
    MOE_LOTTERY_N,
    PACKED_NOISE_K,
    RANK,
    SCALE_BLOCK,
    expert_n,
    is_mineable_shape,
    job_b_tensors,
    select_tile,
)
from .moe.routing import validate_moe_dims

_LOGGER = get_logger(__name__)
_NEXT_LAYER_ID = itertools.count(1)
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_BUILD_CHUNK_ROWS = 4096
# Rows re-encoded per CPU step when a proof regenerates committed planes.
_REGENERATE_CHUNK_ROWS = 1024
# Rows per probe window when checking a plane source against the encoded planes.
_PROBE_ROWS = 64
# Committed-order checkpoint BF16 rows of a mined layer (row slice in, CPU ``(rows, k)`` out).
type PlaneSource = Callable[[slice], torch.Tensor]


# ---------------------------------------------------------------------------
# Autotune config helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _device_config_name(index: int) -> str:
    return torch.cuda.get_device_name(index).lower().replace(" ", "_").replace("-", "_")


def device_config_name(device: torch.device) -> str:
    return _device_config_name(cuda_device_index(device))


@cache
def _load_autotune_config(name: str) -> dict:
    from pearl_gemm.autotune import load_config

    return load_config(name) or {}


def tuned(
    config_name: str,
    kernel: str,
    *,
    legal: Callable[[dict], bool] | None = None,
    require_legal: bool = False,
    exact: bool = False,
    **shape: int,
) -> dict:
    from pearl_gemm.autotune import get_tuned

    return get_tuned(
        kernel,
        _load_autotune_config(config_name),
        legal=legal,
        require_legal=require_legal,
        exact=exact,
        **shape,
    )


def with_committed_leaf(kwargs: dict, chunk_size: int) -> dict:
    """Keep autotune launch knobs while pinning ``chunk_size`` to the committed leaf."""
    from pearl_gemm.tensor_hash_plus_stats._merkle_host import SUPPORTED_THREAD_LOAD_SIZES

    pinned = dict(kwargs)
    pinned["chunk_size"] = chunk_size
    load = pinned.get("thread_load_size", 128)
    if chunk_size % load:
        pinned["thread_load_size"] = max(
            size for size in SUPPORTED_THREAD_LOAD_SIZES if chunk_size % size == 0
        )
    return pinned


# ---------------------------------------------------------------------------
# Job-independent W8A8-FP8 fallback GEMM (used by non-mined forwards & graphs)
# ---------------------------------------------------------------------------


def build_fp8_fallback(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row-scaled FP8 copy of the opened FP10 weight for ``torch._scaled_mm``."""
    n, k = weight.shape
    w_fp8 = torch.empty(n, k, dtype=torch.float8_e4m3fn, device=weight.device)
    w_scale = torch.empty(1, n, dtype=torch.float32, device=weight.device)
    for start in range(0, n, _BUILD_CHUNK_ROWS):
        end = min(start + _BUILD_CHUNK_ROWS, n)
        opened = open_rows(weight[start:end], weight_scale[start:end])
        scale = opened.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / _FP8_MAX
        w_fp8[start:end] = (opened / scale).to(torch.float8_e4m3fn)
        w_scale[0, start:end] = scale.squeeze(1)
    return w_fp8, w_scale


def fp8_fallback_gemm(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_fp8_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dynamic per-token FP8 quant + rowwise ``torch._scaled_mm``."""
    x_fp8, x_scale = quantize_per_token(x2d)
    return torch._scaled_mm(
        x_fp8,
        w_fp8.t(),
        scale_a=x_scale,
        scale_b=w_fp8_scale,
        bias=bias,
        out_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# Per-layer steady buffers, job context, and state registry
# ---------------------------------------------------------------------------


@dataclass
class LayerBuffers:
    """Per-layer GPU buffers allocated once at load and updated in place per job."""

    b_prime: torch.Tensor  # (n, k) float8_e4m3fn
    b_peel: torch.Tensor  # (n, 2R) bfloat16
    alpha_b: torch.Tensor  # (n,) bfloat16
    beta_b: torch.Tensor  # (n,) bfloat16
    inv_alpha_b: torch.Tensor  # (n,) float32
    e2: torch.Tensor  # (n, R) float8_e4m3fn
    f1: torch.Tensor  # (R, k) float8_e4m3fn
    f1_hl: torch.Tensor  # (k, PACKED_NOISE_K) int8
    f2: torch.Tensor  # (R, k) float8_e4m3fn
    f2_hl: torch.Tensor  # (k, PACKED_NOISE_K) int8
    noise_lines: torch.Tensor  # (k, R) float8_e4m3fn
    root_codes: torch.Tensor  # (32,) uint8
    root_scales: torch.Tensor  # (32,) uint8
    tensor_hash_workspace: torch.Tensor  # uint8
    commit_stats: torch.Tensor  # (2 * n*k/512,) float32
    gram: torch.Tensor  # (R, R) float32
    commit_config: Any
    prepare_config: Any
    key_a_dev: torch.Tensor  # (32,) uint8
    key_b_dev: torch.Tensor  # (32,) uint8
    seed_b_dev: torch.Tensor  # (32,) uint8
    noise_key_b_dev: torch.Tensor  # (32,) uint8
    threshold_dev: torch.Tensor  # (32,) uint8


class UnminedGemmWorkspace(NamedTuple):
    """Launch scratch of a layer that serves unmined forwards from its published B'
    (``unmined_gemm``), allocated at load (never in a capture)."""

    # The projection's per-row-tile arrival counters, sized for the largest graph
    # bucket; every launch leaves them zeroed.
    counters: torch.Tensor
    # 32 zero bytes: mixed_gemm's pow key, its never-winning threshold (no
    # lottery value is below zero) and its B stamp (record_hits=False never
    # publishes a record).
    zeros: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> "UnminedGemmWorkspace":
        from pearl_gemm.activation_peel import activation_peel_counters_shape

        from .mining.credit import BUCKETS

        counters_shape = activation_peel_counters_shape(max(BUCKETS))
        return cls(
            counters=torch.zeros(counters_shape, dtype=torch.int32, device=device),
            zeros=torch.zeros(32, dtype=torch.uint8, device=device),
        )


@dataclass
class BProofContext:
    """B side of a proof, verified against GPU/CPU ``seed_b``.

    With host planes (``codes``/``scales``) the CPU Merkle tree is built lazily from them.
    Without (``MINER_PIN_MINING_JOB`` regenerate mode) ``retained`` holds the subtree chaining
    values computed when the B was published (or their pending computation, for a B the GPU
    prepared) and ``regenerate(rows)`` re-encodes the committed rows a proof opens.
    """

    key_b: bytes
    ancestor_header: bytes
    seed_b: bytes
    p_b: bytes
    codes: torch.Tensor | None
    scales: torch.Tensor | None
    commit_leaf: int = COMMITMENT_CHUNK_SIZE
    retained: RetainedPlanarCommitment | Future[RetainedPlanarCommitment] | None = None
    regenerate: RowsReader | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _commitment: PlanarCommitment | None = field(default=None, init=False, repr=False)

    def prebuilt_commitment(self) -> PrebuiltCommitment:
        with self._lock:
            if self._commitment is None:
                commitment = commit_planes([self.codes, self.scales], self.key_b, self.commit_leaf)
                if noise_seed_b(commitment.digest, self.key_b, self.p_b) != self.seed_b:
                    raise RuntimeError("CPU B commitment disagrees with GPU plane roots")
                self._commitment = commitment
            return PrebuiltCommitment(self._commitment, self.key_b)

    def _retained_commitment(self) -> RetainedPlanarCommitment:
        retained = self.retained
        if isinstance(retained, Future):
            retained = retained.result()
        if retained is None:
            raise RuntimeError("B proof context has neither host planes nor retained subtrees")
        if noise_seed_b(retained.digest, self.key_b, self.p_b) != self.seed_b:
            raise RuntimeError("retained B commitment disagrees with the published seed")
        return retained

    def opening(self) -> "BOpening":
        """The B side of an opening: the host planes and their prebuilt tree, or (no host
        planes) a B whose opened rows are regenerated under the retained subtree values."""
        if self.codes is not None:
            return BOpening(self.codes, self.scales, self.prebuilt_commitment(), None)
        assert self.regenerate is not None
        return BOpening(
            None, None, None, RegeneratedB(self._retained_commitment(), self.regenerate)
        )


@dataclass(frozen=True)
class BOpening:
    """``OpenedBlockInfo``'s ``b_codes``/``b_scales``/``b_commitment``/``b_regenerated``."""

    codes: torch.Tensor | None
    scales: torch.Tensor | None
    commitment: PrebuiltCommitment | None
    regenerated: RegeneratedB | None


@dataclass(frozen=True)
class JobContext:
    """Host-side metadata of the job currently loaded into ``LayerState.buffers``."""

    job: MiningJob
    config: MiningConfiguration
    key_a: bytes
    key_b: bytes
    seed_b: bytes
    target: int
    b_proof: BProofContext


@dataclass
class LayerState:
    """Everything one mining-enabled linear or MoE layer carries across forwards."""

    layer_name: str
    layer_id: int
    weight: torch.Tensor  # (n, k) int8, contiguous, CUDA
    weight_scale: torch.Tensor  # (n, k/8) bfloat16, contiguous, CUDA
    weight_cpu: torch.Tensor | None  # None: ``plane_source`` regenerates the planes
    weight_scale_cpu: torch.Tensor | None
    n: int
    k: int
    mineable: bool
    buffers: LayerBuffers | None
    w_fp8: torch.Tensor | None
    w_fp8_scale: torch.Tensor | None
    job_ctx: JobContext | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    disabled_reason: str | None = None
    experts: int = 0
    top_k: int = 0
    # MINER_PIN_MINING_JOB: the checkpoint BF16 rows this layer was encoded from (row slice
    # in, ``(rows, k)`` out), in committed order; replaces the host planes.
    plane_source: PlaneSource | None = None
    # Set on layers that serve unmined forwards from their published B'
    # instead of a weight copy.
    unmined_workspace: UnminedGemmWorkspace | None = None
    # Whether ``buffers`` hold a published B'; never reset, since a disabled
    # layer keeps serving from it.
    b_prime_published: bool = False
    # A fused-SwiGLU MoE layer commits its gate/up rows interleaved
    # (``interleave_gate_up``); its decode launch outputs them in that order.
    swiglu: bool = False
    # An expert-parallel MoE layer's expert count across the group: its unmined
    # serve sizes the grouped tile for this rank's share of the routes.
    global_experts: int | None = None
    # Other tensors viewing ``weight`` / ``weight_scale`` storage (the layer's registered
    # ``nn.Parameter``s), whose metadata eviction rewrites with the planes'.
    plane_aliases: list[torch.Tensor] = field(default_factory=list, repr=False)
    # Why the published B' is half rewritten (a failed in-place publication); the layer's
    # graphs must not serve it again. Never reset.
    serving_weights_corrupted: str | None = None

    @property
    def has_host_planes(self) -> bool:
        return self.weight_cpu is not None

    @property
    def planes_resident(self) -> bool:
        """Whether the GPU codes/scales planes still hold the weight (not evicted)."""
        return self.weight.untyped_storage().nbytes() > self.weight.element_size()

    def host_planes(self, rows: slice = slice(None)) -> tuple[torch.Tensor, torch.Tensor]:
        """The committed host codes and scales of ``rows`` (all by default): the kept mirrors,
        or re-encoded on the CPU from ``plane_source`` (a wrong source fails the proof's
        subtree check)."""
        start, stop, _ = rows.indices(self.n)
        rows = slice(start, stop)
        if self.weight_cpu is not None and self.weight_scale_cpu is not None:
            return self.weight_cpu[rows], self.weight_scale_cpu[rows]
        if self.plane_source is None:
            raise RuntimeError(f"{self.layer_name} keeps no host planes and has no plane source")
        return regenerate_planes(self.plane_source, rows)

    @property
    def lottery_n(self) -> int:
        return expert_n(self.n, self.experts)

    @property
    def committed_device(self) -> Device:
        return local_device(self.weight.device)

    def disable_mining(self, reason: str) -> None:
        with self.lock:
            first_failure = self.disabled_reason is None
            if first_failure:
                self.disabled_reason = reason
            self.mineable = False
            self.job_ctx = None
        if first_failure:
            _LOGGER.error(f"mining disabled for {self.layer_name}: {reason}")


def _mines_on(device: torch.device) -> bool:
    from pearl_gemm.protocol_constants import SM90_CC_MAJOR, SM100_CC_MAJOR, SM120_CC_MAJOR

    return torch.cuda.get_device_capability(device)[0] in (
        SM90_CC_MAJOR,
        SM100_CC_MAJOR,
        SM120_CC_MAJOR,
    )


def _kernels_available() -> bool:
    try:
        import pearl_gemm  # noqa: F401
    except Exception:
        _LOGGER.opt(exception=True).warning("pearl_gemm import failed; layer will not mine")
        return False
    return True


def _grouped_kernel_available(device: torch.device) -> bool:
    if not _kernels_available():
        return False
    from pearl_gemm import supports_grouped_mixed_gemm

    return supports_grouped_mixed_gemm(device)


@lru_cache(maxsize=256)
def _b_configs(config_name: str, n: int, k: int):
    from pearl_gemm import (
        TensorHashConfig,
        default_noisy_quant_config,
        tensor_hash_plus_stats_record_is_legal,
        validate_noisy_quant_config,
    )

    commit = TensorHashConfig(
        **with_committed_leaf(
            tuned(
                config_name,
                "tensor_hash_plus_stats",
                legal=tensor_hash_plus_stats_record_is_legal,
                m=n,
                k=k,
            ),
            COMMITMENT_CHUNK_SIZE,
        )
    )
    prepare = replace(default_noisy_quant_config(), **tuned(config_name, "noisy_quant", m=n, k=k))
    validate_noisy_quant_config(n, k, prepare)
    return commit, prepare


def _allocate_buffers(n: int, k: int, device: torch.device) -> LayerBuffers:
    from pearl_gemm import tensor_hash_workspace_bytes

    commit_config, prepare_config = _b_configs(device_config_name(device), n, k)
    z = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=device)  # noqa: E731
    uploads = {name: z(shape, dtype) for name, (shape, dtype) in job_b_tensors(n, k).items()}
    uploads["alpha_b"].fill_(1)
    uploads["inv_alpha_b"].fill_(1)
    return LayerBuffers(
        **uploads,
        f2_hl=z((k, PACKED_NOISE_K), torch.int8),
        noise_lines=z((k, RANK), torch.float8_e4m3fn),
        root_codes=z((32,), torch.uint8),
        root_scales=z((32,), torch.uint8),
        tensor_hash_workspace=z((tensor_hash_workspace_bytes(n, k, commit_config),), torch.uint8),
        commit_stats=z((2 * (n * k // 512),), torch.float32),
        gram=z((RANK, RANK), torch.float32),
        commit_config=commit_config,
        prepare_config=prepare_config,
        key_a_dev=z((32,), torch.uint8),
        key_b_dev=z((32,), torch.uint8),
        seed_b_dev=z((32,), torch.uint8),
        noise_key_b_dev=z((32,), torch.uint8),
        threshold_dev=z((32,), torch.uint8),
    )


def supports_layer_shape(n: int, k: int) -> bool:
    return k % SCALE_BLOCK == 0 and n % 16 == 0 and k % 16 == 0


def _lottery_family_available(n: int, k: int, device: torch.device) -> bool:
    from pearl_gemm import supports_lottery_family

    tile = select_tile(n, k, device=local_device(device))
    return tile is not None and supports_lottery_family(tile.rows, device)


def can_mine_layer(n: int, k: int, device: torch.device, experts: int = 0) -> bool:
    if not _mines_on(device) or not _kernels_available():
        return False
    if experts and (n % (experts * MOE_LOTTERY_N) or not _grouped_kernel_available(device)):
        return False
    n_e = expert_n(n, experts)
    return (
        supports_layer_shape(n, k)
        and is_mineable_shape(n_e, k, device=local_device(device))
        and _lottery_family_available(n_e, k, device)
    )


def regenerate_planes(source: PlaneSource, rows: slice) -> tuple[torch.Tensor, torch.Tensor]:
    """Host int8 codes and BF16 scales of ``rows`` re-encoded from ``source`` on the CPU, so a
    proof never touches the serving GPU. FP10 blocks lie within a row and the encode is
    device-independent, so this equals the load-time encode bit for bit."""
    if rows.stop <= rows.start:
        raise ValueError(f"cannot regenerate the empty row range {rows}")
    codes, scales = [], []
    for start in range(rows.start, rows.stop, _REGENERATE_CHUNK_ROWS):
        span = slice(start, min(start + _REGENERATE_CHUNK_ROWS, rows.stop))
        pq = PrequantMatrix.encode(source(span).cpu())
        codes.append(pq.int_values)
        scales.append(pq.scales)
    return torch.cat(codes), torch.cat(scales)


def _plane_source_mismatch(
    source: PlaneSource, weight: torch.Tensor, weight_scale: torch.Tensor
) -> str | None:
    """Why ``source`` does not reproduce the just-encoded GPU planes through the proof-time
    regeneration, or None. Probes the first, middle and last rows (an MoE gate/up stack puts
    ``up`` in the second half), so a wrong expert or shard mapping shows up at load."""
    n = weight.shape[0]
    probe_rows = min(n, _PROBE_ROWS)
    for start in sorted({0, n // 2 - (n // 2) % probe_rows, n - probe_rows}):
        rows = slice(start, start + probe_rows)
        try:
            codes, scales = regenerate_planes(source, rows)
        except Exception as exc:  # noqa: BLE001 -- any failure keeps the host planes
            return f"source failed on rows {start}:{rows.stop} ({type(exc).__name__}: {exc})"
        if not (
            torch.equal(codes, weight[rows].cpu())
            and torch.equal(scales.view(torch.int16), weight_scale[rows].cpu().view(torch.int16))
        ):
            return f"rows {start}:{rows.stop} re-encode differently"
    return None


def evict_resident_planes(state: LayerState) -> None:
    """Free a layer's GPU codes/scales planes in place once its B is published; proofs
    read opened rows from the host planes or regenerate them from ``plane_source``. Each
    storage shrinks to one element and the
    planes and their ``plane_aliases`` keep their shape with zero strides, so every view stays
    in bounds. The registry is re-keyed under its lock. Idempotent."""
    if state.plane_source is None and state.weight_cpu is None:
        raise RuntimeError(f"{state.layer_name} cannot regenerate its planes; not evicting them")
    with state.lock, _REGISTRY_LOCK:
        if not state.planes_resident:
            return
        old_ptr = state.weight.data_ptr()
        for plane in (state.weight, state.weight_scale):
            storage = plane.untyped_storage()
            views = [plane] + [
                alias
                for alias in state.plane_aliases
                if alias.untyped_storage().data_ptr() == storage.data_ptr()
            ]
            storage.resize_(plane.element_size())
            with torch.no_grad():
                for view in views:
                    view.set_(storage, 0, view.shape, (0,) * view.dim())
        if _STATE_REGISTRY.get(old_ptr) is state:
            del _STATE_REGISTRY[old_ptr]
            _STATE_REGISTRY[state.weight.data_ptr()] = state


def _interleaved_gate_up(bf16_weight: torch.Tensor, experts: int) -> torch.Tensor:
    """Each expert's gate/up rows in the order a fused-SwiGLU launch reads them."""
    if not experts:
        raise ValueError("swiglu is an MoE gate/up layout")
    from pearl_gemm.grouped_mixed_gemm import interleave_gate_up

    n, k = bf16_weight.shape
    return interleave_gate_up(bf16_weight.view(experts, n // experts, k)).view(n, k)


def _host_plane(plane: torch.Tensor) -> torch.Tensor:
    """The host copy of an encoded plane the CPU B helper and proofs read: in memory, or
    (MINER_HOST_PLANES_DIR) mapped from a file on local disk."""
    from .settings import miner_settings

    return shared_copy(plane, directory=miner_settings().host_planes_dir)


def create_layer_state(
    layer_name: str,
    bf16_weight: torch.Tensor,
    *,
    experts: int = 0,
    top_k: int = 0,
    plane_source: PlaneSource | None = None,
    serve_from_published_weights: bool = False,
    swiglu: bool = False,
    global_experts: int | None = None,
) -> LayerState:
    """Encode a loaded BF16 weight and allocate steady per-job mining buffers.

    A ``plane_source`` that reproduces the encoded planes (committed row order) replaces the
    host mirrors. ``serve_from_published_weights`` serves unmined forwards from the published
    B' instead of an FP8 weight copy. ``swiglu`` (MoE) commits gate/up rows interleaved."""
    if bf16_weight.dtype != torch.bfloat16 or bf16_weight.dim() != 2 or not bf16_weight.is_cuda:
        raise ValueError(
            f"expected a 2D CUDA bfloat16 weight, got {bf16_weight.dtype} "
            f"{tuple(bf16_weight.shape)} on {bf16_weight.device}"
        )
    n, k = bf16_weight.shape
    if not supports_layer_shape(n, k):
        raise ValueError(f"unsupported mining shape n={n}, k={k}")
    if experts or top_k:
        validate_moe_dims(experts, top_k)
    if swiglu:
        bf16_weight = _interleaved_gate_up(bf16_weight, experts)

    pq = PrequantMatrix.encode(bf16_weight)
    weight = pq.int_values.contiguous()
    weight_scale = pq.scales.contiguous()
    w_fp8 = w_fp8_scale = workspace = None
    if serve_from_published_weights:
        workspace = UnminedGemmWorkspace.allocate(weight.device)
    else:
        w_fp8, w_fp8_scale = build_fp8_fallback(weight, weight_scale)

    if not can_mine_layer(n, k, weight.device, experts):
        raise RuntimeError(f"layer {layer_name} (n={n}, k={k}) is not mineable on this device")

    if plane_source is not None:
        mismatch = _plane_source_mismatch(plane_source, weight, weight_scale)
        if mismatch is not None:
            _LOGGER.warning(
                f"{layer_name}: plane source does not reproduce the committed planes "
                f"({mismatch}); keeping host planes"
            )
            plane_source = None

    return LayerState(
        experts=experts,
        top_k=top_k,
        layer_name=layer_name,
        layer_id=next(_NEXT_LAYER_ID),
        weight=weight,
        weight_scale=weight_scale,
        weight_cpu=_host_plane(weight) if plane_source is None else None,
        weight_scale_cpu=_host_plane(weight_scale) if plane_source is None else None,
        plane_source=plane_source,
        n=n,
        k=k,
        mineable=True,
        buffers=_allocate_buffers(n, k, weight.device),
        w_fp8=w_fp8,
        w_fp8_scale=w_fp8_scale,
        unmined_workspace=workspace,
        swiglu=swiglu,
        global_experts=global_experts,
    )


def install_fp8_fallback(state: LayerState) -> None:
    """Serve a B' layer's unmined forwards from an FP8 weight copy instead
    (its B' could not be published before serving)."""
    state.w_fp8, state.w_fp8_scale = build_fp8_fallback(state.weight, state.weight_scale)
    state.unmined_workspace = None


_STATE_REGISTRY: dict[int, LayerState] = {}
_LAYER_ID_REGISTRY: dict[int, LayerState] = {}
_REGISTRY_LOCK = threading.RLock()


def register_state(state: LayerState) -> None:
    if not state.weight.is_contiguous():
        raise RuntimeError("mining weight must be contiguous for data_ptr lookup")
    if not 0 < state.layer_id < 2**32:
        raise RuntimeError(f"mining layer id must fit uint32, got {state.layer_id}")
    pointer = state.weight.data_ptr()
    with _REGISTRY_LOCK:
        pointer_owner = _STATE_REGISTRY.get(pointer)
        id_owner = _LAYER_ID_REGISTRY.get(state.layer_id)
        if pointer_owner is not None and pointer_owner is not state:
            raise RuntimeError(f"mining weight pointer {pointer} is already registered")
        if id_owner is not None and id_owner is not state:
            raise RuntimeError(f"mining layer id {state.layer_id} is already registered")
        _STATE_REGISTRY[pointer] = state
        _LAYER_ID_REGISTRY[state.layer_id] = state


def unregister_state(state: LayerState) -> None:
    with _REGISTRY_LOCK:
        pointer = state.weight.data_ptr()
        if _STATE_REGISTRY.get(pointer) is state:
            del _STATE_REGISTRY[pointer]
        if _LAYER_ID_REGISTRY.get(state.layer_id) is state:
            del _LAYER_ID_REGISTRY[state.layer_id]


def lookup_state(weight: torch.Tensor) -> LayerState:
    with _REGISTRY_LOCK:
        state = _STATE_REGISTRY.get(weight.data_ptr())
    if state is None:
        raise RuntimeError(
            "mining state for weight tensor was not registered; "
            "process_weights_after_loading() must run before execution"
        )
    return state


def lookup_state_by_layer_id(layer_id: int) -> LayerState:
    with _REGISTRY_LOCK:
        state = _LAYER_ID_REGISTRY.get(layer_id)
    if state is None:
        raise RuntimeError(f"unknown mining layer id {layer_id}")
    return state


def all_states() -> list[LayerState]:
    with _REGISTRY_LOCK:
        return list(_STATE_REGISTRY.values())


def clear_state_registry() -> None:
    with _REGISTRY_LOCK:
        _STATE_REGISTRY.clear()
        _LAYER_ID_REGISTRY.clear()
