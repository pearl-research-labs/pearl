"""Re-read a mined layer's BF16 rows from its checkpoint, exactly as the load-time encode saw
them: a layer's ``plane_source``, from which a proof regenerates the committed rows it opens
on the CPU (:func:`..layer_state.regenerate_planes`) without a host copy of the planes.
"""

import json
import os
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

_INDEX = "model.safetensors.index.json"
_SINGLE = "model.safetensors"


def _checkpoint_dir(model: str, revision: str | None) -> Path:
    if os.path.isdir(model):
        return Path(model)
    from huggingface_hub import snapshot_download

    # The weights are already in the cache vLLM loaded them from.
    return Path(
        snapshot_download(
            model, revision=revision, allow_patterns=[_INDEX, _SINGLE], local_files_only=True
        )
    )


@lru_cache(maxsize=4)
def _weight_map(directory: Path) -> dict[str, str]:
    index = directory / _INDEX
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(directory / _SINGLE, framework="pt", device="cpu") as f:
        return dict.fromkeys(f.keys(), _SINGLE)


def _requant_ue8m0_cpu(
    data: torch.Tensor, scale: torch.Tensor, block: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU UE8M0 block requantization matching vLLM's ``requant_weight_ue8m0_inplace``
    bit for bit, without its ``torch.compile`` or any CUDA device."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max

    bm, bk = int(block[0]), int(block[1])
    rows, cols = data.shape
    m, k = -(-rows // bm) * bm, -(-cols // bk) * bk
    if (m, k) != (rows, cols):
        # vLLM's per-block cast zero-pads partial blocks; zeros do not change a block's amax.
        data = torch.nn.functional.pad(data.to(torch.float32), (0, k - cols, 0, m - rows))
    w_view = data.to(torch.float32).view(m // bm, bm, k // bk, bk)
    s_view = scale.to(torch.float32).view(m // bm, 1, k // bk, 1)
    x_view = w_view * s_view
    x_amax = x_view.abs().amax(dim=(1, 3), keepdim=True).clamp(1e-4)
    _, fp8_max = get_fp8_min_max()
    sf = x_amax * (1.0 / float(fp8_max))
    sf = torch.exp2(torch.ceil(torch.log2(sf.abs())))
    x_scaled = (x_view * torch.reciprocal(sf)).to(torch.float8_e4m3fn)
    return x_scaled.view(m, k)[:rows, :cols], sf.view(m // bm, k // bk)


def _block_fp8_scale_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """A per-block scale as float32: float scales as-is, UE8M0 (``float8_e8m0fnu`` or raw
    ``uint8`` exponent bits, bias 127) placed into the float32 exponent field."""
    if scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        bits = scale.view(torch.uint8).to(torch.int32)
        return (bits << 23).view(torch.float32)
    if not scale.is_floating_point():
        raise ValueError(f"block-fp8 scale dtype {scale.dtype} is not a float or UE8M0 scale")
    return scale.to(torch.float32)


class BlockFp8Rows:
    """A block-scaled FP8 ``(n, k)`` weight read as exactly dequantized BF16 row slices
    (FP32 product, one rounding), so a caller reading it in row chunks never holds the whole
    BF16 weight. ``scale`` is ``(ceil(n / block_n), ceil(k / block_k))`` float32 or UE8M0 on
    the weight's device; the rows come out on that device."""

    def __init__(self, data: torch.Tensor, scale: torch.Tensor, block_n: int, block_k: int):
        if type(block_n) is not int or type(block_k) is not int or block_n <= 0 or block_k <= 0:
            raise ValueError(f"block_n and block_k must be positive ints, got {(block_n, block_k)}")
        if data.dtype != torch.float8_e4m3fn or data.dim() != 2:
            raise ValueError(
                f"block-fp8 dequant needs a 2D float8_e4m3fn weight, got {data.dtype} "
                f"{tuple(data.shape)}"
            )
        if scale.device != data.device:
            raise ValueError(
                f"block-fp8 weight is on {data.device} but its scale is on {scale.device}"
            )
        n, k = data.shape
        expected = (-(-n // block_n), -(-k // block_k))
        if tuple(scale.shape) != expected:
            raise ValueError(
                f"block-fp8 scale {tuple(scale.shape)} with block {(block_n, block_k)} "
                f"does not tile weight ({n}, {k}); expected {expected}"
            )
        self._data = data
        self._scale = _block_fp8_scale_to_fp32(scale)
        self._cols = torch.arange(k, device=data.device) // block_k
        self._block_n = block_n
        self.shape = (n, k)

    def __getitem__(self, rows: slice) -> torch.Tensor:
        start, stop, step = rows.indices(self.shape[0])
        if step != 1:
            raise ValueError("block-fp8 rows are read in contiguous slices")
        out = torch.empty(
            max(stop - start, 0), self.shape[1], dtype=torch.bfloat16, device=self._data.device
        )
        # One block row at a time: the scale is constant down a block row.
        row = start
        while row < stop:
            block = row // self._block_n
            end = min((block + 1) * self._block_n, stop)
            row_scale = self._scale[block][self._cols]
            out[row - start : end - start] = (self._data[row:end].to(torch.float32) * row_scale).to(
                torch.bfloat16
            )
            row = end
        return out


class _CheckpointTensors:
    def __init__(self, model: str, revision: str | None):
        self._dir = _checkpoint_dir(model, revision)
        self._map = _weight_map(self._dir)

    def has(self, name: str) -> bool:
        return name in self._map

    def shape(self, name: str) -> tuple[int, ...]:
        with safe_open(self._dir / self._map[name], framework="pt", device="cpu") as f:
            return tuple(f.get_slice(name).get_shape())

    def read(self, name: str, start: int, stop: int) -> torch.Tensor:
        with safe_open(self._dir / self._map[name], framework="pt", device="cpu") as f:
            return f.get_slice(name)[start:stop]


def _bf16_rows(
    tensors: _CheckpointTensors,
    name: str,
    start: int,
    stop: int,
    total: int,
    block: tuple[int, int] | None,
    ue8m0: bool,
) -> torch.Tensor:
    """BF16 rows ``start:stop`` of checkpoint weight ``name`` (pure CPU)."""
    scale_name = f"{name}_scale_inv"
    if block is None or not tensors.has(scale_name):
        return tensors.read(name, start, stop).to(torch.bfloat16)
    bn, bk = block
    lo, hi = start // bn * bn, min(-(-stop // bn) * bn, total)
    data = tensors.read(name, lo, hi)
    scale = tensors.read(scale_name, lo // bn, -(-hi // bn))
    if ue8m0:
        # vLLM's requant_weight_ue8m0_inplace takes FP32 block scales; this CPU copy of it
        # cannot vouch for rows of any other scale.
        if scale.dtype != torch.float32:
            raise ValueError(
                f"{scale_name}: UE8M0 requantization needs FP32 scales, got {scale.dtype}"
            )
        data, scale = _requant_ue8m0_cpu(data, scale, (bn, bk))
    return BlockFp8Rows(data, scale, bn, bk)[start - lo : stop - lo]


class CheckpointExpertRows:
    """``rows -> (rows, k)`` BF16 on CPU of one MoE layer's stacked local expert weights: each
    expert's rows are its ``projs`` in order (``gate_proj`` then ``up_proj`` by default, as
    vLLM's ``_load_w13`` stacks them; ``("down_proj",)`` for the w2 stack). ``global_experts``
    maps each local stack slot (an expert-parallel rank's rank-local stack) to its checkpoint
    expert id. A block-FP8 checkpoint (``block``) dequantizes like :class:`CheckpointLinearRows`;
    ``interleave`` reads a fused-SwiGLU layer's committed order (``interleave_gate_up``: blocks
    of that many gate rows, then the matching up rows)."""

    def __init__(
        self,
        prefix: str,
        global_experts: Sequence[int],
        n_e: int,
        model: str,
        revision: str | None,
        *,
        projs: tuple[str, ...] = ("gate_proj", "up_proj"),
        block: tuple[int, int] | None = None,
        ue8m0: bool = False,
        interleave: int = 0,
    ):
        if n_e % len(projs):
            raise ValueError(f"{prefix}: n_e={n_e} does not stack {projs}")
        if interleave and (len(projs) != 2 or n_e % (2 * interleave)):
            raise ValueError(f"{prefix}: cannot interleave {projs} of n_e={n_e} by {interleave}")
        self._prefix = prefix
        self._experts = tuple(int(e) for e in global_experts)
        self._projs = projs
        self._n_e = n_e
        self._part_rows = n_e // len(projs)
        self._block, self._ue8m0, self._interleave = block, ue8m0, interleave
        self._tensors = _CheckpointTensors(model, revision)

    def _checkpoint_row(self, within: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(proj index, row in that projection)`` of committed rows ``within`` an expert."""
        if not self._interleave:
            return within // self._part_rows, within % self._part_rows
        pair = 2 * self._interleave
        block, offset = within // pair, within % pair
        return offset // self._interleave, block * self._interleave + offset % self._interleave

    def __call__(self, rows: slice) -> torch.Tensor:
        start, stop = _contiguous(rows, len(self._experts) * self._n_e)
        if start == stop:
            first = f"{self._prefix}.{self._experts[0]}.{self._projs[0]}.weight"
            return torch.empty(0, self._tensors.shape(first)[1], dtype=torch.bfloat16)
        committed = torch.arange(start, stop)
        local, within = committed // self._n_e, committed % self._n_e
        proj, row = self._checkpoint_row(within)
        out = torch.empty(committed.numel(), 0, dtype=torch.bfloat16)
        for expert in local.unique().tolist():
            for index, name in enumerate(self._projs):
                mask = (local == expert) & (proj == index)
                if not bool(mask.any()):
                    continue
                wanted = row[mask]
                start, stop = int(wanted.min()), int(wanted.max()) + 1
                read = _bf16_rows(
                    self._tensors,
                    f"{self._prefix}.{self._experts[expert]}.{name}.weight",
                    start,
                    stop,
                    self._part_rows,
                    self._block,
                    self._ue8m0,
                )
                if out.shape[1] == 0:
                    out = torch.empty(committed.numel(), read.shape[1], dtype=torch.bfloat16)
                out[mask] = read[wanted - start]
        return out


class CheckpointLinearRows:
    """``rows -> (rows, k)`` BF16 on CPU of a dense linear stored whole in the checkpoint as
    ``<prefix>.weight`` (BF16, or block FP8 with ``weight_scale_inv``)."""

    def __init__(
        self,
        prefix: str,
        n: int,
        k: int,
        block: tuple[int, int] | None,
        model: str,
        revision: str | None,
        *,
        ue8m0: bool = False,
    ):
        self._name = f"{prefix}.weight"
        self._tensors = _CheckpointTensors(model, revision)
        if not self._tensors.has(self._name):
            raise ValueError(f"the checkpoint stores no {self._name}")
        shape = self._tensors.shape(self._name)
        if shape != (n, k):
            raise ValueError(f"{self._name} is {shape} in the checkpoint, the layer ({n}, {k})")
        self._n, self._k, self._block, self._ue8m0 = n, k, block, ue8m0

    def __call__(self, rows: slice) -> torch.Tensor:
        start, stop = _contiguous(rows, self._n)
        if start == stop:
            return torch.empty(0, self._k, dtype=torch.bfloat16)
        return _bf16_rows(self._tensors, self._name, start, stop, self._n, self._block, self._ue8m0)


def _contiguous(rows: slice, total: int) -> tuple[int, int]:
    """``rows`` normalized against ``total`` rows; stepped slices are refused."""
    start, stop, step = rows.indices(total)
    if step != 1:
        raise ValueError("checkpoint rows are read in contiguous slices")
    return start, max(start, stop)


def local_global_experts(expert_map: torch.Tensor | None, local_experts: int) -> list[int]:
    """Global expert id of each local expert slot (expert parallelism), in stack order."""
    if expert_map is None:
        return list(range(local_experts))
    ids = [-1] * local_experts
    for global_id, local in enumerate(expert_map.tolist()):
        if local >= 0:
            ids[local] = global_id
    if -1 in ids:
        raise ValueError(
            f"expert map covers {local_experts - ids.count(-1)} of {local_experts} local experts"
        )
    return ids
