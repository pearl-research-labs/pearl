"""Truncated GLM-5.3 FP8 checkpoint with its MTP layer, for end-to-end GPU tests.

Keeps decoder layers ``0..num_layers-1`` plus the MTP layer (checkpoint layer 78),
renumbered to ``num_layers`` so vLLM's MTP drafter finds it at
``num_hidden_layers``, and the first ``num_experts`` routed experts of every MoE
layer (router rows sliced to match), so a two-rank expert-parallel group holds
the 32 local experts of one GLM-5.3 EP8 rank. Shards whose tensors are all kept
unchanged are symlinked; every other shard is rewritten with its kept tensors.
"""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MTP_LAYER = 78
_INDEX = "model.safetensors.index.json"
_SIDE_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)
_LAYER = re.compile(r"^model\.layers\.(\d+)\.")
_EXPERT = re.compile(r"\.mlp\.experts\.(\d+)\.")
_ROUTER = (".mlp.gate.weight", ".mlp.gate.e_score_correction_bias")
_PER_LAYER_CONFIG = ("indexer_types", "mlp_layer_types")


def _layer(name: str) -> int | None:
    match = _LAYER.match(name)
    return None if match is None else int(match.group(1))


def _renamed(name: str, num_layers: int, num_experts: int) -> str | None:
    """Name of ``name`` in the truncated checkpoint, or None when it is dropped."""
    expert = _EXPERT.search(name)
    if expert is not None and int(expert.group(1)) >= num_experts:
        return None
    layer = _layer(name)
    if layer is None or layer < num_layers:
        return name
    if layer == MTP_LAYER:
        return _LAYER.sub(f"model.layers.{num_layers}.", name, count=1)
    return None


def _kept_tensor(reader, name: str, num_experts: int) -> torch.Tensor:
    tensor = reader.get_tensor(name)
    return tensor[:num_experts].clone() if name.endswith(_ROUTER) else tensor


def _truncated_config(config: dict, num_layers: int, num_experts: int) -> dict:
    config = dict(config, num_hidden_layers=num_layers, n_routed_experts=num_experts)
    for key in _PER_LAYER_CONFIG:
        if config.get(key) is not None:
            config[key] = config[key][:num_layers]
    quant = dict(config["quantization_config"])
    quant["modules_to_not_convert"] = sorted(
        renamed
        for name in quant.get("modules_to_not_convert", ())
        if (renamed := _renamed(name, num_layers, num_experts)) is not None
    )
    config["quantization_config"] = quant
    return config


def _write_shard(source: Path, dst: Path, num_layers: int, num_experts: int) -> dict[str, str]:
    """Link or rewrite one shard; returns the weight map of the tensors it keeps."""
    with safe_open(source, "pt") as reader:
        names = {
            name: _renamed(name, num_layers, num_experts)
            for name in reader.keys()  # noqa: SIM118 - safe_open is not iterable
        }
        kept = {name: new for name, new in names.items() if new is not None}
        if not kept:
            return {}
        if all(name == new and not name.endswith(_ROUTER) for name, new in names.items()):
            dst.symlink_to(source.resolve())
        else:
            tensors = {new: _kept_tensor(reader, name, num_experts) for name, new in kept.items()}
            save_file(tensors, dst, metadata={"format": "pt"})
    return dict.fromkeys(kept.values(), dst.name)


def build_truncated_checkpoint(source: Path, dst: Path, num_layers: int, num_experts: int) -> Path:
    """Write the truncated checkpoint of the GLM-5.3 snapshot ``source`` into ``dst``.

    Idempotent: a complete ``dst`` (its index is written last) is returned as is.
    """
    if (dst / _INDEX).exists():
        return dst
    dst.mkdir(parents=True, exist_ok=True)
    shards = sorted(set(json.loads((source / _INDEX).read_text())["weight_map"].values()))
    weight_map: dict[str, str] = {}
    for shard in shards:
        if (source / shard).exists():
            weight_map |= _write_shard(source / shard, dst / shard, num_layers, num_experts)
    present = {_layer(name) for name in weight_map} - {None}
    missing = set(range(num_layers + 1)) - present
    if missing:
        raise FileNotFoundError(f"{source} lacks the shards of layers {sorted(missing)}")

    config = json.loads((source / "config.json").read_text())
    config = _truncated_config(config, num_layers, num_experts)
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    for name in _SIDE_FILES:
        if (source / name).exists():
            (dst / name).symlink_to((source / name).resolve())
    index = {"metadata": {}, "weight_map": dict(sorted(weight_map.items()))}
    (dst / _INDEX).write_text(json.dumps(index, indent=2))
    return dst
