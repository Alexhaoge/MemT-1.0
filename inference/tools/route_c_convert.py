#!/usr/bin/env python3
"""Route C offline converter: MemT-1.0-Flash -> native DeepSeek-V4 backbone + MemT memory.

The published MemT-1.0-Flash checkpoint (``MemT-1.0-Flash/``) uses the Hugging Face
DeepSeek-V4 namespace (``model.layers.N.self_attn.q_a_proj.weight``, fused 3-D expert
tensors, plus 300 ``*.self_attn.memt.*`` memory tensors).  SGLang's native DeepSeek-V4
loader expects the public checkpoint namespace (``layers.N.attn.wq_a.weight``,
per-expert ``ffn.experts.E.w{1,2,3}.weight``) and does not know the memory tensors.

This tool produces:

* ``<output-dir>/backbone/``: native-named safetensors shards + ``model.safetensors.index.json``
  + the route C ``config.json`` shim (optionally, with ``--emit-shim-config``).
* ``<output-dir>/memory/``: the 300 memory tensors under their **original** HF names
  (for the plugin's ``DeepSeekMemoryBlock`` / ``classify_memory``) in separate files.
* ``<output-dir>/conversion-report.json``: counts, mapping summary, dtype statistics,
  reference coverage and validation results.

Two modes:

* ``--index-only`` (alias ``--dry-run``): read only ``model.safetensors.index.json`` and
  ``config.json``; map every name, count everything and validate against a public
  DeepSeek-V4-Flash index (``--reference-index``).  No weight file is opened or written.
* real conversion: pass ``--safetensors-dir`` (directory holding the shards listed by
  the MemT index).  Shards are opened one at a time; each source tensor is read once,
  validated (dtype, expert/memory shape) and written through a bounded shard buffer.
  The 576 GB checkpoint is never loaded as a whole.

No sglang import is needed.  Real conversion additionally needs ``torch`` and
``safetensors`` (lazy import, so index-only runs on the standard library alone).

Task: ``tree-18e2944a812c3c37`` / ``route-c`` (design doc ``docs/30-route-c-native-mxfp-hybrid.md``
sections 4, 5, 8; prototype doc ``docs/31-route-c-conversion-prototype.md``).
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_VERSION = 1
TREE_ID = "tree-18e2944a812c3c37"
TASK_ID = "route-c"

#: Memory parameter suffixes of ``MemTMemory`` (15 per memory layer; see
#: ``MemT-1.0-Flash/modeling_memt.py:79-99`` and the plugin's ``DeepSeekMemoryBlock``).
MEMORY_SUFFIXES: tuple[str, ...] = (
    "in_proj.weight",
    "q_norm.weight",
    "q_up.weight",
    "k_group_norm",
    "v_group_norm",
    "k_group_up",
    "v_group_up",
    "b_up.weight",
    "w_up.weight",
    "f_down.weight",
    "g_down.weight",
    "g_down.bias",
    "decay_bias",
    "decay_scale_log",
    "o_norm.weight",
)

#: Tensors kept in FP32 by MemT (``modeling_memt.py:46`` ``_FP32_MODULES``).
#: Matched through the HF source name.
FP32_SOURCE_MARKERS: tuple[str, ...] = (
    ".attn_hc.",
    ".ffn_hc.",
    ".hc_head.",
    ".self_attn.sinks",
    ".position_bias",
    ".e_score_correction_bias",
)

#: Quantization scale names of the public (quantized) V4 index; MemT has none.
SCALE_SUFFIXES: tuple[str, ...] = (
    ".scale",
    ".weight_scale",
    ".weight_scale_inv",
    ".input_scale",
    ".input_scale_inv",
)

#: Expected dtype by source-name rule; used for index-only statistics and to
#: reject accidental casts in real conversion.
DTYPE_BY_RULE = {"bfloat16", "float32", "int32"}
SAFETENSORS_DTYPE_OF = {"bfloat16": "BF16", "float32": "F32", "int32": "I32"}

DEFAULT_MAX_SHARD_BYTES = 8 * 1024**3
DEFAULT_MAX_MEMORY_BYTES = 8 * 1024**3
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"

_MEMORY_RE = re.compile(r"(?:model\.)?layers\.(0|[1-9][0-9]*)\.self_attn\.memt\.(.+)")
_EXPERTS_RE = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")

#: Public DeepSeek-V4-Flash native checkpoint weight namespace (weight-only names;
#: no scales, no mtp).  Every target produced by this converter must match one of
#: these patterns; anything else is reported as unmapped instead of being guessed.
_NATIVE_TARGET_PATTERNS: tuple[str, ...] = (
    r"embed\.weight",
    r"head\.weight",
    r"norm\.weight",
    r"hc_head_(?:fn|base|scale)",
    r"layers\.\d+\.attn_norm\.weight",
    r"layers\.\d+\.ffn_norm\.weight",
    r"layers\.\d+\.hc_attn_(?:fn|base|scale)",
    r"layers\.\d+\.hc_ffn_(?:fn|base|scale)",
    r"layers\.\d+\.attn\.(?:wq_a|wq_b|wkv|q_norm|kv_norm|wo_a|wo_b)\.weight",
    r"layers\.\d+\.attn\.attn_sink",
    r"layers\.\d+\.attn\.compressor\.(?:wkv|wgate|norm)\.weight",
    r"layers\.\d+\.attn\.compressor\.ape",
    r"layers\.\d+\.attn\.indexer\.wq_b\.weight",
    r"layers\.\d+\.attn\.indexer\.weights_proj\.weight",
    r"layers\.\d+\.attn\.indexer\.compressor\.(?:wkv|wgate|norm)\.weight",
    r"layers\.\d+\.attn\.indexer\.compressor\.ape",
    r"layers\.\d+\.ffn\.gate\.(?:weight|bias|tid2eid)",
    r"layers\.\d+\.ffn\.shared_experts\.w[123]\.weight",
    r"layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight",
)
_NATIVE_TARGET_RE = re.compile("|".join(f"(?:{p})" for p in _NATIVE_TARGET_PATTERNS))


class ConversionError(RuntimeError):
    """Fatal, non-reportable conversion error (bad CLI usage or unreadable input)."""


# --------------------------------------------------------------------------- #
# Pure name mapping (no torch / safetensors import)
# --------------------------------------------------------------------------- #
def classify_memory(name: str) -> tuple[int, str] | None:
    """Same contract as the plugin's ``weights.classify_memory`` (weights.py:5-14)."""
    match = _MEMORY_RE.fullmatch(name)
    if match:
        return int(match[1]), match[2]
    if "memt" in name.split("."):
        raise ValueError(f"Malformed DeepSeek memory weight key: {name}")
    return None


def plugin_native_name(name: str) -> str:
    """Verbatim copy of ``MemT-1.0/inference/memt_sglang/models/deepseek/weights.py:native_name``.

    The plugin output is the *internal* sglang loader namespace
    (``model.layers.N.self_attn.wq_a.weight``).  ``hf_to_native_weight_name`` then
    rewrites it to the public checkpoint namespace (``layers.N.attn.wq_a.weight``).
    Copying the rules keeps index-only mode independent of sglang and torch.
    """
    if name.startswith("model.hc_head.hc_"):
        return name.replace("model.hc_head.hc_", "model.hc_head_")
    if name.endswith(".self_attn.sinks"):
        return name.removesuffix("sinks") + "attn_sink"
    for source, target in (("attn_hc.", "hc_attn_"), ("ffn_hc.", "hc_ffn_")):
        name = name.replace("." + source, "." + target)
    # HF nests the indexer inside the main compressor; native owns it on attention.
    name = name.replace(".self_attn.compressor.indexer.", ".self_attn.indexer.")
    if ".self_attn.indexer." in name:
        prefix, suffix = name.split(".self_attn.indexer.", 1)
        mapping = {
            "gate_proj.weight": "compressor.wgate.weight",
            "kv_norm.weight": "compressor.norm.weight",
            "kv_proj.weight": "compressor.wkv.weight",
            "position_bias": "compressor.ape",
            "q_b_proj.weight": "wq_b.weight",
            "scorer.weights_proj.weight": "weights_proj.weight",
        }
        if suffix not in mapping:
            raise ValueError(f"Unknown HF Flash indexer tensor: {name}")
        return prefix + ".self_attn.indexer." + mapping[suffix]
    for source, target in (
        ("q_a_proj", "wq_a"),
        ("q_b_proj", "wq_b"),
        ("q_a_norm", "q_norm"),
        ("kv_proj", "wkv"),
        ("o_a_proj", "wo_a"),
        ("o_b_proj", "wo_b"),
    ):
        name = name.replace(".self_attn." + source + ".", ".self_attn." + target + ".")
    for source, target in (
        ("gate_proj.weight", "wgate.weight"),
        ("kv_proj.weight", "wkv.weight"),
        ("kv_norm.weight", "norm.weight"),
        ("position_bias", "ape"),
    ):
        name = name.replace(".compressor." + source, ".compressor." + target)
    return name


def is_native_target(name: str) -> bool:
    """True if ``name`` is a public DeepSeek-V4 weight-only checkpoint name."""
    return _NATIVE_TARGET_RE.fullmatch(name) is not None


def is_scale_name(name: str) -> bool:
    return name.endswith(SCALE_SUFFIXES)


def expected_dtype(source_name: str) -> str:
    """Dtype MemT stores for a source key, derived from the name only.

    FP32: mHC (``attn_hc``/``ffn_hc``/``hc_head``), attention ``sinks``, compressor
    ``position_bias`` (main + indexer), router ``e_score_correction_bias``.
    int32: hash-router ``tid2eid``.  Everything else (including all memory tensors)
    is BF16.  The real-weight preflight compares the file dtype against this rule;
    nothing is ever cast.
    """
    if source_name.endswith(".mlp.gate.tid2eid"):
        return "int32"
    if any(marker in source_name for marker in FP32_SOURCE_MARKERS):
        return "float32"
    return "bfloat16"


def hf_to_native_weight_name(name: str) -> str:
    """Map one non-fused, non-memory MemT HF key to the public V4 native checkpoint name.

    Public-format differences from the plugin's internal name (see design doc 4.2):
    ``ffn.gate.bias`` (not ``e_score_correction_bias``) for the router bias,
    ``ffn.shared_experts.w{1,3,2}.weight`` for the shared experts, and
    ``ffn.gate.tid2eid`` for the hash tables.
    """
    if classify_memory(name) is not None:
        raise ValueError(f"memory key is not part of the backbone: {name}")
    if _EXPERTS_RE.fullmatch(name):
        raise ValueError(f"fused expert key must be expanded, not renamed: {name}")
    mapped = plugin_native_name(name)
    if mapped == "lm_head.weight":
        return "head.weight"
    if mapped == "model.embed_tokens.weight":
        return "embed.weight"
    if mapped == "model.norm.weight":
        return "norm.weight"
    if mapped.startswith("model.hc_head_"):
        return mapped.removeprefix("model.")
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", mapped)
    if match is None:
        raise ValueError(f"unrecognised MemT HF key: {name} (plugin native name {mapped!r})")
    layer, rest = match.groups()
    # Shared experts: HF gate/up/down -> native w1/w3/w2.
    rest = rest.replace("mlp.shared_experts.gate_proj.", "mlp.shared_experts.w1.")
    rest = rest.replace("mlp.shared_experts.up_proj.", "mlp.shared_experts.w3.")
    rest = rest.replace("mlp.shared_experts.down_proj.", "mlp.shared_experts.w2.")
    # Public V4 stores the router correction bias as ffn.gate.bias; the sglang
    # remapper turns it back into the internal e_score_correction_bias name.
    if rest == "mlp.gate.e_score_correction_bias":
        rest = "mlp.gate.bias"
    if rest.startswith("mlp."):
        rest = "ffn." + rest[len("mlp.") :]
    elif rest.startswith("self_attn."):
        rest = "attn." + rest[len("self_attn.") :]
    elif rest == "input_layernorm.weight":
        rest = "attn_norm.weight"
    elif rest == "post_attention_layernorm.weight":
        rest = "ffn_norm.weight"
    elif rest.startswith("hc_attn_"):
        rest = "hc_attn_" + rest[len("hc_attn_") :]
    elif rest.startswith("hc_ffn_"):
        rest = "hc_ffn_" + rest[len("hc_ffn_") :]
    else:
        raise ValueError(f"unrecognised MemT HF key: {name} (plugin native name {mapped!r})")
    return f"layers.{layer}.{rest}"


def memory_shapes(memt_config: Mapping[str, Any], hidden_size: int) -> dict[str, tuple[int, ...]]:
    """Expected shape of every ``MemTMemory`` parameter (``modeling_memt.py:79-99``)."""

    def _int(key: str) -> int:
        value = memt_config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"memt.{key} must be an int, got {value!r}")
        return value

    heads = _int("num_memory_heads")
    dim = _int("head_dim")
    groups = _int("kv_groups")
    rank = _int("kv_rank")
    q_rank = _int("q_rank")
    gate_rank = _int("gate_rank")
    width = heads * dim
    if groups <= 0 or width % groups:
        raise ValueError(
            f"invalid memt dims: num_memory_heads*head_dim={width} not divisible by kv_groups={groups}"
        )
    shapes: dict[str, tuple[int, ...]] = {
        "in_proj.weight": (q_rank + 2 * groups * rank + 4 * gate_rank, hidden_size),
        "q_norm.weight": (q_rank,),
        "q_up.weight": (width, q_rank),
        "k_group_norm": (groups, rank),
        "v_group_norm": (groups, rank),
        "k_group_up": (groups, width // groups, rank),
        "v_group_up": (groups, width // groups, rank),
        "b_up.weight": (width, gate_rank),
        "w_up.weight": (width, gate_rank),
        "f_down.weight": (width, gate_rank),
        "g_down.weight": (width, gate_rank),
        "g_down.bias": (width,),
        "decay_bias": (width,),
        "decay_scale_log": (heads,),
        "o_norm.weight": (dim,),
    }
    if not memt_config.get("output_gate_bias", True):
        shapes.pop("g_down.bias")
    return shapes


@dataclass(frozen=True)
class ModelDims:
    """Dimensions and structure read from the MemT config; no hard-coded counts."""

    num_layers: int
    num_experts: int
    moe_intermediate: int
    hidden: int
    vocab: int
    num_hash_layers: int
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    memt_layers: tuple[int, ...]
    memt_suffixes: tuple[str, ...]
    memt_shapes: Mapping[str, tuple[int, ...]]

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "ModelDims":
        def _int(key: str) -> int:
            value = config.get(key)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"config.{key} must be an int, got {value!r}")
            return value

        num_layers = _int("num_hidden_layers")
        hidden = _int("hidden_size")
        memt = config.get("memt")
        if not isinstance(memt, Mapping):
            raise ValueError("config.memt is required for the route C conversion")
        layers = memt.get("layers")
        if (
            not isinstance(layers, list)
            or not layers
            or not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in layers)
        ):
            raise ValueError("config.memt.layers must be a non-empty list of ints")
        if len(set(layers)) != len(layers):
            raise ValueError("config.memt.layers contains duplicates")
        for layer in layers:
            if not 0 <= layer < num_layers:
                raise ValueError(f"config.memt.layers entry {layer} outside 0..{num_layers - 1}")
        shapes = memory_shapes(memt, hidden)
        suffix_order = [s for s in MEMORY_SUFFIXES if s in shapes]
        if set(suffix_order) != set(shapes):
            raise ValueError("unexpected memory suffix table")
        layer_types = config.get("layer_types")
        if not isinstance(layer_types, list) or len(layer_types) != num_layers:
            raise ValueError(f"config.layer_types must have num_hidden_layers={num_layers} entries")
        mlp_types = config.get("mlp_layer_types")
        if not isinstance(mlp_types, list) or len(mlp_types) != num_layers:
            raise ValueError(
                f"config.mlp_layer_types must have num_hidden_layers={num_layers} entries"
            )
        unknown_mlp = sorted({t for t in mlp_types if t not in ("hash_moe", "moe")})
        if unknown_mlp:
            raise ValueError(f"unsupported config.mlp_layer_types entries: {unknown_mlp}")
        num_hash_layers = sum(1 for t in mlp_types if t == "hash_moe")
        if "num_hash_layers" in config and config["num_hash_layers"] != num_hash_layers:
            raise ValueError(
                "config.num_hash_layers="
                f"{config['num_hash_layers']} disagrees with mlp_layer_types count {num_hash_layers}"
            )
        return cls(
            num_layers=num_layers,
            num_experts=_int("n_routed_experts"),
            moe_intermediate=_int("moe_intermediate_size"),
            hidden=hidden,
            vocab=_int("vocab_size"),
            num_hash_layers=num_hash_layers,
            layer_types=tuple(layer_types),
            mlp_layer_types=tuple(mlp_types),
            memt_layers=tuple(layers),
            memt_suffixes=tuple(suffix_order),
            memt_shapes=shapes,
        )


@dataclass(frozen=True)
class OutputSpec:
    """One output tensor: a whole source tensor or a contiguous view of a fused expert."""

    source: str
    target: str
    dtype: str
    expert: int | None = None
    part: str | None = None  # None | "gate" | "up" | "down"


@dataclass
class ConversionPlan:
    backbone: dict[str, list[OutputSpec]] = field(default_factory=dict)
    memory: dict[str, OutputSpec] = field(default_factory=dict)
    unmapped: list[dict[str, str]] = field(default_factory=list)
    missing_memory: list[str] = field(default_factory=list)
    target_collisions: list[dict[str, str]] = field(default_factory=list)
    structure_errors: list[str] = field(default_factory=list)
    fused_expert_keys: int = 0

    def specs(self) -> Iterable[OutputSpec]:
        for specs in self.backbone.values():
            yield from specs
        yield from self.memory.values()

    def targets(self) -> list[str]:
        return [spec.target for spec in self.specs()]

    def source_dtype_counts(self) -> collections.Counter[str]:
        return collections.Counter(
            expected_dtype(name) for name in (*self.backbone, *self.memory)
        )

    def output_dtype_counts(self) -> collections.Counter[str]:
        return collections.Counter(spec.dtype for spec in self.specs())


def _expert_specs(name: str, layer: int, kind: str, dims: ModelDims) -> list[OutputSpec]:
    if not 0 <= layer < dims.num_layers:
        raise ValueError(f"expert layer {layer} outside 0..{dims.num_layers - 1}")
    prefix = f"layers.{layer}.ffn.experts"
    specs: list[OutputSpec] = []
    if kind == "gate_up_proj":
        # HF gate_up_proj is [E, 2I, H]; first half along dim 1 is gate -> native w1,
        # second half is up -> native w3 (same split as plugin weights.py:67-79).
        for expert in range(dims.num_experts):
            specs.append(
                OutputSpec(name, f"{prefix}.{expert}.w1.weight", "bfloat16", expert, "gate")
            )
            specs.append(
                OutputSpec(name, f"{prefix}.{expert}.w3.weight", "bfloat16", expert, "up")
            )
    elif kind == "down_proj":
        # HF down_proj is [E, H, I]; expert e -> native w2.weight of shape [H, I].
        for expert in range(dims.num_experts):
            specs.append(
                OutputSpec(name, f"{prefix}.{expert}.w2.weight", "bfloat16", expert, "down")
            )
    else:  # pragma: no cover - regex guards this
        raise ValueError(f"unknown fused expert kind {kind!r}")
    return specs


def plan_checkpoint(source_keys: Iterable[str], dims: ModelDims) -> ConversionPlan:
    """Build the complete index-level plan (pure name logic, works without weights)."""
    plan = ConversionPlan()
    seen_targets: dict[str, str] = {}
    for name in source_keys:
        try:
            memory = classify_memory(name)
        except ValueError as exc:
            plan.unmapped.append({"source": name, "reason": str(exc)})
            continue
        if memory is not None:
            layer, suffix = memory
            if layer not in dims.memt_layers:
                plan.unmapped.append(
                    {
                        "source": name,
                        "reason": f"memory layer {layer} is not listed in config.memt.layers",
                    }
                )
            elif suffix not in dims.memt_suffixes:
                plan.unmapped.append(
                    {
                        "source": name,
                        "reason": f"unknown MemT memory tensor suffix {suffix!r} for layer {layer}",
                    }
                )
            else:
                spec = OutputSpec(name, name, "bfloat16")
                plan.memory[name] = spec
                seen_targets[name] = name
            continue
        if name.startswith("mtp.") or ".mtp." in name:
            plan.unmapped.append(
                {
                    "source": name,
                    "reason": "MTP keys are not part of MemT-1.0-Flash and are intentionally not converted",
                }
            )
            continue
        # attn_hc.scale / ffn_hc.scale are mHC FP32 parameters, not quantization scales.
        if is_scale_name(name) and not name.endswith((".attn_hc.scale", ".ffn_hc.scale")):
            plan.unmapped.append(
                {
                    "source": name,
                    "reason": "quantization scale key is not expected in the BF16 MemT-1.0-Flash checkpoint",
                }
            )
            continue
        expert_match = _EXPERTS_RE.fullmatch(name)
        if expert_match is not None:
            layer = int(expert_match.group(1))
            kind = expert_match.group(2)
            try:
                specs = _expert_specs(name, layer, kind, dims)
            except ValueError as exc:
                plan.unmapped.append(
                    {"source": name, "reason": str(exc)}
                )
                continue
            plan.backbone[name] = specs
            plan.fused_expert_keys += 1
            for spec in specs:
                if spec.target in seen_targets:
                    plan.target_collisions.append(
                        {"target": spec.target, "first": seen_targets[spec.target], "second": name}
                    )
                seen_targets[spec.target] = name
            continue
        try:
            target = hf_to_native_weight_name(name)
        except ValueError as exc:
            plan.unmapped.append({"source": name, "reason": str(exc)})
            continue
        layer_match = re.match(r"layers\.(\d+)\.", target)
        if layer_match is not None and int(layer_match.group(1)) >= dims.num_layers:
            plan.unmapped.append(
                {
                    "source": name,
                    "target": target,
                    "reason": f"layer index outside num_hidden_layers={dims.num_layers}",
                }
            )
            continue
        if not is_native_target(target):
            plan.unmapped.append(
                {
                    "source": name,
                    "target": target,
                    "reason": "mapped name is not in the public DeepSeek-V4 native weight namespace",
                }
            )
            continue
        spec = OutputSpec(name, target, expected_dtype(name))
        plan.backbone[name] = [spec]
        if target in seen_targets:
            plan.target_collisions.append(
                {"target": target, "first": seen_targets[target], "second": name}
            )
        seen_targets[target] = name

    # Every configured memory layer must provide all 15 (or 14 without gate bias) tensors.
    for layer in dims.memt_layers:
        for suffix in dims.memt_suffixes:
            key = f"model.layers.{layer}.self_attn.memt.{suffix}"
            if key not in plan.memory:
                plan.missing_memory.append(key)

    # Cross-check hash-router structure: tid2eid on hash layers, bias on dense layers.
    all_targets = plan.targets()
    tid_targets = [t for t in all_targets if t.endswith(".ffn.gate.tid2eid")]
    bias_targets = [t for t in all_targets if t.endswith(".ffn.gate.bias")]
    if len(tid_targets) != dims.num_hash_layers:
        plan.structure_errors.append(
            f"expected {dims.num_hash_layers} ffn.gate.tid2eid targets (hash_moe layers), found {len(tid_targets)}"
        )
    dense_layers = dims.num_layers - dims.num_hash_layers
    if len(bias_targets) != dense_layers:
        plan.structure_errors.append(
            f"expected {dense_layers} ffn.gate.bias targets (non-hash layers), found {len(bias_targets)}"
        )
    return plan


# --------------------------------------------------------------------------- #
# Route C config shim (pure Python; no transformers / sglang import)
# --------------------------------------------------------------------------- #
def _flat_rope_scaling(source_config: Mapping[str, Any]) -> dict[str, Any]:
    rope = source_config.get("rope_parameters")
    if not isinstance(rope, Mapping) or "compress" not in rope or "main" not in rope:
        raise ValueError(
            "source config has no v5 nested rope_parameters.{main,compress}; "
            "cannot flatten rope_scaling for the V4 code path"
        )
    compress = rope["compress"]
    main = rope["main"]
    flat: dict[str, Any] = {}
    for key in ("beta_fast", "beta_slow", "factor", "original_max_position_embeddings"):
        if key not in compress:
            raise ValueError(f"rope_parameters.compress.{key} is missing")
        flat[key] = compress[key]
    rope_type = compress.get("type", compress.get("rope_type", "yarn"))
    if rope_type != "yarn":
        raise ValueError(f"compress rope type must be yarn, got {rope_type!r}")
    flat["type"] = "yarn"
    return flat


def validate_shim_config(
    shim: Mapping[str, Any], source: Mapping[str, Any] | None = None
) -> list[str]:
    """Return a list of route C shim violations (empty means valid)."""
    errors: list[str] = []
    if shim.get("architectures") != ["DeepseekV4ForCausalLM"]:
        errors.append(
            f"architectures must be ['DeepseekV4ForCausalLM'], got {shim.get('architectures')!r}"
        )
    if shim.get("model_type") != "deepseek_v4":
        errors.append(f"model_type must be 'deepseek_v4', got {shim.get('model_type')!r}")
    num_layers = shim.get("num_hidden_layers")
    if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers <= 0:
        errors.append("num_hidden_layers must be a positive int")
        num_layers = None
    ratios = shim.get("compress_ratios")
    if not isinstance(ratios, list) or not all(
        isinstance(r, int) and not isinstance(r, bool) for r in ratios
    ):
        errors.append("compress_ratios must be a list of ints")
        ratios = None
    elif num_layers is not None and len(ratios) != num_layers:
        errors.append(
            f"compress_ratios must have num_hidden_layers={num_layers} entries, got {len(ratios)}"
        )
    elif any(r not in (0, 4, 128) for r in ratios):
        errors.append("compress_ratios values must be in {0, 4, 128}")
    layer_types = shim.get("layer_types")
    if ratios is not None and isinstance(layer_types, list) and len(layer_types) == len(ratios):
        derived: list[int] = []
        for layer_type in layer_types:
            if layer_type == "sliding_attention":
                derived.append(0)
            elif layer_type == "compressed_sparse_attention":
                derived.append(4)
            elif layer_type == "heavily_compressed_attention":
                derived.append(128)
            else:
                errors.append(f"unsupported layer_types entry {layer_type!r}")
                break
        else:
            if derived != ratios:
                errors.append("compress_ratios disagrees with layer_types")
    num_hash = shim.get("num_hash_layers")
    if not isinstance(num_hash, int) or isinstance(num_hash, bool) or num_hash < 0:
        errors.append("num_hash_layers must be a non-negative int")
    mlp_types = shim.get("mlp_layer_types")
    if isinstance(mlp_types, list) and isinstance(num_hash, int):
        hash_count = sum(1 for t in mlp_types if t == "hash_moe")
        if hash_count != num_hash:
            errors.append(
                f"num_hash_layers={num_hash} disagrees with mlp_layer_types hash_moe count {hash_count}"
            )
    elif source is None:
        # For a shim produced by this tool the structure lists are retained; without
        # them we cannot cross-check the count, which is fine for standalone validation.
        pass
    if "rope_parameters" in shim:
        errors.append("rope_parameters must be removed; sglang prefers it over the flat rope_scaling")
    rope_scaling = shim.get("rope_scaling")
    required = ("beta_fast", "beta_slow", "factor", "original_max_position_embeddings", "type")
    if not isinstance(rope_scaling, Mapping):
        errors.append("rope_scaling must be a flat dict")
    else:
        missing = [key for key in required if key not in rope_scaling]
        if missing:
            errors.append(f"rope_scaling is missing flat keys: {missing}")
        if rope_scaling.get("type") != "yarn":
            errors.append(f"rope_scaling.type must be 'yarn', got {rope_scaling.get('type')!r}")
        if source is not None:
            try:
                expected_flat = _flat_rope_scaling(source)
            except ValueError as exc:
                errors.append(str(exc))
            else:
                if dict(rope_scaling) != expected_flat:
                    errors.append(
                        f"rope_scaling {dict(rope_scaling)!r} disagrees with source rope_parameters.compress {expected_flat!r}"
                    )
    for key in ("rope_theta", "compress_rope_theta"):
        if not isinstance(shim.get(key), (int, float)) or isinstance(shim.get(key), bool):
            errors.append(f"{key} must be numeric")
    if shim.get("num_nextn_predict_layers") != 0:
        errors.append(
            "num_nextn_predict_layers must be 0 (MemT-1.0-Flash has no MTP; none is converted)"
        )
    if "auto_map" in shim:
        errors.append("auto_map must be removed (it points at MemT remote code not shipped in the bundle)")
    if "quantization_config" in shim and not isinstance(shim["quantization_config"], Mapping):
        errors.append("quantization_config must be a dict when present")
    if shim.get("expert_dtype") != "bf16":
        errors.append(f"expert_dtype must be 'bf16', got {shim.get('expert_dtype')!r}")
    if shim.get("dtype") != "bfloat16":
        errors.append(f"dtype must be 'bfloat16', got {shim.get('dtype')!r}")
    n_group = shim.get("n_group")
    topk_group = shim.get("topk_group")
    if n_group is not None and (
        not isinstance(n_group, int) or isinstance(n_group, bool) or n_group <= 0
    ):
        errors.append("n_group must be a positive int")
    if topk_group is not None and (
        not isinstance(topk_group, int) or isinstance(topk_group, bool) or topk_group <= 0
    ):
        errors.append("topk_group must be a positive int")
    if isinstance(n_group, int) and isinstance(topk_group, int) and topk_group != n_group:
        errors.append(f"topk_group={topk_group} must equal n_group={n_group} for V4 grouped routing")
    memt = shim.get("memt")
    if not isinstance(memt, Mapping) or not isinstance(memt.get("layers"), list):
        errors.append("memt block with a layers list must be preserved")
    elif isinstance(num_layers, int):
        bad = [layer for layer in memt["layers"] if not 0 <= layer < num_layers]
        if bad:
            errors.append(f"memt.layers entries outside num_hidden_layers: {bad}")
    if source is not None:
        for key in (
            "num_hidden_layers",
            "hidden_size",
            "n_routed_experts",
            "moe_intermediate_size",
            "num_experts_per_tok",
            "vocab_size",
            "num_nextn_predict_layers",
            "memt",
        ):
            if shim.get(key) != source.get(key):
                errors.append(f"shim field {key!r} differs from the source config")
    return errors


def build_shim_config(
    source_config: Mapping[str, Any],
    quantization_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the route C ``config.json`` shim from the MemT config (design doc 5.3)."""
    config = copy.deepcopy(dict(source_config))
    if config.get("num_nextn_predict_layers", 0) != 0:
        raise ValueError(
            "source config declares num_nextn_predict_layers != 0; "
            "route C only converts the MemT backbone (no MTP)"
        )
    num_layers = config.get("num_hidden_layers")
    layer_types = config.get("layer_types")
    if not isinstance(num_layers, int) or not isinstance(layer_types, list) or len(layer_types) != num_layers:
        raise ValueError("config.layer_types must match num_hidden_layers")
    ratios: list[int] = []
    for layer_type in layer_types:
        if layer_type == "sliding_attention":
            ratios.append(0)
        elif layer_type == "compressed_sparse_attention":
            ratios.append(4)
        elif layer_type == "heavily_compressed_attention":
            ratios.append(128)
        else:
            raise ValueError(f"unsupported layer_types entry {layer_type!r}")
    mlp_types = config.get("mlp_layer_types")
    if not isinstance(mlp_types, list) or len(mlp_types) != num_layers:
        raise ValueError("config.mlp_layer_types must match num_hidden_layers")
    unknown_mlp = sorted({t for t in mlp_types if t not in ("hash_moe", "moe")})
    if unknown_mlp:
        raise ValueError(f"unsupported mlp_layer_types entries: {unknown_mlp}")
    flat_rope = _flat_rope_scaling(config)
    rope = config["rope_parameters"]
    config["architectures"] = ["DeepseekV4ForCausalLM"]
    config["model_type"] = "deepseek_v4"
    config["compress_ratios"] = ratios
    config["num_hash_layers"] = sum(1 for t in mlp_types if t == "hash_moe")
    # V3Config defaults topk_group to 4; V4 grouped routing must use n_group for both.
    config["n_group"] = int(config.get("n_group", 8))
    config["topk_group"] = int(config.get("topk_group", config["n_group"]))
    config["rope_scaling"] = flat_rope
    config["rope_theta"] = rope["main"]["rope_theta"]
    config["compress_rope_theta"] = rope["compress"]["rope_theta"]
    config.pop("rope_parameters", None)
    # The MemT remote-code entry is not shipped inside the converted bundle; the
    # native sglang class is selected through architectures/model_type instead.
    config.pop("auto_map", None)
    config.pop("quantization_config", None)
    if quantization_config is not None:
        if not isinstance(quantization_config, Mapping):
            raise ValueError("quantization_config must be a JSON object")
        config["quantization_config"] = copy.deepcopy(dict(quantization_config))
    errors = validate_shim_config(config, source_config)
    if errors:
        raise ValueError("invalid route C shim config: " + "; ".join(errors))
    return config


# --------------------------------------------------------------------------- #
# Reference coverage (public DeepSeek-V4-Flash index, weight-only, no MTP)
# --------------------------------------------------------------------------- #
def compare_reference(reference_index: str | Path, produced_targets: Iterable[str]) -> dict[str, Any]:
    """Compare produced backbone targets with public V4 weight-only names (no scales, no mtp)."""
    reference = _load_json(Path(reference_index))
    weight_map = reference.get("weight_map")
    if not isinstance(weight_map, Mapping):
        raise ConversionError(f"reference index has no weight_map: {reference_index}")
    keys = list(weight_map)
    mtp_keys = [name for name in keys if name.startswith("mtp.")]
    scale_keys = [name for name in keys if is_scale_name(name)]
    weight_only = [
        name for name in keys if not name.startswith("mtp.") and not is_scale_name(name)
    ]
    produced = set(produced_targets)
    weight_only_set = set(weight_only)
    missing = sorted(weight_only_set - produced)
    extra = sorted(produced - weight_only_set)
    matched = len(weight_only_set) - len(missing)
    return {
        "path": str(reference_index),
        "total_keys": len(keys),
        "scale_keys": len(scale_keys),
        "mtp_keys": len(mtp_keys),
        "mtp_weight_keys": sum(1 for name in mtp_keys if not is_scale_name(name)),
        "mtp_scale_keys": sum(1 for name in mtp_keys if is_scale_name(name)),
        "weight_only_targets": len(weight_only),
        "output_targets": len(produced),
        "matched": matched,
        "coverage": (matched / len(weight_only_set)) if weight_only_set else 1.0,
        "missing_from_output": missing,
        "extra_in_output": extra,
        "mtp_converted": 0,
    }


# --------------------------------------------------------------------------- #
# Real-weight streaming
# --------------------------------------------------------------------------- #
class BufferedShardWriter:
    """Accumulate tensors up to ``max_bytes`` and save one safetensors shard per flush.

    Memory is bounded by the output buffer plus the single source tensor currently
    being processed; the full checkpoint is never materialised.
    """

    def __init__(
        self,
        directory: Path,
        prefix: str,
        max_bytes: int,
        *,
        single_name: str | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.directory = Path(directory)
        self.prefix = prefix
        self.max_bytes = int(max_bytes)
        self.single_name = single_name
        self.log = log or (lambda _msg: None)
        self._buffer: dict[str, Any] = {}
        self._buffer_keys: list[str] = []
        self._buffer_bytes = 0
        self._seen: set[str] = set()
        self._parts: list[dict[str, Any]] = []

    @property
    def buffered_bytes(self) -> int:
        return self._buffer_bytes

    def add(self, name: str, tensor: Any) -> None:
        if name in self._seen:
            raise ConversionError(f"duplicate output tensor: {name}")
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if self._buffer and self._buffer_bytes + nbytes > self.max_bytes:
            self.flush()
        self._buffer[name] = tensor
        self._buffer_keys.append(name)
        self._buffer_bytes += nbytes
        self._seen.add(name)

    def flush(self) -> None:
        if not self._buffer:
            return
        from safetensors.torch import save_file

        self.directory.mkdir(parents=True, exist_ok=True)
        index = len(self._parts) + 1
        tmp_path = self.directory / f"{self.prefix}-part-{index:05d}.safetensors"
        save_file(self._buffer, str(tmp_path), metadata={"format": "pt"})
        self._parts.append(
            {
                "tmp": tmp_path,
                "keys": list(self._buffer_keys),
                "bytes": self._buffer_bytes,
            }
        )
        self.log(
            f"  wrote {self.prefix} part {index}: {len(self._buffer_keys)} tensors, "
            f"{self._buffer_bytes / 1024**3:.2f} GiB"
        )
        self._buffer = {}
        self._buffer_keys = []
        self._buffer_bytes = 0

    def finalize(self) -> list[dict[str, Any]]:
        self.flush()
        if not self._parts:
            raise ConversionError(f"writer {self.prefix!r} produced no tensors")
        count = len(self._parts)
        records: list[dict[str, Any]] = []
        for index, part in enumerate(self._parts, start=1):
            if count == 1 and self.single_name:
                final_name = self.single_name
            else:
                final_name = f"{self.prefix}-{index:05d}-of-{count:05d}.safetensors"
            os.replace(part["tmp"], self.directory / final_name)
            records.append(
                {"file": final_name, "keys": part["keys"], "bytes": part["bytes"]}
            )
        return records


def _require_weight_libs() -> tuple[Any, Any]:
    """Lazy import torch + safetensors.safe_open for real conversion."""
    try:
        import torch
        from safetensors import safe_open
    except Exception as exc:  # pragma: no cover - environment dependent
        raise ConversionError(
            "real-weight conversion needs torch and safetensors installed; "
            "use --index-only/--dry-run when only the index is available"
        ) from exc
    return torch, safe_open


def _torch_dtype_name(dtype: Any) -> str:
    name = str(dtype)
    if name.startswith("torch."):
        name = name[len("torch.") :]
    return name


def _preflight_shards(
    safetensors_dir: Path,
    weight_map: Mapping[str, str],
    plan: ConversionPlan,
    dims: ModelDims,
    log: Callable[[str], None],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate shard files, key coverage, dtypes, shapes without loading values."""
    _torch, safe_open = _require_weight_libs()
    problems: list[dict[str, Any]] = []
    by_shard: dict[str, list[str]] = {}
    for name in (*plan.backbone, *plan.memory):
        shard = weight_map.get(name)
        if shard is None:
            problems.append({"type": "index_without_shard", "key": name})
            continue
        by_shard.setdefault(shard, []).append(name)
    shard_names = sorted(by_shard)
    for shard in shard_names:
        if not (safetensors_dir / shard).is_file():
            problems.append({"type": "missing_shard", "shard": shard})
    if problems:
        return shard_names, problems
    for shard in shard_names:
        path = safetensors_dir / shard
        try:
            with open(path, "rb") as handle:
                head = handle.read(len(LFS_POINTER_HEADER))
        except OSError as exc:
            problems.append({"type": "unreadable_shard", "shard": shard, "detail": str(exc)})
            continue
        if head == LFS_POINTER_HEADER:
            problems.append(
                {
                    "type": "lfs_pointer_shard",
                    "shard": shard,
                    "detail": (
                        "shard is a Git LFS pointer, not real weights; download the checkpoint "
                        "or use --index-only/--dry-run"
                    ),
                }
            )
    if any(p["type"] == "lfs_pointer_shard" for p in problems):
        return shard_names, problems

    for shard in shard_names:
        expected_names = by_shard[shard]
        expected_set = set(expected_names)
        try:
            with safe_open(str(safetensors_dir / shard), framework="pt", device="cpu") as handle:
                actual_set = set(handle.keys())
                for key in sorted(expected_set - actual_set):
                    problems.append({"type": "missing_tensor_in_shard", "key": key, "shard": shard})
                for key in sorted(actual_set - expected_set):
                    problems.append({"type": "unexpected_tensor_in_shard", "key": key, "shard": shard})
                for name in sorted(expected_set & actual_set):
                    sl = handle.get_slice(name)
                    actual_dtype = sl.get_dtype()
                    expected_st = SAFETENSORS_DTYPE_OF[expected_dtype(name)]
                    if actual_dtype != expected_st:
                        problems.append(
                            {
                                "type": "dtype_mismatch",
                                "key": name,
                                "expected": expected_st,
                                "actual": actual_dtype,
                            }
                        )
                    shape = tuple(sl.get_shape())
                    memory = classify_memory(name)
                    if memory is not None:
                        suffix = memory[1]
                        want = dims.memt_shapes.get(suffix)
                        if want is not None and shape != tuple(want):
                            problems.append(
                                {
                                    "type": "shape_mismatch",
                                    "key": name,
                                    "expected": list(want),
                                    "actual": list(shape),
                                }
                            )
                    else:
                        expert = _EXPERTS_RE.fullmatch(name)
                        if expert is not None:
                            if expert.group(2) == "gate_up_proj":
                                want = (
                                    dims.num_experts,
                                    2 * dims.moe_intermediate,
                                    dims.hidden,
                                )
                            else:
                                want = (
                                    dims.num_experts,
                                    dims.hidden,
                                    dims.moe_intermediate,
                                )
                            if shape != want:
                                problems.append(
                                    {
                                        "type": "shape_mismatch",
                                        "key": name,
                                        "expected": list(want),
                                        "actual": list(shape),
                                    }
                                )
        except Exception as exc:  # noqa: BLE001 - report any unreadable header
            problems.append(
                {
                    "type": "unreadable_shard",
                    "shard": shard,
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
        else:
            log(
                f"  preflight {shard}: {len(expected_names)} tensors, header ok "
                f"({sum(1 for p in problems if p.get('shard') == shard)} problems)"
            )
    return shard_names, problems


def _materialize_view(tensor: Any, spec: OutputSpec, dims: ModelDims) -> Any:
    """Return the contiguous view of a fused expert described by ``spec`` (no dtype cast)."""
    if spec.part is None:
        return tensor
    if spec.expert is None:  # pragma: no cover - guarded by planning
        raise ConversionError(f"expert view requested without expert index for {spec.target}")
    expert = spec.expert
    intermediate = dims.moe_intermediate
    if spec.part == "gate":
        return tensor[expert, :intermediate].contiguous()
    if spec.part == "up":
        return tensor[expert, intermediate:].contiguous()
    if spec.part == "down":
        return tensor[expert].contiguous()
    raise ConversionError(f"unknown expert part {spec.part!r} for {spec.target}")  # pragma: no cover


def _convert_weights(
    safetensors_dir: Path,
    staging_backbone: Path,
    staging_memory: Path,
    weight_map: Mapping[str, str],
    plan: ConversionPlan,
    dims: ModelDims,
    *,
    max_shard_bytes: int,
    max_memory_bytes: int,
    log: Callable[[str], None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Stream shards into native backbone shards and a separate memory safetensors set."""
    _torch, safe_open = _require_weight_libs()
    backbone_writer = BufferedShardWriter(
        staging_backbone, "model", max_shard_bytes, log=log
    )
    memory_writer = BufferedShardWriter(
        staging_memory,
        "memt",
        max_memory_bytes,
        single_name="memt.safetensors",
        log=log,
    )
    by_shard: dict[str, list[str]] = {}
    for name in (*plan.backbone, *plan.memory):
        by_shard.setdefault(weight_map[name], []).append(name)
    observed_source: collections.Counter[str] = collections.Counter()
    observed_output: collections.Counter[str] = collections.Counter()
    dtype_mismatches: list[dict[str, Any]] = []
    processed = 0
    total = len(plan.backbone) + len(plan.memory)
    started = time.time()
    for shard in sorted(by_shard):
        with safe_open(str(safetensors_dir / shard), framework="pt", device="cpu") as handle:
            for name in by_shard[shard]:
                tensor = handle.get_tensor(name)
                source_dtype = _torch_dtype_name(tensor.dtype)
                observed_source[source_dtype] += 1
                expected = expected_dtype(name)
                if source_dtype != expected:
                    dtype_mismatches.append(
                        {
                            "key": name,
                            "expected": expected,
                            "actual": source_dtype,
                            "stage": "source",
                        }
                    )
                if name in plan.memory:
                    spec = plan.memory[name]
                    if source_dtype != "bfloat16":
                        dtype_mismatches.append(
                            {
                                "key": name,
                                "expected": "bfloat16",
                                "actual": source_dtype,
                                "stage": "memory source",
                            }
                        )
                    memory_writer.add(name, tensor)
                    observed_output[source_dtype] += 1
                else:
                    for spec in plan.backbone[name]:
                        piece = _materialize_view(tensor, spec, dims)
                        piece_dtype = _torch_dtype_name(piece.dtype)
                        if piece_dtype != spec.dtype:
                            dtype_mismatches.append(
                                {
                                    "key": spec.target,
                                    "expected": spec.dtype,
                                    "actual": piece_dtype,
                                    "stage": "output",
                                }
                            )
                        backbone_writer.add(spec.target, piece)
                        observed_output[piece_dtype] += 1
                processed += 1
                if processed % 2000 == 0:
                    log(
                        f"  converted {processed}/{total} source tensors "
                        f"({time.time() - started:.1f}s)"
                    )
        log(f"  streamed {shard}")
    backbone_records = backbone_writer.finalize()
    memory_records = memory_writer.finalize()
    stats = {
        "observed_source": dict(sorted(observed_source.items())),
        "observed_output": dict(sorted(observed_output.items())),
        "dtype_mismatches": dtype_mismatches,
        "source_shards": sorted(by_shard),
        "source_tensors_read": processed,
    }
    return backbone_records, memory_records, stats


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConversionError(f"required JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConversionError(f"invalid JSON in {path}: {exc}") from exc


def _load_quantization_config(value: Any) -> dict[str, Any] | None:
    """Accept a dict, a path to a JSON file, or ``{"quantization_config": {...}}``."""
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        payload = _load_json(path)
    else:
        payload = copy.deepcopy(dict(value))
    if isinstance(payload, Mapping) and "quantization_config" in payload and isinstance(
        payload["quantization_config"], Mapping
    ):
        payload = dict(payload["quantization_config"])
    if not isinstance(payload, Mapping):
        raise ConversionError("--quantization-config must be a JSON object")
    return dict(payload)


def _index_payload(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    weight_map: dict[str, str] = {}
    total_size = 0
    for record in records:
        for key in record["keys"]:
            weight_map[key] = record["file"]
        total_size += record["bytes"]
    return {"metadata": {"total_size": total_size}, "weight_map": weight_map}


def _index_records(records: Sequence[Mapping[str, Any]], subdir: str) -> list[dict[str, Any]]:
    return [
        {
            "file": f"{subdir}/{record['file']}",
            "tensors": len(record["keys"]),
            "bytes": record["bytes"],
        }
        for record in records
    ]


def _copy_tokenizer_files(source_dir: Path, destination: Path, log: Callable[[str], None]) -> list[str]:
    copied: list[str] = []
    candidates = (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
    )
    destination.mkdir(parents=True, exist_ok=True)
    for name in candidates:
        source = source_dir / name
        if not source.is_file():
            continue
        try:
            with open(source, "rb") as handle:
                head = handle.read(len(LFS_POINTER_HEADER))
        except OSError:
            continue
        if head == LFS_POINTER_HEADER:
            log(f"  skip LFS-pointer tokenizer file {name}")
            continue
        shutil.copy2(source, destination / name)
        copied.append(name)
    return copied


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _base_report(mode: str, source_dir: Path, output_dir: Path | None) -> dict[str, Any]:
    return {
        "tool": "route_c_convert",
        "tool_version": TOOL_VERSION,
        "task": {"tree": TREE_ID, "task": TASK_ID},
        "mode": mode,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "errors": [],
        "warnings": [],
        "source_dir": str(source_dir),
        "output_dir": str(output_dir) if output_dir is not None else None,
    }


def _report_errors(plan: ConversionPlan) -> list[str]:
    errors: list[str] = []
    for item in plan.unmapped:
        errors.append(f"unmapped source key: {item['source']} ({item['reason']})")
    for key in plan.missing_memory:
        errors.append(f"missing MemT memory tensor: {key}")
    for collision in plan.target_collisions:
        errors.append(
            f"duplicate target name: {collision['target']} from {collision['first']} and {collision['second']}"
        )
    errors.extend(plan.structure_errors)
    return errors


def _assemble_report(
    *,
    report: dict[str, Any],
    source_dir: Path,
    output_dir: Path | None,
    index_only: bool,
    safetensors_dir: Path | None,
    reference_index: Path | None,
    weight_map: Mapping[str, str],
    index_total_size: Any,
    dims: ModelDims,
    plan: ConversionPlan,
    reference: dict[str, Any] | None,
    shim_requested: bool,
    shim_config: Mapping[str, Any] | None,
    shim_errors: Sequence[str],
    quant_config: Mapping[str, Any] | None,
    quant_source: str | None,
    errors: list[str],
    shard_stats: Mapping[str, Any] | None = None,
) -> None:
    """Fill the report in place (pure data; no file writes)."""
    output_dtype_counts = plan.output_dtype_counts()
    source_dtype_counts = plan.source_dtype_counts()
    report["safetensors_dir"] = str(safetensors_dir) if safetensors_dir is not None else None
    report["reference_index"] = str(reference_index) if reference_index is not None else None
    report["model"] = {
        "num_hidden_layers": dims.num_layers,
        "n_routed_experts": dims.num_experts,
        "moe_intermediate_size": dims.moe_intermediate,
        "hidden_size": dims.hidden,
        "vocab_size": dims.vocab,
        "num_hash_layers": dims.num_hash_layers,
        "memt_layers": list(dims.memt_layers),
        "memory_suffixes": list(dims.memt_suffixes),
    }
    counts: dict[str, Any] = {
        "source_tensors": len(weight_map),
        "source_backbone_index_keys": len(plan.backbone),
        "source_memory_tensors": len(plan.memory),
        "source_fused_expert_keys": plan.fused_expert_keys,
        "source_plain_backbone_keys": len(plan.backbone) - plan.fused_expert_keys,
        "backbone_output_tensors": sum(len(specs) for specs in plan.backbone.values()),
        "backbone_output_dense_tensors": sum(
            1 for specs in plan.backbone.values() for spec in specs if spec.expert is None
        ),
        "expert_output_tensors": sum(
            1 for specs in plan.backbone.values() for spec in specs if spec.expert is not None
        ),
        "memory_output_tensors": len(plan.memory),
        "total_output_tensors": len(plan.targets()),
        "unmapped_source_keys": len(plan.unmapped),
        "missing_memory_tensors": len(plan.missing_memory),
        "duplicate_target_names": len(plan.target_collisions),
    }
    if shard_stats is not None:
        counts["source_tensors_read"] = shard_stats["source_tensors_read"]
        counts["source_shards_read"] = len(shard_stats["source_shards"])
    report["counts"] = counts
    report["dtypes"] = {
        "basis": "expected-by-rule (no weight files read)" if index_only else "observed from safetensors",
        "expected_source": dict(sorted(source_dtype_counts.items())),
        "expected_output": dict(sorted(output_dtype_counts.items())),
        "memory_expected": {"bfloat16": len(plan.memory)},
        "observed_source": shard_stats["observed_source"] if shard_stats else None,
        "observed_output": shard_stats["observed_output"] if shard_stats else None,
        "mismatches": shard_stats["dtype_mismatches"] if shard_stats else [],
    }
    samples: list[dict[str, Any]] = []
    for name in list(plan.backbone)[:2]:
        samples.append({"source": name, "targets": [s.target for s in plan.backbone[name][:4]]})
    first_fused = next((name for name in plan.backbone if _EXPERTS_RE.fullmatch(name)), None)
    if first_fused is not None:
        samples.append(
            {
                "source": first_fused,
                "targets": [s.target for s in plan.backbone[first_fused][:3]],
                "note": "fused 3-D expert tensor: only the first targets are listed",
            }
        )
    if plan.memory:
        first_memory = next(iter(plan.memory))
        samples.append({"source": first_memory, "targets": [first_memory], "note": "memory"})
    report["mapping"] = {
        "rules": (
            "plugin_native_name (copied from MemT-1.0/inference/memt_sglang/models/deepseek/weights.py)"
            " + hf_to_native_weight_name; fused experts expanded by _expert_specs"
        ),
        "expert_split": {
            "gate_up_proj": "w1 = gate_up[e, :I].contiguous(); w3 = gate_up[e, I:].contiguous()",
            "down_proj": "w2 = down[e]",
            "num_experts": dims.num_experts,
            "moe_intermediate_size": dims.moe_intermediate,
            "hidden_size": dims.hidden,
        },
        "samples": samples,
        "unmapped": plan.unmapped,
        "target_collisions": plan.target_collisions,
        "memory_key_policy": "original HF key names are preserved (classify_memory-compatible)",
    }
    report["reference"] = reference
    report["memory"] = {
        "layers": list(dims.memt_layers),
        "suffixes": list(dims.memt_suffixes),
        "tensors": len(plan.memory),
        "keys_preserved": True,
        "expected_dtype": "bfloat16",
    }
    report["shim"] = {
        "requested": shim_requested,
        "emitted": False,
        "architecture": shim_config.get("architectures") if shim_config else None,
        "model_type": shim_config.get("model_type") if shim_config else None,
        "compress_ratios_length": len(shim_config["compress_ratios"]) if shim_config else None,
        "num_hash_layers": shim_config.get("num_hash_layers") if shim_config else None,
        "rope_scaling": shim_config.get("rope_scaling") if shim_config else None,
        "rope_theta": shim_config.get("rope_theta") if shim_config else None,
        "compress_rope_theta": shim_config.get("compress_rope_theta") if shim_config else None,
        "memt_layers": len(shim_config["memt"]["layers"]) if shim_config else None,
        "quantization_config": {
            "embedded": quant_config is not None,
            "source": quant_source,
            "quant_method": quant_config.get("quant_method") if quant_config else None,
        },
        "validation": {"ok": not shim_errors, "errors": list(shim_errors)},
        "files": [],
    }
    report["bytes"] = {
        "source_total_size_from_index": index_total_size if index_total_size is not None else None,
        "backbone_output": None,
        "memory_output": None,
        "total_output": None,
    }
    report["files"] = {
        "backbone_index": None,
        "backbone_shards": [],
        "memory_files": [],
        "memory_index": None,
        "config": None,
        "config_memt": None,
        "tokenizer": [],
        "report": None,
    }
    report["errors"] = errors
    report["status"] = "ok" if not errors else "failed"


def _overlaps(output: Path, source: Path) -> bool:
    try:
        output_r = output.resolve()
        source_r = source.resolve()
    except OSError:  # pragma: no cover - defensive
        return True
    return output_r == source_r or output_r.is_relative_to(source_r) or source_r.is_relative_to(output_r)


def convert_checkpoint(
    source_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    index_only: bool = False,
    safetensors_dir: str | os.PathLike[str] | None = None,
    reference_index: str | os.PathLike[str] | None = None,
    emit_shim_config: bool = False,
    quantization_config: Mapping[str, Any] | str | os.PathLike[str] | None = None,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
    overwrite: bool = False,
    copy_tokenizer: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the route C conversion (or index-only dry run) and return the report dict."""
    source_dir = Path(source_dir)
    output_path = Path(output_dir) if output_dir is not None else None
    safetensors_path = Path(safetensors_dir) if safetensors_dir is not None else None
    reference_path = Path(reference_index) if reference_index is not None else None
    log_fn: Callable[[str], None] = log if log is not None else (lambda msg: print(msg, file=sys.stderr))
    mode = "index-only" if index_only else "convert"
    report = _base_report(mode, source_dir, output_path)

    if not source_dir.is_dir():
        raise ConversionError(f"source dir not found: {source_dir}")
    config_path = source_dir / "config.json"
    index_path = source_dir / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        raise ConversionError(
            f"{source_dir} must contain config.json and model.safetensors.index.json"
        )
    source_config = _load_json(config_path)
    if not isinstance(source_config, Mapping):
        raise ConversionError(f"config.json is not a JSON object: {config_path}")
    try:
        dims = ModelDims.from_config(source_config)
    except ValueError as exc:
        raise ConversionError(f"invalid MemT config {config_path}: {exc}") from exc
    if source_config.get("num_nextn_predict_layers", 0) != 0:
        raise ConversionError(
            "source config has num_nextn_predict_layers != 0; MemT-1.0-Flash has no MTP and "
            "route C does not convert MTP"
        )
    index = _load_json(index_path)
    if not isinstance(index, Mapping) or not isinstance(index.get("weight_map"), Mapping):
        raise ConversionError(f"index has no weight_map: {index_path}")
    weight_map: Mapping[str, str] = index["weight_map"]
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in weight_map.items()):
        raise ConversionError(f"weight_map must map strings to shard filenames: {index_path}")
    metadata = index.get("metadata") or {}
    index_total_size = metadata.get("total_size") if isinstance(metadata, Mapping) else None
    if index_total_size is not None and (
        not isinstance(index_total_size, int) or isinstance(index_total_size, bool)
    ):
        raise ConversionError("index metadata.total_size must be an integer")

    if not index_only:
        if output_path is None:
            raise ConversionError("a conversion run needs --output-dir")
        if safetensors_path is None:
            raise ConversionError(
                "a real conversion needs --safetensors-dir (use --index-only/--dry-run for a dry run)"
            )
        if not safetensors_path.is_dir():
            raise ConversionError(f"safetensors dir not found: {safetensors_path}")
        for source_root in (source_dir, safetensors_path):
            if _overlaps(output_path, source_root):
                raise ConversionError(
                    f"refusing to write output dir {output_path}: it overlaps input {source_root}"
                )
        resolved_output = output_path.resolve()
        if resolved_output == Path(resolved_output.anchor) or resolved_output == Path.home().resolve():
            raise ConversionError(f"refusing to use filesystem root or home as output dir: {output_path}")
        if output_path.exists():
            if not output_path.is_dir():
                raise ConversionError(f"output path exists and is not a directory: {output_path}")
            if any(output_path.iterdir()) and not overwrite:
                raise ConversionError(
                    f"output dir {output_path} is not empty; pass --overwrite to replace it"
                )

    try:
        quant_config = _load_quantization_config(quantization_config)
    except ConversionError as exc:
        raise ConversionError(str(exc)) from exc
    quant_source = (
        str(quantization_config)
        if isinstance(quantization_config, (str, os.PathLike))
        else ("inline-dict" if quantization_config is not None else None)
    )

    log_fn(
        f"[route-c] mode={mode} source={source_dir} tensors={len(weight_map)} "
        f"layers={dims.num_layers} experts={dims.num_experts}"
    )
    plan = plan_checkpoint(list(weight_map), dims)
    errors = _report_errors(plan)
    if reference_path is not None:
        backbone_targets = [spec.target for specs in plan.backbone.values() for spec in specs]
        reference = compare_reference(reference_path, backbone_targets)
        report["reference"] = reference
        if reference["missing_from_output"]:
            errors.append(
                f"reference index weight-only targets missing from output: "
                f"{len(reference['missing_from_output'])} e.g. "
                f"{reference['missing_from_output'][:5]}"
            )
        if reference["extra_in_output"]:
            errors.append(
                f"output targets not present in the reference weight-only set: "
                f"{len(reference['extra_in_output'])} e.g. {reference['extra_in_output'][:5]}"
            )
    else:
        reference = None
    if quant_config is not None and not emit_shim_config:
        report["warnings"].append(
            "quantization_config was supplied but --emit-shim-config is not set; it is not embedded"
        )

    shim_config: dict[str, Any] | None = None
    shim_errors: list[str] = []
    if emit_shim_config:
        try:
            shim_config = build_shim_config(source_config, quantization_config=quant_config)
        except ValueError as exc:
            shim_errors.append(str(exc))
            errors.extend(f"shim config: {msg}" for msg in shim_errors)
        else:
            if quant_config is not None:
                report["warnings"].append(
                    "quantization_config embedded verbatim in config.json; this converter does not "
                    "quantize weights and cannot verify wo_a stays BF16 (route C requires wo_a BF16)"
                )

    if index_only:
        _assemble_report(
            report=report,
            source_dir=source_dir,
            output_dir=output_path,
            index_only=True,
            safetensors_dir=safetensors_path,
            reference_index=reference_path,
            weight_map=weight_map,
            index_total_size=index_total_size,
            dims=dims,
            plan=plan,
            reference=reference,
            shim_requested=emit_shim_config,
            shim_config=shim_config,
            shim_errors=shim_errors,
            quant_config=quant_config,
            quant_source=quant_source,
            errors=errors,
        )
        if output_path is not None:
            output_path.mkdir(parents=True, exist_ok=True)
            written: list[str] = []
            if shim_config is not None and report["status"] == "ok":
                _write_json(output_path / "backbone" / "config.json", shim_config)
                _write_json(output_path / "backbone" / "config.memt.json", source_config)
                report["shim"]["emitted"] = True
                report["shim"]["files"] = ["backbone/config.json", "backbone/config.memt.json"]
                report["files"]["config"] = "backbone/config.json"
                report["files"]["config_memt"] = "backbone/config.memt.json"
                written.extend(["backbone/config.json", "backbone/config.memt.json"])
            report["files"]["report"] = "conversion-report.json"
            written.append("conversion-report.json")
            report["written_files"] = written
            _write_json(output_path / "conversion-report.json", report)
        log_fn(
            f"[route-c] index-only done: status={report['status']} "
            f"backbone_targets={report['counts']['backbone_output_tensors']} "
            f"memory={report['counts']['memory_output_tensors']}"
        )
        return report

    # --- real conversion -------------------------------------------------- #
    _assemble_report(
        report=report,
        source_dir=source_dir,
        output_dir=output_path,
        index_only=False,
        safetensors_dir=safetensors_path,
        reference_index=reference_path,
        weight_map=weight_map,
        index_total_size=index_total_size,
        dims=dims,
        plan=plan,
        reference=reference,
        shim_requested=emit_shim_config,
        shim_config=shim_config,
        shim_errors=shim_errors,
        quant_config=quant_config,
        quant_source=quant_source,
        errors=errors,
    )
    assert safetensors_path is not None and output_path is not None

    def _fail(errors_now: Sequence[str], *, write_report: bool = True) -> dict[str, Any]:
        report["status"] = "failed"
        report["errors"] = list(errors_now)
        if write_report:
            try:
                output_path.mkdir(parents=True, exist_ok=True)
                report["files"]["report"] = "conversion-report.json"
                _write_json(output_path / "conversion-report.json", report)
            except OSError as exc:  # pragma: no cover - disk failure
                print(f"[route-c] cannot write failure report: {exc}", file=sys.stderr)
        return report

    if errors:
        log_fn(f"[route-c] preflight of the plan failed with {len(errors)} errors")
        for error in errors[:20]:
            log_fn(f"  - {error}")
        return _fail(errors)

    log_fn("[route-c] preflight: checking shard headers, dtypes and shapes (no tensor values read)")
    shard_names, problems = _preflight_shards(
        safetensors_path, weight_map, plan, dims, log_fn
    )
    report["source_shards"] = shard_names
    if problems:
        messages = [
            f"{problem['type']}: {json.dumps(problem, ensure_ascii=False)}" for problem in problems
        ]
        report["preflight_problems"] = problems
        log_fn(f"[route-c] preflight failed with {len(problems)} problems")
        return _fail(messages)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output_path.name + ".tmp-", dir=str(output_path.parent)))
    staging_backbone = staging / "backbone"
    staging_memory = staging / "memory"
    staging_backbone.mkdir(parents=True, exist_ok=True)
    staging_memory.mkdir(parents=True, exist_ok=True)
    try:
        if shim_config is not None:
            _write_json(staging_backbone / "config.json", shim_config)
            _write_json(staging_backbone / "config.memt.json", source_config)
        tokenizer_files: list[str] = []
        if copy_tokenizer:
            tokenizer_files = _copy_tokenizer_files(source_dir, staging_backbone, log_fn)
        log_fn(
            f"[route-c] converting {len(plan.backbone)} backbone keys + {len(plan.memory)} memory tensors "
            f"(max_shard={max_shard_bytes / 1024**3:.1f} GiB)"
        )
        backbone_records, memory_records, shard_stats = _convert_weights(
            safetensors_path,
            staging_backbone,
            staging_memory,
            weight_map,
            plan,
            dims,
            max_shard_bytes=max_shard_bytes,
            max_memory_bytes=max_memory_bytes,
            log=log_fn,
        )
        backbone_index = _index_payload(backbone_records)
        memory_index = _index_payload(memory_records)
        _write_json(staging_backbone / "model.safetensors.index.json", backbone_index)
        _write_json(staging_memory / "memt.safetensors.index.json", memory_index)
        backbone_bytes = sum(record["bytes"] for record in backbone_records)
        memory_bytes = sum(record["bytes"] for record in memory_records)
        total_bytes = backbone_bytes + memory_bytes
        bytes_info = {
            "source_total_size_from_index": index_total_size,
            "backbone_output": backbone_bytes,
            "memory_output": memory_bytes,
            "total_output": total_bytes,
        }
        if index_total_size is not None and total_bytes != index_total_size:
            raise ConversionError(
                f"output byte total {total_bytes} != index metadata.total_size {index_total_size}; "
                "the source checkpoint is inconsistent (missing or altered tensors)"
            )
        _assemble_report(
            report=report,
            source_dir=source_dir,
            output_dir=output_path,
            index_only=False,
            safetensors_dir=safetensors_path,
            reference_index=reference_path,
            weight_map=weight_map,
            index_total_size=index_total_size,
            dims=dims,
            plan=plan,
            reference=reference,
            shim_requested=emit_shim_config,
            shim_config=shim_config,
            shim_errors=shim_errors,
            quant_config=quant_config,
            quant_source=quant_source,
            errors=errors,
            shard_stats=shard_stats,
        )
        # _assemble_report resets optional sections; restore the byte accounting.
        report["bytes"] = bytes_info
        if shard_stats["dtype_mismatches"]:
            report["status"] = "failed"
            report["errors"] = [
                f"dtype check failed for {len(shard_stats['dtype_mismatches'])} tensors"
            ]
            raise ConversionError(report["errors"][0])
        files = report["files"]
        files["backbone_index"] = "backbone/model.safetensors.index.json"
        files["backbone_shards"] = _index_records(backbone_records, "backbone")
        files["memory_files"] = _index_records(memory_records, "memory")
        files["memory_index"] = "memory/memt.safetensors.index.json"
        if shim_config is not None:
            report["shim"]["emitted"] = True
            report["shim"]["files"] = ["backbone/config.json", "backbone/config.memt.json"]
            files["config"] = "backbone/config.json"
            files["config_memt"] = "backbone/config.memt.json"
        files["tokenizer"] = list(tokenizer_files)
        files["report"] = "conversion-report.json"
        written_files = [f"backbone/{record['file']}" for record in backbone_records]
        written_files.append("backbone/model.safetensors.index.json")
        if shim_config is not None:
            written_files += ["backbone/config.json", "backbone/config.memt.json"]
        written_files += [f"memory/{record['file']}" for record in memory_records]
        written_files.append("memory/memt.safetensors.index.json")
        written_files += [f"backbone/{name}" for name in tokenizer_files]
        written_files.append("conversion-report.json")
        report["written_files"] = written_files
        if report["status"] != "ok":
            raise ConversionError("; ".join(report["errors"]) or "conversion validation failed")
    except Exception as exc:  # noqa: BLE001 - clean staging and report failure
        shutil.rmtree(staging, ignore_errors=True)
        message = f"{type(exc).__name__}: {exc}"
        log_fn(f"[route-c] conversion failed: {message}")
        report["status"] = "failed"
        if not any(message in error or error in message for error in report["errors"]):
            report["errors"] = [*report["errors"], message]
        try:
            output_path.mkdir(parents=True, exist_ok=True)
            report["files"]["report"] = "conversion-report.json"
            _write_json(output_path / "conversion-report.json", report)
        except OSError:  # pragma: no cover
            pass
        return report

    # Publish the finished bundle: replace an empty/old target directory atomically-ish.
    try:
        if output_path.exists():
            shutil.rmtree(output_path)
        os.replace(staging, output_path)
    except OSError as exc:  # pragma: no cover - disk failure
        shutil.rmtree(staging, ignore_errors=True)
        return _fail([f"cannot publish output dir: {exc}"])
    _write_json(output_path / "conversion-report.json", report)
    log_fn(
        f"[route-c] done: backbone shards={len(backbone_records)} "
        f"memory files={len(memory_records)} total={total_bytes / 1024**3:.2f} GiB"
    )
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="route_c_convert",
        description=(
            "Convert MemT-1.0-Flash (HF DeepSeek-V4 namespace) to the native DeepSeek-V4 "
            "backbone plus a separate MemT memory safetensors bundle (route C)."
        ),
    )
    parser.add_argument(
        "--source-dir",
        required=True,
        help="MemT-1.0-Flash directory containing config.json and model.safetensors.index.json",
    )
    parser.add_argument(
        "--output-dir",
        help="bundle root (backbone/, memory/, conversion-report.json); required for conversion",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--index-only",
        action="store_true",
        help="map/count from index+config only; never open weight files",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="alias of --index-only",
    )
    parser.add_argument(
        "--safetensors-dir",
        help="directory holding the real MemT shard files listed in the index (required for conversion)",
    )
    parser.add_argument(
        "--reference-index",
        help="public DeepSeek-V4-Flash model.safetensors.index.json for 100%% target coverage checks",
    )
    parser.add_argument(
        "--emit-shim-config",
        action="store_true",
        help="write backbone/config.json (route C shim) and backbone/config.memt.json (original config)",
    )
    parser.add_argument(
        "--quantization-config",
        metavar="PATH",
        help=(
            "optional JSON object embedded verbatim as config.json:quantization_config "
            "(e.g. an offline-quant product config); requires --emit-shim-config"
        ),
    )
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=DEFAULT_MAX_SHARD_BYTES,
        help=f"backbone output shard target size in bytes (default {DEFAULT_MAX_SHARD_BYTES})",
    )
    parser.add_argument(
        "--max-memory-bytes",
        type=int,
        default=DEFAULT_MAX_MEMORY_BYTES,
        help=f"memory output shard target size in bytes (default {DEFAULT_MAX_MEMORY_BYTES})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace a non-empty output directory (conversion mode only)",
    )
    parser.add_argument(
        "--no-copy-tokenizer",
        action="store_true",
        help="do not copy tokenizer*.json / generation_config.json into backbone/",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress progress logging")
    return parser


def _print_summary(report: Mapping[str, Any]) -> None:
    counts = report.get("counts") or {}
    dtypes = report.get("dtypes") or {}
    out = [
        "=== route C conversion report ===",
        f"mode={report.get('mode')} status={report.get('status')} source={report.get('source_dir')}",
        (
            f"source tensors={counts.get('source_tensors')} "
            f"(backbone keys={counts.get('source_backbone_index_keys')}, "
            f"memory={counts.get('source_memory_tensors')}, "
            f"fused expert keys={counts.get('source_fused_expert_keys')})"
        ),
        (
            f"backbone output tensors={counts.get('backbone_output_tensors')} "
            f"(dense={counts.get('backbone_output_dense_tensors')}, "
            f"expert={counts.get('expert_output_tensors')}), "
            f"memory output tensors={counts.get('memory_output_tensors')}"
        ),
        (
            f"unmapped={counts.get('unmapped_source_keys')} "
            f"missing_memory={counts.get('missing_memory_tensors')} "
            f"duplicate_targets={counts.get('duplicate_target_names')}"
        ),
        f"expected output dtypes: {dtypes.get('expected_output')}",
    ]
    reference = report.get("reference")
    if reference:
        out.append(
            f"reference: {reference.get('matched')}/{reference.get('weight_only_targets')} "
            f"= {reference.get('coverage', 0.0) * 100:.2f}% "
            f"(missing={len(reference.get('missing_from_output', []))}, "
            f"extra={len(reference.get('extra_in_output', []))}, "
            f"mtp keys ignored={reference.get('mtp_keys')}, scales ignored={reference.get('scale_keys')})"
        )
    else:
        out.append("reference: (not supplied; coverage not checked)")
    if report.get("bytes", {}).get("total_output") is not None:
        bytes_info = report["bytes"]
        out.append(
            f"bytes: source_index={bytes_info['source_total_size_from_index']} "
            f"backbone={bytes_info['backbone_output']} memory={bytes_info['memory_output']} "
            f"total={bytes_info['total_output']}"
        )
    shim = report.get("shim") or {}
    out.append(
        f"shim: requested={shim.get('requested')} emitted={shim.get('emitted')} "
        f"compress_ratios_len={shim.get('compress_ratios_length')} "
        f"num_hash_layers={shim.get('num_hash_layers')} "
        f"quantization_config_embedded={(shim.get('quantization_config') or {}).get('embedded')}"
    )
    files = report.get("files") or {}
    if files.get("report"):
        out.append(f"report: {Path(report['output_dir'] or '') / files['report']}")
    if report.get("errors"):
        out.append(f"errors ({len(report['errors'])}):")
        out.extend(f"  - {error}" for error in report["errors"][:20])
    if report.get("warnings"):
        out.append("warnings:")
        out.extend(f"  - {warning}" for warning in report["warnings"])
    print("\n".join(out))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    index_only = bool(args.index_only or args.dry_run)
    if not index_only:
        if not args.safetensors_dir:
            parser.error("--safetensors-dir is required unless --index-only/--dry-run is used")
        if not args.output_dir:
            parser.error("--output-dir is required for a real conversion")
    if args.emit_shim_config and not args.output_dir:
        parser.error("--emit-shim-config requires --output-dir")
    log = (lambda _msg: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr))
    try:
        report = convert_checkpoint(
            args.source_dir,
            args.output_dir,
            index_only=index_only,
            safetensors_dir=args.safetensors_dir,
            reference_index=args.reference_index,
            emit_shim_config=args.emit_shim_config,
            quantization_config=args.quantization_config,
            max_shard_bytes=args.max_shard_bytes,
            max_memory_bytes=args.max_memory_bytes,
            overwrite=args.overwrite,
            copy_tokenizer=not args.no_copy_tokenizer,
            log=log,
        )
    except ConversionError as exc:
        print(f"route_c_convert: ERROR: {exc}", file=sys.stderr)
        return 2
    if args.output_dir:
        _print_summary(report)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
