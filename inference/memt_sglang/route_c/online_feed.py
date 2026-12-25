"""Online route-C weight feed for C-b (MemT BF16 backbone + load-time MXFP8).

Contract with :mod:`memt_sglang.route_c.models.deepseek_v4` (env
``MEMT_ROUTE_C_FEED=online``)::

    mapped, memory = online_feed.feed(weights, config)

``weights``
    Iterable of ``(name, tensor)`` in the **published MemT-1.0-Flash HF
    namespace** (what SGLang's DefaultModelLoader yields when the model
    directory is an online shim whose index/shard files are the MemT source
    checkpoint).  Fused experts are the packed 3-D ``gate_up_proj`` /
    ``down_proj`` tensors.

``mapped``
    Generator of ``(name, tensor)`` in the **public native DeepSeek-V4
    namespace** -- exactly the key form of
    ``/home/weights/DeepSeek-V4-Flash-0731/model.safetensors.index.json``
    without the quantization ``.scale`` entries (``layers.N.attn.*``,
    ``layers.N.ffn.experts.E.w1/w3/w2.weight``,
    ``layers.N.ffn.shared_experts.w1/w3/w2.weight``, ``embed.weight``,
    ``head.weight``, ...).  This is what stock
    ``sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.load_weights``
    accepts; it remaps to internal names itself.  No memory keys are yielded.

``memory``
    ``dict`` filled while ``mapped`` is consumed: every original
    ``model.layers.N.self_attn.memt.*`` key -> its BF16 tensor (300 tensors for
    MemT-1.0-Flash).  Feed it to
    ``memt_sglang.route_c.adapter.install_native_memory(model, memory_tensors=...)``.

The module is deliberately free of torch / sglang / memt_sglang imports: name
mapping runs in any Python and on CPU.  The name rules are a self-contained
copy of ``inference/tools/route_c_convert.py`` (the offline converter that was
validated against the real MemT index); ``tests/test_route_c_online_feed.py``
checks parity between the two on the real MemT-1.0-Flash index.

No tensor is copied, cast or dequantized here: non-fused tensors are passed
through untouched, packed experts are sliced into contiguous views (the same
views the offline converter writes), and the downstream
``--quantization mxfp8`` load-time quantization does the low-precision
conversion on the NPU.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OnlineFeedError",
    "classify_memory",
    "memory_shapes",
    "iter_backbone_targets",
    "feed",
]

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

#: Tensors kept in FP32 by MemT (``modeling_memt.py`` ``_FP32_MODULES``).
FP32_SOURCE_MARKERS: tuple[str, ...] = (
    ".attn_hc.",
    ".ffn_hc.",
    ".hc_head.",
    ".self_attn.sinks",
    ".position_bias",
    ".e_score_correction_bias",
)

#: Quantization scale names of the public (quantized) V4 index; MemT BF16 has none.
SCALE_SUFFIXES: tuple[str, ...] = (
    ".scale",
    ".weight_scale",
    ".weight_scale_inv",
    ".input_scale",
    ".input_scale_inv",
)

#: Public DeepSeek-V4 native weight-only namespace (same list as route_c_convert).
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

_MEMORY_RE = re.compile(r"(?:model\.)?layers\.(0|[1-9][0-9]*)\.self_attn\.memt\.(.+)")
_EXPERTS_RE = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")


class OnlineFeedError(ValueError):
    """The MemT stream does not match the published checkpoint contract."""


# --------------------------------------------------------------------------- #
# Name rules (verbatim from route_c_convert.py; pure stdlib)
# --------------------------------------------------------------------------- #
def classify_memory(name: str) -> tuple[int, str] | None:
    """Same contract as the plugin's ``weights.classify_memory``."""
    match = _MEMORY_RE.fullmatch(name)
    if match:
        return int(match[1]), match[2]
    if "memt" in name.split("."):
        raise OnlineFeedError(f"Malformed DeepSeek memory weight key: {name}")
    return None


def _plugin_native_name(name: str) -> str:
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
            raise OnlineFeedError(f"Unknown HF Flash indexer tensor: {name}")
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


def native_weight_name(name: str) -> str:
    """Map one non-fused, non-memory MemT HF key to the public V4 native name."""
    if classify_memory(name) is not None:
        raise OnlineFeedError(f"memory key is not part of the backbone: {name}")
    if _EXPERTS_RE.fullmatch(name):
        raise OnlineFeedError(f"fused expert key must be expanded, not renamed: {name}")
    mapped = _plugin_native_name(name)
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
        raise OnlineFeedError(
            f"unrecognised MemT HF key: {name} (plugin native name {mapped!r})"
        )
    layer, rest = match.groups()
    # Shared experts: HF gate/up/down -> native w1/w3/w2.
    rest = rest.replace("mlp.shared_experts.gate_proj.", "mlp.shared_experts.w1.")
    rest = rest.replace("mlp.shared_experts.up_proj.", "mlp.shared_experts.w3.")
    rest = rest.replace("mlp.shared_experts.down_proj.", "mlp.shared_experts.w2.")
    # Public V4 stores the router correction bias as ffn.gate.bias.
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
        raise OnlineFeedError(
            f"unrecognised MemT HF key: {name} (plugin native name {mapped!r})"
        )
    return f"layers.{layer}.{rest}"


def is_native_target(name: str) -> bool:
    return _NATIVE_TARGET_RE.fullmatch(name) is not None


def is_scale_name(name: str) -> bool:
    return name.endswith(SCALE_SUFFIXES)


def expected_dtype(source_name: str) -> str:
    """Dtype MemT stores for a source key (derived from the name only)."""
    if source_name.endswith(".mlp.gate.tid2eid"):
        return "int32"
    if any(marker in source_name for marker in FP32_SOURCE_MARKERS):
        return "float32"
    return "bfloat16"


def memory_shapes(
    memt_config: Mapping[str, Any], hidden_size: int
) -> dict[str, tuple[int, ...]]:
    """Expected shape of every ``MemTMemory`` parameter."""

    def _int(key: str) -> int:
        value = memt_config.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise OnlineFeedError(f"memt.{key} must be an int, got {value!r}")
        return value

    heads = _int("num_memory_heads")
    dim = _int("head_dim")
    groups = _int("kv_groups")
    rank = _int("kv_rank")
    q_rank = _int("q_rank")
    gate_rank = _int("gate_rank")
    width = heads * dim
    if groups <= 0 or width % groups:
        raise OnlineFeedError(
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


# --------------------------------------------------------------------------- #
# Config -> dimensions
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Dims:
    num_layers: int
    num_experts: int
    moe_intermediate: int
    hidden: int
    memt_layers: tuple[int, ...]
    memt_suffixes: tuple[str, ...]
    memt_shapes: Mapping[str, tuple[int, ...]]


def _config_mapping(config: Any) -> Mapping[str, Any]:
    if isinstance(config, Mapping):
        return config
    if hasattr(config, "to_dict"):
        try:
            raw = config.to_dict()
        except Exception:  # pragma: no cover - defensive
            raw = None
        if isinstance(raw, Mapping):
            return raw
    try:
        return vars(config)
    except TypeError as exc:  # pragma: no cover - defensive
        raise OnlineFeedError(
            f"config must be a mapping or an object with attributes, got {type(config)!r}"
        ) from exc


def _require_int(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise OnlineFeedError(f"config.{key} must be an int, got {value!r}")
    return value


def _dims_from_config(config: Any) -> _Dims:
    raw = _config_mapping(config)
    num_layers = _require_int(raw, "num_hidden_layers")
    hidden = _require_int(raw, "hidden_size")
    num_experts = _require_int(raw, "n_routed_experts")
    moe_intermediate = _require_int(raw, "moe_intermediate_size")
    memt = raw.get("memt")
    if not isinstance(memt, Mapping):
        if memt is None:
            raise OnlineFeedError("config.memt is required for the route C online feed")
        try:
            memt = vars(memt)
        except TypeError as exc:
            raise OnlineFeedError("config.memt must be a mapping or an object") from exc
    layers = memt.get("layers")
    if (
        not isinstance(layers, (list, tuple))
        or not layers
        or not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in layers)
    ):
        raise OnlineFeedError("config.memt.layers must be a non-empty list of ints")
    if len(set(layers)) != len(layers):
        raise OnlineFeedError("config.memt.layers contains duplicates")
    for layer in layers:
        if not 0 <= layer < num_layers:
            raise OnlineFeedError(
                f"config.memt.layers entry {layer} outside 0..{num_layers - 1}"
            )
    shapes = memory_shapes(memt, hidden)
    suffix_order = tuple(s for s in MEMORY_SUFFIXES if s in shapes)
    if set(suffix_order) != set(shapes):
        raise OnlineFeedError("unexpected memory suffix table")
    return _Dims(
        num_layers=num_layers,
        num_experts=num_experts,
        moe_intermediate=moe_intermediate,
        hidden=hidden,
        memt_layers=tuple(layers),
        memt_suffixes=suffix_order,
        memt_shapes=shapes,
    )


def _expected_memory_keys(dims: _Dims) -> set[str]:
    return {
        f"model.layers.{layer}.self_attn.memt.{suffix}"
        for layer in dims.memt_layers
        for suffix in dims.memt_suffixes
    }


# --------------------------------------------------------------------------- #
# Name-only mapping (used by feed and by the index parity tests)
# --------------------------------------------------------------------------- #
def iter_backbone_targets(name: str, dims: _Dims | Any) -> Iterator[str]:
    """Yield the public native target name(s) for one MemT backbone source key.

    Fused ``gate_up_proj`` yields 2 * num_experts targets (w1 gate, w3 up) in
    the same order as the offline converter; ``down_proj`` yields num_experts
    w2 targets.  Raises :class:`OnlineFeedError` for unmapped or malformed keys.
    """
    if not isinstance(dims, _Dims):
        # Accept a raw config / mapping for convenience in tests and callers.
        dims = _dims_from_config(dims)
    match = _EXPERTS_RE.fullmatch(name)
    if match is not None:
        layer = int(match.group(1))
        kind = match.group(2)
        if not 0 <= layer < dims.num_layers:
            raise OnlineFeedError(f"expert layer {layer} outside 0..{dims.num_layers - 1}")
        prefix = f"layers.{layer}.ffn.experts"
        if kind == "gate_up_proj":
            for expert in range(dims.num_experts):
                yield f"{prefix}.{expert}.w1.weight"
                yield f"{prefix}.{expert}.w3.weight"
        else:
            for expert in range(dims.num_experts):
                yield f"{prefix}.{expert}.w2.weight"
        return
    target = native_weight_name(name)
    layer_match = re.match(r"layers\.(\d+)\.", target)
    if layer_match is not None and int(layer_match.group(1)) >= dims.num_layers:
        raise OnlineFeedError(
            f"layer index outside num_hidden_layers={dims.num_layers}: {name} -> {target}"
        )
    if not is_native_target(target):
        raise OnlineFeedError(
            f"mapped name is not in the public DeepSeek-V4 native weight namespace: {name} -> {target}"
        )
    yield target


def _shape(tensor: Any) -> tuple[int, ...]:
    shape = getattr(tensor, "shape", None)
    if shape is None:
        raise OnlineFeedError(f"weight tensor has no shape: {tensor!r}")
    return tuple(int(dim) for dim in shape)


def _dtype_name(dtype: Any) -> str:
    name = str(dtype)
    if name.startswith("torch."):
        name = name[len("torch.") :]
    return name


def _check_dtype(name: str, tensor: Any, expected: str) -> None:
    actual = _dtype_name(getattr(tensor, "dtype", None))
    if actual != expected:
        raise OnlineFeedError(
            f"dtype mismatch for {name}: expected {expected}, got {actual}"
        )


def _check_shape(name: str, tensor: Any, expected: tuple[int, ...]) -> None:
    actual = _shape(tensor)
    if actual != tuple(expected):
        raise OnlineFeedError(
            f"shape mismatch for {name}: expected {tuple(expected)}, got {actual}"
        )


# --------------------------------------------------------------------------- #
# Public feed
# --------------------------------------------------------------------------- #
def feed(
    weights: Iterable[tuple[str, Any]], config: Any
) -> tuple[Iterator[tuple[str, Any]], dict[str, Any]]:
    """Translate a MemT HF weight stream to native DSV4 public names online.

    See the module docstring for the contract.  The returned ``memory`` dict is
    filled lazily as the returned iterator is consumed; it is complete (and
    checked against the configured memory layers/shapes) once the iterator is
    exhausted.
    """
    dims = _dims_from_config(config)
    expected_memory = _expected_memory_keys(dims)
    memory: dict[str, Any] = {}
    seen_source: set[str] = set()
    seen_target: set[str] = set()

    def emit(target: str, value: Any) -> tuple[str, Any]:
        if target in seen_target:
            raise OnlineFeedError(f"duplicate native target: {target}")
        seen_target.add(target)
        return target, value

    def mapped() -> Iterator[tuple[str, Any]]:
        for item in weights:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise OnlineFeedError(f"invalid weight item: {item!r}")
            name, tensor = item
            if not isinstance(name, str):
                raise OnlineFeedError(f"weight name must be a string, got {name!r}")
            if name in seen_source:
                raise OnlineFeedError(f"duplicate source weight key: {name}")
            seen_source.add(name)

            try:
                memory_key = classify_memory(name)
            except OnlineFeedError:
                raise
            if memory_key is not None:
                layer, suffix = memory_key
                if layer not in dims.memt_layers:
                    raise OnlineFeedError(
                        f"memory layer {layer} is not listed in config.memt.layers: {name}"
                    )
                if suffix not in dims.memt_shapes:
                    raise OnlineFeedError(
                        f"unknown MemT memory tensor suffix {suffix!r}: {name}"
                    )
                _check_dtype(name, tensor, "bfloat16")
                _check_shape(name, tensor, dims.memt_shapes[suffix])
                memory[name] = tensor
                continue

            if name.startswith("mtp.") or ".mtp." in name:
                raise OnlineFeedError(
                    f"MTP key is not part of MemT-1.0-Flash and is not converted: {name}"
                )
            # attn_hc.scale / ffn_hc.scale are mHC FP32 parameters, not quantization scales.
            if is_scale_name(name) and not name.endswith(
                (".attn_hc.scale", ".ffn_hc.scale")
            ):
                raise OnlineFeedError(
                    f"quantization scale key is not expected in the BF16 checkpoint: {name}"
                )

            expert_match = _EXPERTS_RE.fullmatch(name)
            if expert_match is not None:
                layer = int(expert_match.group(1))
                kind = expert_match.group(2)
                if not 0 <= layer < dims.num_layers:
                    raise OnlineFeedError(
                        f"expert layer {layer} outside 0..{dims.num_layers - 1}: {name}"
                    )
                if kind == "gate_up_proj":
                    _check_dtype(name, tensor, "bfloat16")
                    _check_shape(
                        name,
                        tensor,
                        (dims.num_experts, 2 * dims.moe_intermediate, dims.hidden),
                    )
                    prefix = f"layers.{layer}.ffn.experts"
                    intermediate = dims.moe_intermediate
                    for expert in range(dims.num_experts):
                        gate = tensor[expert, :intermediate].contiguous()
                        up = tensor[expert, intermediate:].contiguous()
                        yield emit(f"{prefix}.{expert}.w1.weight", gate)
                        yield emit(f"{prefix}.{expert}.w3.weight", up)
                else:  # down_proj
                    _check_dtype(name, tensor, "bfloat16")
                    _check_shape(
                        name,
                        tensor,
                        (dims.num_experts, dims.hidden, dims.moe_intermediate),
                    )
                    prefix = f"layers.{layer}.ffn.experts"
                    for expert in range(dims.num_experts):
                        yield emit(f"{prefix}.{expert}.w2.weight", tensor[expert].contiguous())
                continue

            target = native_weight_name(name)
            layer_match = re.match(r"layers\.(\d+)\.", target)
            if layer_match is not None and int(layer_match.group(1)) >= dims.num_layers:
                raise OnlineFeedError(
                    f"layer index outside num_hidden_layers={dims.num_layers}: {name} -> {target}"
                )
            if not is_native_target(target):
                raise OnlineFeedError(
                    "mapped name is not in the public DeepSeek-V4 native weight namespace: "
                    f"{name} -> {target}"
                )
            _check_dtype(name, tensor, expected_dtype(name))
            yield emit(target, tensor)

        missing = expected_memory - set(memory)
        if missing:
            raise OnlineFeedError(
                f"missing {len(missing)} memory tensors after consuming the stream, "
                f"e.g. {sorted(missing)[:5]}"
            )

    return mapped(), memory
