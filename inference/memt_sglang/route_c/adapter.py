"""C1/C2-hybrid route-C adapter: mount BF16 MemT memory on native DeepSeek-V4.

Route C converts the MemT checkpoint to a native-named (optionally MXFP
quantized) backbone plus a separate ``memory/`` bundle.  The stock SGLang
``DeepseekV4ForCausalLM`` then loads the backbone (so native A5 quantized
kernels stay untouched), and this adapter mounts the plugin's BF16
:class:`DeepSeekMemoryBlock` on the native attention modules.

It intentionally stays independent of SGLang imports: the same code runs in
CPU unit tests with a duck-typed native model, on CUDA, and on Ascend NPU.
The production integration passes a real ``DeepseekV4ForCausalLM`` instance
whose ``model.layers[L].self_attn`` exposes ``wo_a``/``wo_b``/``n_heads``/
``head_dim``/``n_local_groups``/``o_lora_rank`` as in SGLang's
``MqaAttentionBase``.  Requirements enforced here:

* memory weights are BF16 and loaded strictly (all 300 tensors);
* memory state stays FP32 (``StatePool``);
* ``wo_a`` is readable as BF16 for the memory read projection: either the native
  weight itself is BF16 (online-quantized backbones), or the caller passes
  ``wo_a_bf16`` shadows of the dequantized checkpoint matrix when the native
  backbone keeps a quantized (FP8/MXFP8) ``wo_a`` (official DSV4-0731 on A5);
* attention TP is 1 for the first cut (the plugin's hook does not shard heads).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from memt_sglang.models.deepseek.config import (
    DeepSeekMemoryConfig,
    parse_native_memory_config as _parse_native_memory_config,
)
from memt_sglang.models.deepseek.integration import DeepSeekMemoryHooks
from memt_sglang.models.deepseek.layer import DeepSeekMemoryBlock
from memt_sglang.models.deepseek.weights import classify_memory
from memt_sglang.runtime.executor import MemoryRuntime
from memt_sglang.runtime.state import StatePool


@dataclass
class MemoryInstallation:
    """Objects created by :func:`install_native_memory`."""

    blocks: dict[int, DeepSeekMemoryBlock]
    runtime: MemoryRuntime
    hooks: DeepSeekMemoryHooks
    loaded_tensors: int


def parse_native_memory_config(config) -> DeepSeekMemoryConfig:
    """Parse ``memt`` from a route-C native shim config (dict or HF config)."""
    return _parse_native_memory_config(config)


def load_memory_bundle(memory_dir) -> dict[str, torch.Tensor]:
    """Load ``memory/`` produced by ``inference/tools/route_c_convert.py``.

    Supports a ``memt.safetensors.index.json`` with multiple shards or a
    directory containing ``*.safetensors`` files.  Only original
    ``*.self_attn.memt.*`` keys are accepted; an unexpected key is an error
    rather than something the native loader could silently skip.
    """
    root = Path(memory_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Memory bundle directory does not exist: {root}")
    index_path = root / "memt.safetensors.index.json"
    expected_keys = None
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid memory index: {index_path}")
        files = sorted(set(weight_map.values()))
        expected_keys = set(weight_map)
    else:
        files = sorted(path.name for path in root.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No *.safetensors files found in {root}")
    try:
        from safetensors import safe_open
    except ImportError as error:  # pragma: no cover - dependency of the plugin
        raise RuntimeError("Loading a memory bundle requires safetensors") from error
    tensors: dict[str, torch.Tensor] = {}
    for name in files:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Memory shard missing: {path}")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate memory tensor in bundle: {key}")
                if classify_memory(key) is None:
                    raise ValueError(
                        "Non-memory tensor found in memory bundle: " f"{key} ({path})"
                    )
                tensors[key] = handle.get_tensor(key)
    if expected_keys is not None and set(tensors) != expected_keys:
        missing = sorted(expected_keys - set(tensors))[:8]
        extra = sorted(set(tensors) - expected_keys)[:8]
        raise ValueError(
            "Memory bundle/index mismatch: "
            f"missing={missing}, extra={extra}"
        )
    if not tensors:
        raise ValueError(f"Memory bundle is empty: {root}")
    return tensors


def build_memory_blocks(
    memory_config: DeepSeekMemoryConfig, *, device, dtype=torch.bfloat16
) -> dict[int, DeepSeekMemoryBlock]:
    """Create one BF16 :class:`DeepSeekMemoryBlock` per configured layer."""
    return {
        layer: DeepSeekMemoryBlock(memory_config, device=device, dtype=dtype)
        for layer in memory_config.layers
    }


def load_memory_into_blocks(
    blocks: dict[int, DeepSeekMemoryBlock],
    memory_tensors: dict[str, torch.Tensor],
) -> int:
    """Strictly load original-key MemT tensors and validate dtype/shape.

    Mirrors ``memt_sglang.models.common.weights.load_hf_weights`` but consumes
    a pre-loaded mapping (the route-C memory bundle).  Every configured block
    parameter must be present exactly once; an unexpected key is rejected.
    """
    expected: dict[tuple[int, str], torch.Tensor] = {}
    for layer, block in blocks.items():
        for name, tensor in block.state_dict().items():
            expected[(layer, name)] = tensor
    found: dict[tuple[int, str], torch.Tensor] = {}
    for key, tensor in memory_tensors.items():
        classified = classify_memory(key)
        if classified is None:
            raise ValueError(f"Non-memory key in memory bundle: {key}")
        if classified not in expected:
            raise ValueError(f"Unexpected memory tensor: {key} -> {classified}")
        if classified in found:
            raise ValueError(f"Duplicate memory tensor: {key}")
        target = expected[classified]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != torch.bfloat16
            or target.dtype != torch.bfloat16
            or tuple(tensor.shape) != tuple(target.shape)
        ):
            raise ValueError(
                f"Memory weight shape/dtype mismatch: {key}: "
                f"got {getattr(tensor, 'dtype', None)} {tuple(getattr(tensor, 'shape', ()))}, "
                f"want {target.dtype} {tuple(target.shape)}"
            )
        found[classified] = tensor.detach()
    missing = expected.keys() - found.keys()
    if missing:
        preview = sorted(missing)[:8]
        raise ValueError(f"Missing memory weights: {preview}")
    for layer, block in blocks.items():
        state = {
            name: found[(layer, name)] for name in block.state_dict().keys()
        }
        block.load_state_dict(state, strict=True)
        block.eval()
    return len(found)


def _native_layers(model):
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError(
            "Native DeepSeek-V4 model must expose model.model.layers for MemT hooks"
        )
    start = int(getattr(inner, "start_layer", 0))
    end = int(getattr(inner, "end_layer", len(layers)))
    return layers, start, end


def _wo_a_shadow_shape(attn) -> tuple[int, int]:
    """Expected ``wo_a`` layout under the route-C attention-TP=1 requirement."""
    n_local_groups = int(attn.n_local_groups)
    n_heads = int(attn.n_heads)
    head_dim = int(attn.head_dim)
    if n_heads * head_dim % n_local_groups:
        raise ValueError(
            f"Native attention head geometry {n_heads}x{head_dim} is not divisible "
            f"by n_local_groups={n_local_groups}"
        )
    return (
        n_local_groups * int(attn.o_lora_rank),
        n_heads * head_dim // n_local_groups,
    )


def _validate_mount_targets(model, memory_config: DeepSeekMemoryConfig, wo_a_bf16=None):
    """Check every mount target before the first block/hook is registered.

    The memory hooks assume attention TP = 1 (full heads and full groups on
    every rank); DP attention (``--attn-dp-size == --tp-size``) satisfies this.
    ``wo_a`` must be readable as BF16 for the read projection.  A native FP8
    checkpoint quantizes ``wo_a`` on A5, so route C keeps a BF16 shadow of the
    *dequantized checkpoint weight* per memory layer instead (see wrapper).
    """
    wo_a_bf16 = wo_a_bf16 or {}
    layers, start, end = _native_layers(model)
    attentions = {}
    for layer in memory_config.layers:
        if not (start <= layer < end) or layer >= len(layers):
            raise ValueError(f"Memory layer {layer} is outside the native model")
        attn = getattr(layers[layer], "self_attn", None)
        if attn is None:
            raise ValueError(f"Native layer {layer} has no self_attn module")
        for attribute in (
            "wo_a",
            "wo_b",
            "n_heads",
            "head_dim",
            "n_local_groups",
            "o_lora_rank",
        ):
            if not hasattr(attn, attribute):
                raise ValueError(
                    f"Native attention at layer {layer} lacks {attribute!r} required "
                    "for route-C MemT injection"
                )
        if int(getattr(attn, "attn_tp_size", 1)) != 1:
            raise ValueError(
                "Route C memory hooks require attention TP=1 on every rank "
                f"(layer {layer} has attn_tp_size={getattr(attn, 'attn_tp_size')}); "
                "launch with --attn-dp-size == --tp-size"
            )
        expected = _wo_a_shadow_shape(attn)
        weight = getattr(attn.wo_a, "weight", None)
        shadow = wo_a_bf16.get(layer)
        if shadow is not None:
            if (
                not isinstance(shadow, torch.Tensor)
                or shadow.dtype != torch.bfloat16
                or tuple(shadow.shape) != expected
            ):
                raise ValueError(
                    f"wo_a BF16 shadow for layer {layer} must be bfloat16 "
                    f"{expected}; got "
                    f"{getattr(shadow, 'dtype', None)} "
                    f"{tuple(getattr(shadow, 'shape', ()))}"
                )
        elif weight is None or getattr(weight, "dtype", None) != torch.bfloat16:
            raise ValueError(
                "Route C requires attn.wo_a.weight to stay BF16 for the MemT read "
                f"projection (layer {layer} has {getattr(weight, 'dtype', None)}); "
                "keep wo_a BF16 or supply a BF16 shadow (native FP8/A5 MXFP8 wo_a)"
            )
        attentions[layer] = attn
    return attentions


def install_native_memory(
    model,
    *,
    memory_config: DeepSeekMemoryConfig | None = None,
    memory_tensors: dict[str, torch.Tensor] | None = None,
    memory_dir=None,
    wo_a_bf16=None,
    max_sessions_per_rank: int = 1,
    max_inflight_commits_per_rank: int = 1,
    runtime: MemoryRuntime | None = None,
    runtime_factory=None,
) -> MemoryInstallation:
    """Mount BF16 memory blocks/hooks on an already-constructed native model.

    The model must have finished its native weight loading first.  The
    returned hooks attach the ``memt`` submodule to the 20 attention modules
    and wrap ``model.forward`` so ``MemoryRuntime.begin/finish`` bracket every
    native forward.  Memory weights come from ``memory_tensors`` (mapping in
    the original HF key namespace) or from ``memory_dir`` produced by the
    route-C converter; exactly one must be supplied.  Pass ``runtime`` to reuse
    an existing :class:`StatePool`/``MemoryRuntime`` (the HTTP control plane
    creates sessions in the same pool), or ``runtime_factory(pool)`` to build a
    subclass such as the verification-only ``AutoSessionRuntime``.

    ``wo_a_bf16`` optionally maps memory-layer -> BF16 ``[G*R, H*D/G]`` tensor.
    It is used when the native backbone keeps a quantized (FP8/MXFP8) ``wo_a``
    (e.g. the official DSV4-0731 checkpoint on A5); the tensor is normally the
    dequantized checkpoint weight captured by the route-C wrapper during
    ``load_weights``.  Layers without a shadow still require a BF16
    ``attn.wo_a.weight``.
    """
    if getattr(model, "_memt_forward_wrapped", False):
        raise RuntimeError("MemT memory is already installed on this model")
    if memory_tensors is not None and memory_dir is not None:
        raise ValueError("Pass either memory_tensors or memory_dir, not both")
    if memory_tensors is None:
        if memory_dir is None:
            raise ValueError("memory_tensors or memory_dir is required")
        memory_tensors = load_memory_bundle(memory_dir)
    if memory_config is None:
        native_config = getattr(model, "config", None)
        if native_config is None:
            raise ValueError(
                "memory_config or a model.config containing the 'memt' block is required"
            )
        memory_config = parse_native_memory_config(native_config)
    wo_a_bf16 = dict(wo_a_bf16 or {})
    attentions = _validate_mount_targets(model, memory_config, wo_a_bf16)
    first_attention = attentions[memory_config.layers[0]]
    weight = getattr(first_attention.wo_a, "weight", None)
    if weight is None:
        raise ValueError(
            "Native attention wo_a has no weight tensor; cannot locate the device"
        )
    device = weight.device
    blocks = build_memory_blocks(memory_config, device=device)
    loaded = load_memory_into_blocks(blocks, memory_tensors)
    if runtime is None:
        pool = StatePool(
            memory_config.state_shapes,
            max_sessions_per_rank=max_sessions_per_rank,
            max_inflight_commits_per_rank=max_inflight_commits_per_rank,
            device=device,
        )
        runtime = (runtime_factory or MemoryRuntime)(pool)
    # A shadow owns the BF16 read-projection weight; attach it as a non-persistent
    # buffer on the native attention so the existing hook can view it exactly as
    # ``wo_a.weight``.  (The native quantized wo_a stays untouched for attention.)
    for layer, shadow in wo_a_bf16.items():
        attn = attentions.get(layer)
        if attn is None:
            continue
        attn.register_buffer(
            "memt_wo_a_bf16",
            shadow.detach().to(device=device, dtype=torch.bfloat16).contiguous(),
            persistent=False,
        )
    model.memt_runtime = runtime
    hooks = DeepSeekMemoryHooks(model, blocks)
    model._memory_hooks = hooks
    original_forward = model.forward

    def wrapped_forward(*args, **kwargs):
        if len(args) >= 3:
            input_ids, positions, forward_batch = args[0], args[1], args[2]
            rest = args[3:]
        else:
            if any(name not in kwargs for name in ("input_ids", "positions", "forward_batch")):
                raise TypeError(
                    "Native MemT-wrapped forward expects input_ids, positions, forward_batch"
                )
            input_ids = kwargs.pop("input_ids")
            positions = kwargs.pop("positions")
            forward_batch = kwargs.pop("forward_batch")
            rest = ()
        return hooks.forward(
            original_forward, input_ids, positions, forward_batch, *rest, **kwargs
        )

    model.forward = wrapped_forward
    model._memt_forward_wrapped = True
    return MemoryInstallation(
        blocks=blocks, runtime=runtime, hooks=hooks, loaded_tensors=loaded
    )
