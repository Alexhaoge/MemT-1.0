"""BF16 ``wo_a`` shadows for a quantized native DeepSeek-V4 backbone.

Route C's memory read is projected with the backbone's ``o_a_proj``/``wo_a``
matrix (``o += wo_a(read)`` before ``wo_b``).  The plugin expects a BF16
``attn.wo_a.weight``.  The official low-precision DeepSeek-V4-Flash-0731
checkpoint stores ``wo_a`` as block-FP8 (``float8_e4m3fn`` + ``float8_e8m0fnu``
128x128 block scale), and on Ascend A5 SGLang additionally repacks it into an
MXFP8 layout (``use_npu_arch35_mxfp8_wo_a``).  The attention projection keeps
using that quantized native weight; only the memory read projection uses a BF16
**shadow of the dequantized checkpoint matrix**, built once while the original
weight/scale pair is still in its checkpoint layout.

Everything in this module is pure PyTorch so it can be unit-tested on CPU; the
SGLang name mapper is imported lazily and is optional.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger("memt.route_c")

_MARK = "[route_c]"


def _log(message, *args):
    text = message % args if args else message
    logger.info("%s %s", _MARK, text)
    print(f"{_MARK} {text}", flush=True)


def canonical_native_name(name):
    """Checkpoint name -> SGLang native parameter name (best effort)."""
    try:
        from sglang.srt.model_loader.deepseek_v4_names import (
            remap_weight_name_to_dpsk_hf_format,
        )

        return remap_weight_name_to_dpsk_hf_format(name)
    except Exception:
        return name


def dequant_fp8_block(weight, scale, out_dtype=torch.bfloat16):
    """Dequantize a block-scaled FP8 checkpoint weight to BF16.

    Mirrors ``sglang.srt.models.deepseek_v4._dequant_fp8``: ``weight`` is
    ``float8_e4m3fn [N, K]`` (row-major output/input) and ``scale`` is
    ``float8_e8m0fnu`` (or uint8 holding e8m0 bits, or float32 inverse scale) of
    shape ``[ceil(N/bn), ceil(K/bk)]``.  For the official DSV4-0731 ``wo_a``
    this is ``[8192, 4096]`` with a ``[64, 32]`` e8m0 scale (128x128 blocks).
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"Expected float8_e4m3fn wo_a weight, got {weight.dtype}")
    if scale.dtype == torch.uint8:
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            raise ValueError("uint8 e8m0 scales need torch.float8_e8m0fnu")
        scale = scale.view(e8m0)
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if scale.dtype not in (e8m0_dtype, torch.float32) or e8m0_dtype is None:
        raise ValueError(f"Expected e8m0 or float32 wo_a block scale, got {scale.dtype}")
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            f"Expected 2-D wo_a weight/scale, got {tuple(weight.shape)} / "
            f"{tuple(scale.shape)}"
        )
    n, k = weight.shape
    sn, sk = scale.shape
    if sn == 0 or sk == 0 or n % sn or k % sk:
        raise ValueError(
            f"wo_a weight {tuple(weight.shape)} is not divisible by scale "
            f"{tuple(scale.shape)}"
        )
    block_scale = (
        scale.float()
        .repeat_interleave(n // sn, dim=0)[:n]
        .repeat_interleave(k // sk, dim=1)[:, :k]
    )
    return (weight.float() * block_scale).to(out_dtype)


class WoACapture:
    """Intercept FP8 ``wo_a`` weight/scale pairs in the weight stream.

    Yields every ``(name, tensor)`` unchanged to the native loader while holding
    the original checkpoint-layout FP8 weight/scale until both halves are seen,
    then computes the BF16 shadow once and releases the FP8 references.  A BF16
    (or online-quantized) backbone ``wo_a`` needs no shadow and is recorded in
    ``bf16_layers``.
    """

    def __init__(self, layers):
        self.layers = set(int(layer) for layer in layers)
        self._pending: dict[int, dict[str, torch.Tensor]] = {}
        self.shadows: dict[int, torch.Tensor] = {}
        self.bf16_layers: set[int] = set()
        self.seen_layers: set[int] = set()

    @staticmethod
    def classify(name):
        native = canonical_native_name(name)
        parts = native.split(".")
        if (
            len(parts) == 6
            and parts[0] == "model"
            and parts[1] == "layers"
            and parts[2].isdigit()
            and parts[3] == "self_attn"
            and parts[4] == "wo_a"
        ):
            if parts[5] == "weight":
                return int(parts[2]), "weight"
            if parts[5] == "weight_scale_inv":
                return int(parts[2]), "scale"
        return None, None

    def transform(self, weights):
        for name, tensor in weights:
            layer, kind = self.classify(name)
            if layer is not None and layer in self.layers and isinstance(tensor, torch.Tensor):
                self.seen_layers.add(layer)
                entry = self._pending.setdefault(layer, {})
                if kind == "weight":
                    if tensor.dtype == torch.float8_e4m3fn:
                        entry["weight"] = tensor
                    elif tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
                        # BF16 / online-quantized backbone: native wo_a stays BF16.
                        self._pending.pop(layer, None)
                        self.bf16_layers.add(layer)
                    else:
                        entry["weight"] = tensor
                else:
                    entry["scale"] = tensor
                if "weight" in entry and "scale" in entry:
                    weight = entry["weight"]
                    scale = entry["scale"]
                    if weight.dtype == torch.float8_e4m3fn:
                        self.shadows[layer] = dequant_fp8_block(weight, scale)
                        _log(
                            "wo_a BF16 shadow layer=%d from FP8 weight %s + scale %s",
                            layer,
                            tuple(weight.shape),
                            tuple(scale.shape),
                        )
                    self._pending.pop(layer, None)
            yield name, tensor

    def remaining(self):
        """Memory layers for which no FP8 shadow and no BF16 wo_a was seen."""
        return sorted(
            layer
            for layer in self.layers
            if layer not in self.shadows and layer not in self.bf16_layers
        )
