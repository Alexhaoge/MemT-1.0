"""SGLang 0.5.16 native DeepSeek plus HF-loaded session memory."""

import torch
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as NativeDeepseekV4

from memt_sglang.models.common.weights import load_hf_weights
from memt_sglang.models.deepseek.integration import (
    DeepSeekMemoryHooks,
)
from memt_sglang.models.deepseek.layer import DeepSeekMemoryBlock
from memt_sglang.models.deepseek.weights import classify_memory, native_weights


def _enable_npu_bf16_layout(model, config, quant_config):
    """Opt the MemT subclass into SGLang's Ascend-950 BF16 DSV4 rollout.

    SGLang's ``maybe_configure_bf16`` only registers its Ascend adapter for the
    stock ``deepseek_v4`` model type / architecture.  MemT keeps its own
    ``memt_deepseek_v4`` HF type and model registry entry, so the adapter never
    wraps this class automatically.  Reproduce the adapter's constructor setup
    here: the layout marker makes the NPU attention/pool hooks choose the full
    BF16 KV layout, FP32 router logits match the stock BF16 rollout, and the
    checked weight filter validates BF16 tensors before the native loader.

    Only applies to the unquantized Flash path on a live NPU.  CPU/CUDA keep
    the original behavior; the quantized backbone path (route C) has its own
    loader and must not set ``_npu_v4_layout``.
    """
    if quant_config is not None:
        return None
    from memt_sglang.runtime.device import is_npu_available

    if not is_npu_available():
        return None
    from sglang.srt.hardware_backend.npu.dsv4.bf16_weights import (
        init_npu_weight_filter,
    )
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout

    config.router_fp32 = True
    config._npu_v4_layout = NPUDSV4KVLayout.V4_FULL_BF16
    return init_npu_weight_filter(model, config)


class MemTDeepseekV4ForCausalLM(NativeDeepseekV4):
    """Native backbone names plus the published MemT memory parameter names."""

    def __init__(self, config, quant_config=None, prefix=""):
        from memt_sglang.runtime.features import enabled

        if enabled("C4_STABLE_TOPK"):
            # Stable selection is an optional reference policy. Native top-k
            # remains usable with capture when the operator selects it.
            from memt_sglang.runtime.stable_c4 import STABLE_TOPK_WIDTH
            from memt_sglang.runtime.stable_c4 import install as install_stable_c4

            # The fallback is the width stable_c4 itself ships a kernel for, so a
            # config without index_topk and the installer agree by construction
            # instead of by two copies of the same literal.
            width = getattr(config, "index_topk", None)
            install_stable_c4(
                {"index_topk": STABLE_TOPK_WIDTH if width is None else width}
            )
        if enabled("MEMORY_DECODE_GRAPH"):
            from sglang.srt.runtime_context import get_server_args

            from memt_sglang.runtime.features import (
                require_flash_capture_owners,
                validate_flash_decode_graph,
            )

            validate_flash_decode_graph(get_server_args())
            require_flash_capture_owners()
        self._memory_config = config.memory_config
        self._memory_loaded = False
        self._npu_weight_filter = _enable_npu_bf16_layout(self, config, quant_config)
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        if enabled("MEMORY_DECODE_GRAPH") and not getattr(
            self.model, "_pin_decode_graph_owners", False
        ):
            raise ValueError(
                "Flash graph tensor ownership is disabled in the native model"
            )
        self.memt_state_shapes = self._memory_config.state_shapes

    def load_weights(self, weights, is_nextn=False):
        if is_nextn or self._memory_loaded:
            raise ValueError("DeepSeek memory does not support MTP or hot reload")
        self._memory_loaded = True  # A failed native load also requires a new model.
        weights = native_weights(weights, self.config)
        memory_config = self._memory_config
        blocks = {
            layer: DeepSeekMemoryBlock(
                memory_config,
                device=self.model.layers[layer].self_attn.wo_a.weight.device,
                dtype=torch.bfloat16,
            )
            for layer in memory_config.layers
        }

        def native_load(stream):
            if self._npu_weight_filter is not None:
                stream = self._npu_weight_filter(stream, is_nextn=False)
            return super(MemTDeepseekV4ForCausalLM, self).load_weights(
                stream, is_nextn=False
            )

        result = load_hf_weights(
            weights,
            native_load,
            blocks,
            classify_memory,
        )
        # Register memory only after native strict checks and post-load transforms.
        self._memory_hooks = DeepSeekMemoryHooks(self, blocks)
        return result

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        if not hasattr(self, "_memory_hooks"):
            raise RuntimeError("DeepSeek memory weights have not loaded successfully")
        # Native signature: deepseek_v4.py:2490-2497 at fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1.
        return self._memory_hooks.forward(
            super().forward,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
