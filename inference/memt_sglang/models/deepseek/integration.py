"""Native attention/WO_B hooks; session ownership remains in shared runtime."""

import torch

from memt_sglang.models.common.hooks import MemoryHooks


class DeepSeekMemoryHooks(MemoryHooks):
    """Preserve adapter BF16 WO_A projection, with full-head DP-local state."""

    def __init__(self, model, blocks):
        self.model = model
        self.blocks = blocks
        self.pending = {}
        self.handles = []
        eager_memory = self.setup_execution(dp_attention=True)
        attentions = {}
        # Validate everything before registering the first block/hook.
        for layer, block in blocks.items():
            if not model.model.start_layer <= layer < model.model.end_layer:
                raise ValueError("Memory layer is outside the native model")
            attn = model.model.layers[layer].self_attn
            parameter = next(block.parameters())
            if hasattr(attn, "memt"):
                raise ValueError("Memory is already attached")
            if (
                block.hidden_size != attn.wo_b.output_size
                or block.num_heads != attn.n_heads
                or block.head_dim != attn.head_dim
                or parameter.device != attn.wo_a.weight.device
            ):
                raise ValueError(
                    "DeepSeek memory and native attention must have matching heads, dimensions and device"
                )
            attentions[layer] = attn
        for layer, attn in attentions.items():
            attn.add_module("memt", blocks[layer])
            self.handles.append(
                attn.register_forward_pre_hook(
                    eager_memory(self._prepare(layer, attn)), with_kwargs=True
                )
            )
            self.handles.append(
                attn.wo_b.register_forward_pre_hook(eager_memory(self._inject(layer)))
            )

    def _prepare(self, layer, attn):
        def hook(module, positional, kwargs):
            runtime = getattr(self.model, "memt_runtime", None)
            graph = self.memory_decode_graph
            capturing = graph is not None and graph.capture_active
            active = (
                runtime is not None
                and runtime.plan is not None
                and bool(runtime.plan.samples)
            )
            if not active and not self.graph_enabled and not capturing:
                return
            # SGLang's non-CUDA (NPU) decoder layers call self_attn with a
            # keyword ``x=``; a positional call is accepted too so the hook is
            # not tied to one call site.
            hidden = kwargs.get("x") if kwargs else None
            if hidden is None and positional:
                hidden = positional[0]
            if hidden is None:
                raise RuntimeError(
                    "MemT attention hook requires the hidden-state input 'x'"
                )
            if len(hidden) == 0:
                return
            output = hidden.new_empty((len(hidden), attn.memt.value_dim))

            memory = (
                graph.read(layer, hidden, attn.memt)
                if capturing
                else (
                    runtime.run_layer(layer, hidden, output, attn.memt)
                    if active
                    else output.zero_()
                )
            )

            # Attention TP is 1: no head slicing and no collective on memory.
            memory = memory.view(len(hidden), attn.n_heads, attn.head_dim)
            memory = memory.reshape(len(hidden), attn.n_local_groups, -1)
            # Route C: a native FP8/MXFP8 ``wo_a`` keeps its quantized weight for
            # the attention projection; the memory read uses the BF16 shadow of
            # the same (dequantized) checkpoint matrix attached by the adapter.
            weight = getattr(attn, "memt_wo_a_bf16", None)
            if weight is None:
                weight = attn.wo_a.weight
            weight = weight.view(attn.n_local_groups, attn.o_lora_rank, -1)
            if memory.device.type == "npu":
                # Explicit grouped bmm avoids relying on an Inductor/einsum
                # decomposition on Ascend; it is algebraically identical to
                # einsum("tgd,grd->tgr", memory, weight).
                projected = torch.bmm(
                    memory.transpose(0, 1), weight.transpose(1, 2)
                ).transpose(0, 1)
                self.pending[layer] = projected.flatten(1)
            else:
                self.pending[layer] = torch.einsum(
                    "tgd,grd->tgr", memory, weight
                ).flatten(1)

        return hook

    def _inject(self, layer):
        def hook(module, positional):
            memory = self.pending.pop(layer, None)
            if (
                self.memory_decode_graph is not None
                and self.memory_decode_graph.capture_active
                and memory is not None
            ):
                self.memory_decode_graph.injected.add((layer, len(memory)))
            return (
                positional
                if memory is None
                else (positional[0] + memory, *positional[1:])
            )

        return hook
