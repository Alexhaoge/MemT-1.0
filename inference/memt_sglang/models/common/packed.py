"""Shared token boundaries and metadata checks at the packed memory entry."""

from itertools import accumulate

import torch
from memt_sglang.runtime.device import is_accelerator_device


def boundaries(lengths, device):
    return torch.tensor([0, *accumulate(lengths)], device=device, dtype=torch.int32)


def validate_packed_inputs(block, hidden_states, read_states, write_states, lengths):
    """Check metadata once without reading or synchronizing device tensors."""
    supported_device = is_accelerator_device(hidden_states.device) or (
        hidden_states.device.type == "cpu"
        and hidden_states.dtype == torch.bfloat16
    )
    if (
        hidden_states.ndim != 2
        or hidden_states.shape[1] != block.hidden_size
        or not supported_device
        or hidden_states.dtype != torch.bfloat16
    ):
        raise ValueError(
            "Memory expects BF16 hidden states [tokens, hidden_size] on a CUDA/NPU "
            "device (or CPU for the torch reference backend)"
        )
    if (
        not lengths
        or any(length <= 0 for length in lengths)
        or sum(lengths) != len(hidden_states)
    ):
        raise ValueError("Packed sample lengths must cover the hidden token rows")
    expected = (len(lengths), block.num_heads, block.head_dim, block.head_dim)
    if any(
        tuple(state.shape) != expected
        or state.dtype != torch.float32
        or state.device != hidden_states.device
        for state in (read_states, write_states)
    ):
        raise ValueError(f"Memory expects FP32 states {expected} on the hidden device")
