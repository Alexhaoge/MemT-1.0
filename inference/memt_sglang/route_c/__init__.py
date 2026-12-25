"""Route C integration helpers: MemT BF16 memory on a native DeepSeek-V4 model.

``adapter`` mounts the memory blocks/hooks; ``models`` is the SGLang external
model package; ``wo_a`` builds BF16 shadows when the native backbone keeps a
quantized ``wo_a``; ``autopilot``/``evidence`` are verification-only helpers.
"""

from memt_sglang.route_c.adapter import (
    MemoryInstallation,
    build_memory_blocks,
    install_native_memory,
    load_memory_bundle,
    load_memory_into_blocks,
    parse_native_memory_config,
)
from memt_sglang.route_c.autopilot import AutoSessionRuntime
from memt_sglang.route_c.evidence import Evidence
from memt_sglang.route_c.wo_a import WoACapture, dequant_fp8_block

__all__ = [
    "AutoSessionRuntime",
    "Evidence",
    "MemoryInstallation",
    "WoACapture",
    "build_memory_blocks",
    "dequant_fp8_block",
    "install_native_memory",
    "load_memory_bundle",
    "load_memory_into_blocks",
    "parse_native_memory_config",
]
