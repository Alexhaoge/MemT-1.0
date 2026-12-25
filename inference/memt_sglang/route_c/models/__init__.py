"""SGLang external model package for route C (native DeepSeek-V4 + BF16 MemT memory).

Importing this package by SGLang (``SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models``)
scans its modules and registers every ``EntryClass`` by class name, overriding
the stock ``DeepseekV4ForCausalLM`` entry in the model registry.
"""
