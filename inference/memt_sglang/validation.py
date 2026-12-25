"""Model configuration validation and post-parse server startup policy."""

import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from memt_sglang.models.common.hf_config import memt_model
from memt_sglang.runtime.config import RuntimeConfig


def _arg(args, name, default=None):
    """Read a ServerArgs value, preferring SGLang 1.0's resolved declaration.

    ``ServerArgs`` keeps the operator input in its fields after
    ``resolve_once()``; defaults/decisions live in ``_resolved_overrides`` and
    are read through ``resolution_result``.  Before resolution (or on older
    SGLang / fake args in unit tests) the helper falls back to ``getattr``.
    """
    try:
        from sglang.srt.arg_groups.overrides import resolution_result
    except Exception:
        return getattr(args, name, default)
    try:
        return resolution_result(args, name, default)
    except Exception:
        return getattr(args, name, default)


# Integration reasons and extension requirements are documented in
# docs/INTEGRATION_CONSTRAINTS.md; these are implementation boundaries, not
# benchmark qualification lists.
REQUIRED_SERVER_VALUES = {
    "disable_radix_cache": True,
    "pp_size": 1,
    "attn_cp_size": 1,
    "dcp_size": 1,
    "tokenizer_worker_num": 1,
    "nnodes": 1,
    "quantization": None,
    "speculative_algorithm": None,
    "disaggregation_mode": "null",
    "grpc_port": None,
}
SUPPORTED_SERVER_VALUES = {
    "dtype": ("auto", "bfloat16"),
    "load_format": ("auto", "safetensors"),
    "model_config_parser": ("auto", "hf"),
    "model_impl": ("auto", "sglang"),
}
DISALLOWED_SERVER_FLAGS = (
    "trust_remote_code",
    "use_ray",
    "encoder_only",
    "language_only",
    "is_embedding",
    "grpc_mode",
    "skip_tokenizer_init",
    "enable_dp_lm_head",
    "enable_return_hidden_states",
    "enable_prefill_cp",
    "enable_dsa_prefill_context_parallel",
    "enable_two_batch_overlap",
    "enable_single_batch_overlap",
    "enable_torch_compile",
    "enable_lora",
    "enable_hierarchical_cache",
)
MODEL_SERVER_VALUES = {
    # Pro requires DP1 and FP32 Mamba SSM state; its memory integration has no
    # DP-attention path. Enforced before model load, like the Nano/Flash entries.
    "memt-pro": {
        "enable_dp_attention": (False,),
        "dp_size": (1,),
        "kv_cache_dtype": ("auto", "bfloat16"),
        "mamba_ssm_dtype": ("float32",),
    },
    "memt-nano": {
        "enable_dp_attention": (False,),
        "kv_cache_dtype": ("auto", "bfloat16"),
    },
    "memt-flash": {
        "enable_dp_attention": (True,),
        "kv_cache_dtype": ("auto", "fp8_e4m3"),
    },
}
DETERMINISTIC_SERVER_VALUES = {
    "disable_custom_all_reduce": True,
    "enforce_disable_flashinfer_allreduce_fusion": True,
    "moe_a2a_backend": "none",
    "enable_symm_mem": False,
}


# MemT's graph capture, stable C4 overlay, query chunk scheduler patches and
# overlap phases target CUDA/SGLang internals; the eager Ascend A5 BF16 path
# does not implement them.  Reject explicit requests instead of silently
# ignoring an experiment switch.
NPU_FLASH_UNSUPPORTED_ENV = (
    "PREFILL_GRAPH",
    "DECODE_GRAPH",
    "MEMORY_DECODE_GRAPH",
    "C4_STABLE_TOPK",
    "QUERY_CHUNKS",
    "NANO_COMPILE",
    "SLOT_READ",
    "PADDED_DECODE_QUERY",
    "COMMIT_PLAN_CACHE",
    "OVERLAP",
    "DECODE_ONLY_OVERLAP",
    "PREFILL_OVERLAP",
    "DECODE_OVERLAP",
)

# These features depend on SGLang internals that changed in 1.0 (GPU graph
# runners, stable-C4 overlay, PrefillOutcome/Req fields).  Until a follow-up
# ports them, Flash must run eagerly on both CUDA and Ascend; rejecting them
# explicitly is safer than enabling a path that fails inside the scheduler.
FLASH_EAGER_ONLY_ENV = (
    "PREFILL_GRAPH",
    "DECODE_GRAPH",
    "MEMORY_DECODE_GRAPH",
    "C4_STABLE_TOPK",
    "QUERY_CHUNKS",
)


def _validate_flash_latest(args, model, environment):
    if model != "memt-flash":
        return
    from memt_sglang.runtime.features import enabled

    requested = [
        name
        for name in FLASH_EAGER_ONLY_ENV
        if enabled(name, environment=environment)
    ]
    if requested:
        raise ValueError(
            "MemT Flash on the SGLang 1.0 compatibility baseline supports only "
            "the eager path; these experimental features are not ported yet: "
            + ", ".join("MEMT_EXPERIMENT_" + name + "=0" for name in requested)
            + ". For CUDA use the last 0.5.16-compatible release/patch; on "
            "Ascend A5 use the eager BF16 launch profile."
        )


def _validate_npu_flash(args, model, environment, *, npu_available):
    """Eager Ascend-950 BF16 Flash policy.

    SGLang's NPU DeepSeek-V4 BF16 rollout uses the ``dsv4`` attention backend
    and BF16 KV cache, and executes the model eagerly from the memory module's
    point of view.  Keep the validation explicit so a CUDA-only experiment
    switch cannot be mistaken for a working NPU configuration.
    """
    if model != "memt-flash" or not npu_available:
        return
    from memt_sglang.runtime.features import enabled

    requested = [
        name
        for name in NPU_FLASH_UNSUPPORTED_ENV
        if enabled(name, environment=environment)
    ]
    from memt_sglang.runtime.query_coalescing import config_from_env

    coalescing_configured = False
    try:
        coalescing_configured = config_from_env(environment=environment) is not None
    except TypeError:
        # Older helper signature has no environment keyword; evaluate the
        # process environment only when the caller supplied os.environ.
        if environment is os.environ:
            coalescing_configured = config_from_env() is not None
    if coalescing_configured:
        requested.append("QUERY_COALESCE")
    if requested:
        where = {"QUERY_COALESCE": "MEMT_EXPERIMENT_QUERY_COALESCE_MS=0"}
        raise ValueError(
            "MemT Flash on Ascend A5 currently supports only the eager BF16 "
            "path; disable: "
            + ", ".join(
                where.get(name, "MEMT_EXPERIMENT_" + name + "=0")
                for name in requested
            )
        )
    backend = _arg(args, "attention_backend", None)
    if backend != "dsv4":
        raise ValueError(
            "MemT Flash on Ascend A5 requires --attention-backend dsv4 "
            f"(got {backend!r})"
        )
    if _arg(args, "kv_cache_dtype", None) not in ("auto", "bfloat16", "bf16"):
        raise ValueError(
            "MemT Flash on Ascend A5 BF16 requires --kv-cache-dtype bfloat16 "
            f"(got {_arg(args, 'kv_cache_dtype', None)!r})"
        )
    from memt_sglang.runtime.device import NPU_BF16_ENV, _npu_env_matches

    for key, expected in NPU_BF16_ENV.items():
        actual = environment.get(key)
        if not _npu_env_matches(key, actual, expected):
            raise ValueError(
                f"MemT Flash on Ascend A5 BF16 requires {key}={expected!r} "
                f"(got {actual!r}); start through memt_sglang.launch"
            )


def validate_model_config(config):
    """Return the MemT family and validated memory configuration."""
    model = memt_model(config)
    if model == "memt-nano":
        from memt_sglang.models.qwen.config import parse_memory_config
    elif model == "memt-flash":
        from memt_sglang.models.deepseek.config import parse_memory_config
    elif model == "memt-pro":
        from memt_sglang.models.nemotron.config import parse_memory_config
    else:
        raise ValueError(
            "Only MemT-1.0-Nano, MemT-1.0-Flash and MemT-1.0-Pro configs are supported"
        )
    return model, parse_memory_config(config)


def validate_runtime_config(config, override, capacity_overrides):
    if not isinstance(override, Mapping) or set(override) - {"memt_runtime"}:
        raise ValueError(
            "Model structure must come from config.json; only memt_runtime may be overridden"
        )
    declared = config.get("memt_runtime", {})
    updated = override.get("memt_runtime", {})
    if not isinstance(declared, Mapping) or not isinstance(updated, Mapping):
        raise ValueError("memt_runtime must be an object")
    runtime = {**asdict(RuntimeConfig()), **declared, **updated}
    runtime.update(
        {name: value for name, value in capacity_overrides.items() if value is not None}
    )
    return asdict(RuntimeConfig.from_hf_config({"memt_runtime": runtime}))


def _validate_query_coalescing_layout(args, model):
    """Coalescing layouts: hard limits plus the validated Flash MoE split.

    Nano: the TP leader broadcasts each decision on the attention-TP group, which
    needs no DP attention (already enforced for Nano) and works for any TP size.
    Flash: the DP path all-reduces one row per attention-DP rank on the world
    group, so it needs attention DP with attention TP1
    (tp == attn_dp_size == ep, model replicas dp_size == 1) and
    attn_dp_size >= 2.
    """
    tp, ep = _arg(args, "tp_size"), _arg(args, "ep_size")
    replicas = _arg(args, "dp_size", 1)
    attn_dp = _arg(args, "attn_dp_size", 1)
    if model == "memt-nano":
        return
    if not (attn_dp >= 2 and tp == attn_dp and ep == tp and replicas == 1):
        raise ValueError(
            "Query coalescing requires DP attention with attention TP1 "
            f"(tp == attn_dp_size == ep, dp_size == 1, attn_dp_size >= 2); "
            f"got tp={tp}, attn_dp_size={attn_dp}, ep={ep}, dp_size={replicas}"
        )


def _validate_rocm_shared_experts(args, model):
    """Refuse Nano on ROCm unless SGLang keeps the shared expert unfused.

    With aiter, SGLang 0.5.16 serves the Qwen3.5-MoE shared expert as an extra
    fused MoE slot, but the text-only Qwen3_5MoeForCausalLM loader that Nano
    wraps has no shared_expert -> experts.{num_experts} remap. Every
    shared-expert weight is then skipped with only a warning and the server
    still starts. Fixed upstream in sgl-project/sglang#40754 (v0.5.21); CUDA
    never fuses this shared expert.
    """
    if model != "memt-nano" or _arg(args, "disable_shared_experts_fusion"):
        return
    import torch

    if torch.version.hip is not None:
        raise ValueError(
            "MemT-1.0-Nano on ROCm requires --disable-shared-experts-fusion: "
            "SGLang 0.5.16 otherwise skips every shared-expert weight at load "
            "(sgl-project/sglang#40754)"
        )


def validate_server_args(
    args,
    model,
    *,
    chunk_tokens,
    model_path,
    runtime,
    config_file=None,
    deterministic_communication=False,
    environment=None,
):
    """Validate all policy-relevant arguments once, before server construction."""
    # SGLang consumes --config before constructing ServerArgs; it is not a field.
    if config_file is not None:
        raise ValueError("MemT does not support --config merging")
    environment = os.environ if environment is None else environment
    _validate_rocm_shared_experts(args, model)
    from memt_sglang.runtime.device import is_npu_available

    npu_available = is_npu_available()
    _validate_flash_latest(args, model, environment)
    _validate_npu_flash(args, model, environment, npu_available=npu_available)
    from memt_sglang.runtime.features import (
        validate_graphs,
        validate_overlap,
        validate_query_chunks,
    )
    from memt_sglang.runtime.query_coalescing import config_from_env

    validate_graphs(args)
    validate_overlap(args)
    validate_query_chunks(args)
    if config_from_env() is not None:
        _validate_query_coalescing_layout(args, model)
        if _arg(args, "enable_prefill_delayer"):
            raise ValueError(
                "Query coalescing cannot be combined with native prefill delay"
            )
    for name, expected in REQUIRED_SERVER_VALUES.items():
        if _arg(args, name) != expected:
            raise ValueError(f"MemT requires {name}={expected!r}")
    for name, supported in SUPPORTED_SERVER_VALUES.items():
        if _arg(args, name) not in supported:
            raise ValueError(f"MemT requires {name} in {supported!r}")
    for name in DISALLOWED_SERVER_FLAGS:
        if hasattr(args, name) and _arg(args, name):
            raise ValueError(f"MemT does not support {name}")
    for name, supported in MODEL_SERVER_VALUES[model].items():
        if model == "memt-flash" and name == "kv_cache_dtype" and npu_available:
            supported = ("auto", "bfloat16", "bf16")
        if name == "enable_dp_attention" and not hasattr(args, name):
            value = _arg(args, "attn_dp_size", 1) > 1
        else:
            value = _arg(args, name)
        if value not in supported:
            raise ValueError(f"{model} requires {name} in {supported!r}")
    tp_size = _arg(args, "tp_size")
    _attn_dp = _arg(args, "attn_dp_size", _arg(args, "dp_size", 1))
    if model == "memt-flash" and tp_size != _attn_dp:
        raise ValueError(
            "MemT-1.0-Flash requires attention TP=1 (attn_dp_size == tp_size)"
        )
    minimum_prefill = chunk_tokens
    max_prefill_tokens = _arg(args, "max_prefill_tokens", None)
    if max_prefill_tokens is None:
        # SGLang 1.0 resolves omitted capacity flags inside Engine after this
        # plugin-level check; require the operator's explicit value instead of
        # reading a not-yet-resolved None as if it were resolved.
        raise ValueError(
            "MemT on SGLang 1.0 requires an explicit --max-prefill-tokens "
            f"(>= {minimum_prefill}); run through memt_sglang.launch or pass "
            "the documented start-script flags."
        )
    if max_prefill_tokens < minimum_prefill:
        raise ValueError(f"max_prefill_tokens must be at least {minimum_prefill}")
    if Path(_arg(args, "model_path")).expanduser().resolve() != Path(model_path).resolve():
        raise ValueError("Engine model path differs from the validated config.json")
    if json.loads(_arg(args, "json_model_override_args")) != {"memt_runtime": runtime}:
        raise ValueError("Engine overrides differ from the validated runtime config")
    if model == "memt-pro":
        for key, expected in (
            ("SGLANG_MAMBA_SSM_DTYPE", "float32"),
            ("SGLANG_MAMBA_CONV_DTYPE", "bfloat16"),
        ):
            if environment.get(key, expected) != expected:
                raise ValueError(f"Pro requires {key}={expected}")
    if environment.get("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", "0").lower() not in (
        "0",
        "false",
        "",
    ):
        raise ValueError("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES must be disabled")
    if deterministic_communication:
        for name, expected in DETERMINISTIC_SERVER_VALUES.items():
            if _arg(args, name) != expected:
                raise ValueError(
                    f"Deterministic communication requires {name}={expected!r}"
                )
