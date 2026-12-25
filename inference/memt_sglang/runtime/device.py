"""Device-neutral helpers for CUDA, Ascend NPU and CPU reference runs.

MemT's original runtime assumed CUDA in a handful of helpers (stream contexts,
synchronisation, ``Tensor.is_cuda`` guards and ``torch.cuda`` memory queries).
SGLang's Ascend backend presents tensors with ``device.type == "npu"`` and
provides stream primitives under ``torch.npu``.  Keep the CUDA behaviour
byte-for-byte the same while making the eager (non graph) path usable on NPU
and on the CPU reference backend used by unit tests.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os

import torch


def is_npu_available() -> bool:
    """True only when torch_npu is importable and reports a usable device."""
    if importlib.util.find_spec("torch_npu") is None:
        return False
    npu = getattr(torch, "npu", None)
    if npu is None:
        # torch_npu is installed but has not been imported yet (the MemT
        # launcher runs before SGLang's NPU platform bootstrap).  Importing it
        # registers torch.npu; do this only when the package exists.
        try:
            import torch_npu  # noqa: F401
        except Exception:
            return False
        npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        return bool(npu.is_available())
    except Exception:
        return False


# SGLang's Ascend-950 DeepSeek-V4 BF16 rollout requires this exact process-wide
# kernel configuration (sglang/srt/hardware_backend/npu/dsv4/bf16_weights.py:
# _validate_rollout).  MemT's launcher applies them before the server process
# is spawned, because SGLang states only the launcher may set these switches.
NPU_BF16_ENV = {
    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "True",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_FUSE_WQA_WKV": "False",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_DSV4_FP4_EXPERTS": "False",
    "SGLANG_DSV4_FP4_DEQUANT": "False",
    "SGLANG_DSV4_COMPRESS_STATE_DTYPE": "float32",
}


def _npu_env_matches(key: str, actual, expected: str) -> bool:
    """Compare SGLang EnvBool aliases ("True"/"1", "False"/"0") and strings."""
    if actual is None:
        return False
    if expected in ("True", "False"):
        want = expected == "True"
        value = str(actual).strip().lower()
        if value in ("1", "true"):
            return want
        if value in ("0", "false"):
            return not want
        return False
    return actual == expected


def apply_npu_bf16_environment(environment=None) -> None:
    """Set (or verify) the kernel switches required by the A5 BF16 rollout."""
    environment = os.environ if environment is None else environment
    conflicts = {
        key: (environment.get(key), value)
        for key, value in NPU_BF16_ENV.items()
        if key in environment
        and not _npu_env_matches(key, environment.get(key), value)
    }
    if conflicts:
        details = ", ".join(
            f"{key}={actual!r} (expected {wanted!r})"
            for key, (actual, wanted) in conflicts.items()
        )
        raise ValueError(
            "MemT Flash on Ascend A5 BF16 requires SGLang's DeepSeek-V4 BF16 "
            f"kernel switches; conflicting environment: {details}"
        )
    for key, value in NPU_BF16_ENV.items():
        environment[key] = value


def is_npu_device(device) -> bool:
    return torch.device(device).type == "npu"


def is_accelerator_device(device) -> bool:
    """Devices MemT's memory state may be allocated on."""
    return torch.device(device).type in ("cuda", "npu")


def memory_ops_backend(device) -> str:
    """Select the memory update kernels for a device.

    ``MEMT_MEMORY_OPS`` overrides the automatic choice: ``triton`` keeps the
    original CUDA Triton kernels, ``torch`` uses the device-neutral PyTorch
    reference implementation.  Any non-CUDA device (Ascend NPU, CPU tests)
    defaults to the PyTorch path because the bundled Triton kernels are
    CUDA-only.
    """
    override = os.environ.get("MEMT_MEMORY_OPS", "auto").strip().lower()
    if override in ("torch", "reference"):
        return "torch"
    if override == "triton":
        return "triton"
    if override not in ("auto", ""):
        raise ValueError("MEMT_MEMORY_OPS must be one of auto, torch, triton")
    return "triton" if torch.device(device).type == "cuda" else "torch"


def use_triton_memory_ops(device) -> bool:
    return memory_ops_backend(device) == "triton"


def _device_of(device):
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def current_stream(device):
    """Return the current accelerator stream, or ``None`` for CPU."""
    device = _device_of(device)
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    if device.type == "npu":
        npu = getattr(torch, "npu", None)
        return npu.current_stream(device) if npu is not None else None
    return None


@contextlib.contextmanager
def stream_context(stream):
    """Enter ``stream`` when it belongs to an accelerator, else stay on CPU."""
    if stream is None:
        yield
        return
    device = getattr(stream, "device", None)
    device_type = getattr(device, "type", None)
    if device_type == "cuda":
        with torch.cuda.stream(stream):
            yield
    elif device_type == "npu":
        npu = getattr(torch, "npu", None)
        if npu is None:
            yield
        else:
            with npu.stream(stream):
                yield
    else:
        yield


def synchronize(device=None) -> None:
    device = _device_of(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "npu":
        npu = getattr(torch, "npu", None)
        if npu is not None:
            npu.synchronize(device)
    # CPU is synchronous; nothing to do.


def synchronize_stream(stream) -> None:
    if stream is None:
        return
    if hasattr(stream, "synchronize"):
        stream.synchronize()


def is_current_stream_capturing() -> bool:
    """CUDA Graph capture probe; NPU eager execution is never capturing here."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return True
    return False


def torch_compile_enabled() -> bool:
    """Whether the projection closures should be sent through torch.compile.

    CUDA keeps the released compiled behavior by default.  Ascend NPU defaults
    to eager execution (``torch.compile`` would target Inductor/CUDA and the
    ``emulate_precision_casts`` option is CUDA-specific); set
    ``MEMT_TORCH_COMPILE=1`` to opt into TorchAir/Inductor after validating it.
    ``MEMT_TORCH_COMPILE=0`` is useful for CPU correctness tests as well.
    """
    value = os.environ.get("MEMT_TORCH_COMPILE", "auto").strip().lower()
    if value in ("1", "true", "on", "yes"):
        return True
    if value in ("0", "false", "off", "no"):
        return False
    if value not in ("auto", ""):
        raise ValueError("MEMT_TORCH_COMPILE must be auto, 0 or 1")
    if is_npu_available():
        return False
    return torch.cuda.is_available()


def device_memory_snapshot(device=None) -> dict:
    """Optional diagnostics; never used for correctness decisions."""
    device = _device_of(device)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        return {
            "free_bytes": free,
            "total_bytes": total,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
        }
    return {}
