"""Route-C external model: native DeepSeek-V4 + BF16 MemT memory (C1/C2 hybrid).

Registered through SGLang's external model package mechanism::

    SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models

which makes the ``EntryClass`` below replace the stock
``sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM`` for the architecture name
``DeepseekV4ForCausalLM``.  The class is a thin subclass; the native backbone
construction, weight loader, quantization and forward stay SGLang's.

Two route-C modes share this class:

* **C-a (native low-precision backbone)** -- model path is a shim of the
  official low-precision DeepSeek-V4-Flash-0731 checkpoint (``quantization_config``
  fp8 block-128 + packed FP4 experts).  A5's native loader quantizes ``wo_a`` to
  MXFP8 (``use_npu_arch35_mxfp8_wo_a``), so this wrapper intercepts the
  original FP8 ``wo_a.weight`` / ``wo_a.scale`` checkpoint pair for the 20
  memory layers while streaming weights into ``super().load_weights`` and keeps
  a BF16 **shadow of the dequantized checkpoint matrix**.  The native quantized
  ``wo_a`` remains untouched for the attention projection; only the memory read
  projection (``wo_a(read)`` in front of ``wo_b``) uses the BF16 shadow.
  Memory weights come from a route-C memory bundle directory (the two
  ``memt-*.safetensors`` shards of MemT-1.0-Flash, symlinked) through the
  existing strict loader.

* **C-b (online-quantized MemT backbone)** -- ``MEMT_ROUTE_C_FEED=online`` asks
  ``memt_sglang.route_c.online_feed.feed(weights, config)`` to translate the
  published MemT HF tensor stream to the native public DeepSeek-V4 namespace
  (in-flight, no 568 GB converted checkpoint on disk) and to split out the 300
  ``*.self_attn.memt.*`` BF16 memory tensors.  With ``--quantization mxfp8`` the
  native loader keeps ``wo_a`` BF16, so no shadow is needed.

After the native strict weight load, :func:`install_native_memory` attaches one
BF16 :class:`DeepSeekMemoryBlock` per memory layer (layers 4,6,...,42), loads all
300 memory tensors strictly, creates the FP32 ``StatePool`` and installs the
existing plugin ``DeepSeekMemoryHooks`` (``self_attn`` pre-hook computes the
memory read + grouped ``wo_a`` projection; ``wo_b`` pre-hook adds it to the
output-projection input).  ``model.forward`` is wrapped to bracket every native
forward with ``MemoryRuntime.begin/finish``.

Verification-only additions (no production semantics changed):

* ``MEMT_ROUTE_C_AUTO_SESSION=1`` builds an :class:`AutoSessionRuntime` so a
  ``memt|<session>|<op>|<nonce>`` rid sent to the normal SGLang ``/generate``
  endpoint creates its session, commits with auto-publish, and lets a later
  query read the published state (single rank, single-shot transactions).
* ``MEMT_ROUTE_C_EVIDENCE=1`` writes JSONL evidence of plans, per-layer reads,
  and the residual added in front of ``wo_b``.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import torch

from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM as NativeDeepseekV4

from memt_sglang.models.deepseek.config import parse_native_memory_config
from memt_sglang.route_c.adapter import install_native_memory
from memt_sglang.route_c.wo_a import WoACapture

logger = logging.getLogger("memt.route_c")

_MARK = "[route_c]"


def _log(message, *args):
    text = message % args if args else message
    logger.info("%s %s", _MARK, text)
    # The marker is also printed so it survives a logger level change in the
    # SGLang worker; one line per model load, not per request.
    print(f"{_MARK} {text}", flush=True)


def _memory_config(config):
    """Memory geometry from ``MEMT_ROUTE_C_CONFIG`` or the shim ``memt`` block."""
    path = os.environ.get("MEMT_ROUTE_C_CONFIG", "").strip()
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return parse_native_memory_config(raw)
    memt = getattr(config, "memt", None)
    if isinstance(memt, dict):
        return parse_native_memory_config(config)
    raise ValueError(
        "Route C needs MemT memory geometry: set MEMT_ROUTE_C_CONFIG to the MemT "
        "config.json or keep a top-level 'memt' block in the model config"
    )


class DeepseekV4ForCausalLM(NativeDeepseekV4):
    """Stock SGLang ``DeepseekV4ForCausalLM`` plus route-C MemT memory."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self._route_c_memory_config = _memory_config(config)
        self._route_c_wo_a_bf16: dict[int, torch.Tensor] = {}
        self._route_c_memory_installed = False
        self._route_c_installation = None
        self._route_c_feed = os.environ.get("MEMT_ROUTE_C_FEED", "native").strip().lower()
        self._route_c_pending_memory = None
        self._route_c_defer_install = False

    # -- weights -------------------------------------------------------------
    def load_weights(self, weights, is_nextn=False):
        if is_nextn:
            return super().load_weights(weights, is_nextn=is_nextn)
        if self._route_c_memory_installed:
            # Weight reload (update_weights_from_disk etc.): the memory blocks are
            # frozen BF16 and already installed; delegate the native reload only.
            return super().load_weights(weights, is_nextn=is_nextn)

        memory_tensors = None
        if self._route_c_feed == "online":
            from memt_sglang.route_c import online_feed

            weights, memory_tensors = online_feed.feed(weights, self.config)
        elif self._route_c_feed != "native":
            raise ValueError(
                f"MEMT_ROUTE_C_FEED must be 'native' or 'online'; got "
                f"{self._route_c_feed!r}"
            )

        capture = WoACapture(self._route_c_memory_config.layers)
        result = super().load_weights(capture.transform(weights), is_nextn=is_nextn)

        expected_shadow = bool(
            getattr(self, "wo_a_fp8", False)
            or getattr(self, "use_npu_arch35_mxfp8_wo_a", False)
        )
        missing = capture.remaining()
        if expected_shadow and missing:
            raise ValueError(
                "Route C could not capture an FP8 wo_a weight/scale pair for memory "
                f"layers {missing}; wo_a is quantized but no BF16 shadow is available"
            )
        self._route_c_wo_a_bf16 = capture.shadows
        # C-b online MXFP8 needs a BF16 -> MXFP8 post-load pass over every
        # expert.  Installing the 6.7 GiB BF16 memory weights and the FP32
        # StatePool before that pass leaves the 96 GiB A5 cards with no room
        # for the quantizer's temporary tensors.  Defer the memory install to
        # the first forward, after the loader has finished post-processing and
        # released the BF16 expert storage.  Native (C-a) keeps the original
        # immediate install path.
        self._route_c_defer_install = (
            self._route_c_feed == "online"
            and os.environ.get("MEMT_ROUTE_C_DEFER_INSTALL", "1").strip().lower()
            not in ("0", "false", "no")
        )
        if self._route_c_defer_install:
            self._route_c_pending_memory = memory_tensors
            _log(
                "DEFERRED memory install until first forward (online feed; "
                "memory_tensors=%s)",
                None if memory_tensors is None else len(memory_tensors),
            )
        else:
            self._route_c_install_memory(memory_tensors=memory_tensors)
        return result

    # -- forward -------------------------------------------------------------
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        if (
            not self._route_c_memory_installed
            and self._route_c_pending_memory is not None
        ):
            memory_tensors = self._route_c_pending_memory
            self._route_c_pending_memory = None
            self._route_c_install_memory(memory_tensors=memory_tensors)
            # install_native_memory has replaced self.forward with the
            # runtime-bracketed wrapper; dispatch through it so the first
            # forward is also inside MemoryRuntime.begin/finish.
            return self.forward(
                input_ids,
                positions,
                forward_batch,
                input_embeds=input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    # -- memory installation -------------------------------------------------
    def _route_c_install_memory(self, memory_tensors=None):
        from memt_sglang.route_c.autopilot import AutoSessionRuntime
        from memt_sglang.route_c.evidence import (
            Evidence,
            attach_injection_observers,
        )

        memory_config = self._route_c_memory_config
        memory_dir = os.environ.get("MEMT_ROUTE_C_MEMORY_DIR", "").strip() or None
        if memory_tensors is None and memory_dir is None:
            raise ValueError(
                "Route C has no memory weights: set MEMT_ROUTE_C_MEMORY_DIR to a "
                "directory holding only the memt shards (C-a), or use C-b online feed"
            )
        if memory_tensors is not None and memory_dir is not None:
            memory_dir = None

        max_sessions = int(os.environ.get("MEMT_ROUTE_C_MAX_SESSIONS", "1"))
        max_commits = int(os.environ.get("MEMT_ROUTE_C_MAX_COMMITS", "1"))
        auto_session = os.environ.get("MEMT_ROUTE_C_AUTO_SESSION", "1").strip() not in (
            "0",
            "false",
            "False",
        )
        evidence = Evidence.from_env()

        def runtime_factory(pool):
            return AutoSessionRuntime(pool, evidence=evidence)

        shadows = dict(self._route_c_wo_a_bf16)
        installation = install_native_memory(
            self,
            memory_config=memory_config,
            memory_tensors=memory_tensors,
            memory_dir=memory_dir,
            wo_a_bf16=shadows or None,
            max_sessions_per_rank=max_sessions,
            max_inflight_commits_per_rank=max_commits,
            runtime_factory=runtime_factory if auto_session else None,
        )
        self._route_c_wo_a_bf16 = {}
        self._route_c_installation = installation
        self._route_c_memory_installed = True
        attach_injection_observers(self, installation, evidence)

        first = memory_config.layers[0]
        first_attn = self.model.layers[first].self_attn
        native_dtype = str(first_attn.wo_a.weight.dtype)
        shadow = getattr(first_attn, "memt_wo_a_bf16", None)
        info = {
            "layers": list(memory_config.layers),
            "memory_tensors": int(installation.loaded_tensors),
            "wo_a_dtype_at_install": native_dtype,
            "wo_a_shadow_dtype": str(shadow.dtype) if shadow is not None else None,
            "wo_a_shadow_shape": list(shadow.shape) if shadow is not None else None,
            "wo_a_shadow_layers": int(
                sum(
                    1
                    for layer in memory_config.layers
                    if hasattr(self.model.layers[layer].self_attn, "memt_wo_a_bf16")
                )
            ),
            "wo_a_fp8": bool(getattr(self, "wo_a_fp8", False)),
            "use_npu_arch35_mxfp8_wo_a": bool(
                getattr(self, "use_npu_arch35_mxfp8_wo_a", False)
            ),
            "quant_config": (
                self.quant_config.get_name()
                if getattr(self, "quant_config", None) is not None
                else None
            ),
            "runtime": type(installation.runtime).__name__,
            "pool_bytes": int(installation.runtime.pool.nbytes),
            "max_sessions": max_sessions,
            "max_commits": max_commits,
            "auto_session": bool(auto_session),
            "device": str(getattr(first_attn.wo_a.weight, "device", None)),
        }
        _log(
            "INSTALLED memory tensors=%d layers=%d wo_a_dtype=%s shadow=%s(%d layers, %s) "
            "use_npu_arch35_mxfp8_wo_a=%s quant_config=%s runtime=%s pool_bytes=%d "
            "device=%s",
            installation.loaded_tensors,
            len(memory_config.layers),
            native_dtype,
            info["wo_a_shadow_dtype"],
            info["wo_a_shadow_layers"],
            info["wo_a_shadow_shape"],
            info["use_npu_arch35_mxfp8_wo_a"],
            info["quant_config"],
            info["runtime"],
            info["pool_bytes"],
            info["device"],
        )
        evidence.emit("install", **info)


EntryClass = DeepseekV4ForCausalLM
