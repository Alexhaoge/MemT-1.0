"""Verification-only JSONL evidence for route-C memory reads and injection.

The route-C wrapper mounts the plugin's BF16 memory blocks on SGLang's native
DeepSeek-V4 model.  When ``MEMT_ROUTE_C_EVIDENCE=1`` is set, this module writes
one JSON object per event (model installation, memory plan, per-layer read and
the residual actually added in front of ``wo_b``) so an A5 run can be audited
from the container log alone.  It is deliberately outside the serving hot path:
disabled by default, all tensor reductions are scalar ``item()`` synchronisations
and therefore only appropriate for smoke/verification runs.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import torch

_LOCK = threading.Lock()


def _rank_tag() -> str:
    """Stable per-rank suffix for the evidence file (never raises)."""
    try:
        from sglang.srt.distributed.parallel_state import get_world_group

        return f"r{get_world_group().rank_in_group}"
    except Exception:
        return f"pid{os.getpid()}"


def evidence_enabled(environment=None) -> bool:
    environment = os.environ if environment is None else environment
    return environment.get("MEMT_ROUTE_C_EVIDENCE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


class Evidence:
    """Append-only JSONL writer.  Use ``Evidence.from_env()``."""

    def __init__(self, path=None, *, enabled=True, extra=None):
        self.enabled = bool(enabled)
        self.path = None
        self._extra = dict(extra or {})
        if self.enabled:
            if path is None:
                directory = os.environ.get("MEMT_ROUTE_C_EVIDENCE_DIR", "").strip()
                if directory:
                    Path(directory).mkdir(parents=True, exist_ok=True)
                    path = str(Path(directory) / f"route_c_{_rank_tag()}.jsonl")
                else:
                    path = str(
                        Path(os.environ.get("MEMT_ROUTE_C_EVIDENCE_FILE", "/tmp"))
                        / f"route_c_{_rank_tag()}.jsonl"
                    )
            self.path = str(path)
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self._extra.setdefault("rank", _rank_tag())
            self._extra.setdefault("pid", os.getpid())

    @classmethod
    def from_env(cls, **kwargs):
        return cls(enabled=evidence_enabled(), **kwargs)

    def emit(self, event, **fields):
        if not self.enabled:
            return
        record = {"ts": round(time.time(), 3), "event": event, **self._extra, **fields}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with _LOCK:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        return record

    # -- convenience helpers -------------------------------------------------
    def tensor_stats(self, tensor):
        """Cheap scalar stats used by the evidence hooks."""
        if tensor is None or not hasattr(tensor, "numel") or tensor.numel() == 0:
            return {"numel": 0, "absmax": 0.0, "absmean": 0.0}
        value = tensor.detach().float()
        return {
            "numel": int(value.numel()),
            "absmax": float(value.abs().max().item()),
            "absmean": float(value.abs().mean().item()),
            "finite": bool(torch_isfinite(value)),
        }


def torch_isfinite(tensor) -> bool:
    try:
        return bool(torch.isfinite(tensor).all().item())
    except Exception:
        return True


def attach_injection_observers(model, installation, evidence):
    """Attach verification observers around the route-C injection points.

    * every memory layer's ``self_attn`` call is counted;
    * ``wo_b`` is observed *before* the plugin's injection pre-hook (prepended)
      and *after* it (appended), so ``delta = injected - input`` measures the
      memory residual that actually reached the native output projection;
    * per-layer memory reads are recorded by ``AutoSessionRuntime.run_layer``.

    The plugin hooks are untouched; observers only read tensors.
    """
    if evidence is None or not evidence.enabled:
        return
    for layer in sorted(installation.blocks):
        attn = model.model.layers[layer].self_attn
        state = {}

        def _capture_input(module, args, layer=layer, state=state):
            if args and hasattr(args[0], "detach"):
                state["pre"] = args[0].detach()

        def _capture_injected(module, args, layer=layer, state=state):
            pre = state.pop("pre", None)
            if pre is None or not args or not hasattr(args[0], "detach"):
                evidence.emit("inject", layer=int(layer), error="missing_input")
                return
            post = args[0].detach()
            delta = post.float() - pre.float()
            evidence.emit(
                "inject",
                layer=int(layer),
                shape=list(post.shape),
                dtype=str(post.dtype),
                input_absmax=float(pre.float().abs().max().item())
                if pre.numel()
                else 0.0,
                injected_absmax=float(post.float().abs().max().item())
                if post.numel()
                else 0.0,
                delta_absmax=float(delta.abs().max().item()) if delta.numel() else 0.0,
                delta_absmean=float(delta.abs().mean().item())
                if delta.numel()
                else 0.0,
                delta_nonzero=int((delta != 0).sum().item()) if delta.numel() else 0,
                delta_finite=bool(torch.isfinite(delta).all().item())
                if delta.numel()
                else True,
            )

        def _capture_attn(module, args, kwargs, layer=layer):
            x = kwargs.get("x") if kwargs else None
            if x is None and args:
                x = args[0]
            evidence.emit(
                "attn",
                layer=int(layer),
                rows=int(x.shape[0])
                if hasattr(x, "shape") and len(getattr(x, "shape", ())) > 0
                else None,
                dtype=str(getattr(x, "dtype", None)),
            )

        # pre-injection observer first, post-injection observer last
        attn.wo_b.register_forward_pre_hook(_capture_input, prepend=True)
        attn.wo_b.register_forward_pre_hook(_capture_injected)
        attn.register_forward_pre_hook(_capture_attn, with_kwargs=True, prepend=True)
