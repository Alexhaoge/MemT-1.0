"""Verification-only auto session control for route-C native serving.

Route C mounts MemT's BF16 memory blocks on a stock SGLang ``DeepseekV4ForCausalLM``.
The plugin's production control plane (tokenizer/scheduler hooks, HTTP
``/memt/control``) targets the pinned MemT SGLang fork and is intentionally NOT
installed here.  For the first A5 smoke we still need at least one real request
to enter ``MemoryRuntime`` with a prepared session/rid so a commit can write a
non-zero state and a later query can read it back.

``AutoSessionRuntime`` implements that minimal, self-contained control path on
the worker side:

* a ``memt|<session>|<op>|<nonce>`` rid in ``forward_batch.rids`` lazily creates
  its session in the local FP32 ``StatePool`` (per rank);
* ``commit:<n>`` opens a private candidate transaction, runs the real
  ``MemoryRuntime`` commit (which writes the candidate state through the real
  memory update kernels) and publishes it as soon as the forward succeeds;
* ``query`` reads the published snapshot; its prepared record stays active
  across the request's decode steps and is retired when the request no longer
  appears in a later batch for the same session.

This is NOT the plugin's lease/transaction protocol: commits are single-shot and
auto-published, there is no HTTP control endpoint, no snapshot export and no
cross-rank state.  It exists to make a single-rank (``routed_dp_rank=0``)
commit -> query verification possible on the native SGLang server and is gated
by ``MEMT_ROUTE_C_AUTO_SESSION`` at the wrapper level.
"""

from __future__ import annotations

import logging

import torch

from memt_sglang.protocol import MemoryRequest, SessionError, is_memt_rid
from memt_sglang.runtime.executor import MemoryRuntime

logger = logging.getLogger("memt.route_c")


def _mode_name(mode):
    return getattr(mode, "name", None) or str(mode)


def _tensor_stats(tensor):
    if tensor is None or not hasattr(tensor, "numel") or tensor.numel() == 0:
        return {"numel": 0, "absmax": 0.0, "absmean": 0.0}
    value = tensor.detach().float()
    return {
        "numel": int(value.numel()),
        "absmax": float(value.abs().max().item()),
        "absmean": float(value.abs().mean().item()),
        "finite": bool(torch.isfinite(value).all().item()),
    }


class AutoSessionRuntime(MemoryRuntime):
    """``MemoryRuntime`` plus lazy single-shot session/transaction control."""

    def __init__(self, pool, *, evidence=None):
        super().__init__(pool)
        self.evidence = evidence
        # session -> (transaction id, commit rid)
        self._transactions: dict[str, tuple[str, str]] = {}
        self._stats_cache = None

    # -- control -------------------------------------------------------------
    def _fence_stale(self, session, current_rids):
        ws = self.worker_sessions
        for key in list(ws.requests):
            if ws.requests[key].request.session == session and key not in current_rids:
                ws.fence(session, key)

    def _prepare_auto(self, forward_batch):
        ws = self.worker_sessions
        rids = [rid for rid in (forward_batch.rids or []) if isinstance(rid, str)]
        current = set(rids)
        for rid in rids:
            if not is_memt_rid(rid):
                continue
            request = MemoryRequest.from_rid(rid)
            session = request.session
            self._fence_stale(session, current)
            if session not in self.pool.sessions:
                ws.create(session)
            existing = ws.requests.get(rid)
            if existing is not None and not existing.complete:
                # Already prepared by an earlier step (decode) of this request.
                continue
            if request.operation == "commit":
                entry = self._transactions.get(session)
                if entry is not None and entry[1] != rid:
                    if entry[1] in current:
                        # Two distinct commits of one session in a single step are
                        # rejected by the planner ("independent sessions").
                        raise SessionError(
                            "A step must contain independent MemT sessions"
                        )
                    ws.fence(session)
                    ws.abort(session, entry[0])
                    self._transactions.pop(session, None)
                    entry = None
                if session in ws.transactions and entry is None:
                    stale = ws.transactions[session].id
                    ws.fence(session)
                    ws.abort(session, stale)
                if entry is None:
                    txid = f"rctx-{request.nonce}"
                    ws.begin(session, txid)
                    entry = (txid, rid)
                    self._transactions[session] = entry
                ws.prepare(rid, entry[0])
            else:
                if session in ws.transactions:
                    raise SessionError(
                        "query while a route-C verification transaction is open"
                    )
                ws.prepare(rid)

    # -- lifecycle -----------------------------------------------------------
    def begin(self, forward_batch):
        self._prepare_auto(forward_batch)
        plan = super().begin(forward_batch)
        if self.evidence is not None and self.evidence.enabled:
            self.evidence.emit(
                "plan",
                mode=_mode_name(forward_batch.forward_mode),
                rids=list(forward_batch.rids or []),
                token_count=int(plan.token_count),
                samples=[
                    {
                        "rid": sample.request.rid,
                        "session": sample.request.session,
                        "operation": sample.request.operation,
                        "start": int(sample.start),
                        "stop": int(sample.stop),
                        "decode": bool(sample.decode),
                    }
                    for sample in plan.samples
                ],
                pool_sessions=dict(self.pool.sessions),
                free_slots=int(self.pool.free_slots),
            )
        return plan

    @torch.no_grad()
    def run_layer(self, layer, hidden, output, compute):
        result = super().run_layer(layer, hidden, output, compute)
        if self.evidence is not None and self.evidence.enabled:
            stats = _tensor_stats(result)
            stats["layer"] = int(layer)
            self.evidence.emit("mem_read", **stats)
        return result

    def finish(self, success):
        plan = self.plan
        if plan is None:
            return super().finish(success)
        ws = self.worker_sessions
        completed = False
        try:
            super().finish(success)
            completed = True
        finally:
            if completed and success:
                for sample in plan.samples:
                    session = sample.request.session
                    if sample.request.operation != "commit":
                        continue
                    entry = self._transactions.pop(session, None)
                    if entry is None:
                        continue
                    transaction, _rid = entry
                    # The request record is complete after MemoryRuntime.finish()'s
                    # advance(); retire it before publishing the candidate slot.
                    ws.fence(session)
                    ws.publish(session, transaction)
                    logger.info(
                        "route-C auto-published commit session=%s transaction=%s",
                        session,
                        transaction,
                    )
            elif self._transactions:
                for session, (transaction, _rid) in list(self._transactions.items()):
                    self._transactions.pop(session, None)
                    try:
                        ws.fence(session)
                        ws.abort(session, transaction)
                    except Exception:  # pragma: no cover - best effort cleanup
                        logger.exception(
                            "route-C auto-abort failed session=%s transaction=%s",
                            session,
                            transaction,
                        )
        if self.evidence is not None and self.evidence.enabled:
            states = {}
            for session, slot in self.pool.sessions.items():
                per_layer = {}
                for layer in sorted(self.pool.storage):
                    per_layer[str(layer)] = float(
                        self.pool.storage[layer][slot].detach().float().abs().max().item()
                    )
                states[session] = {
                    "slot": int(slot),
                    "absmax": per_layer,
                    "nonzero_layers": sum(1 for v in per_layer.values() if v > 0.0),
                }
            self.evidence.emit(
                "step_end",
                success=bool(success),
                sessions=states,
                open_transactions=sorted(self._transactions),
            )
