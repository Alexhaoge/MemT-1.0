"""Device-neutral PyTorch reference for the DeepSeek-Flash memory writer.

The released Flash implementation relies on three CUDA-only Triton kernels:
``write_only_intra`` (WY representation of the token-level stable GDN-2
update), ``memt_gdn2_fwd_h`` (scan of the write tiles into FP32 memory
snapshots) and ``chunk_local_cumsum`` (chunk-local log-decay prefix sums).
This module implements the same algebra with plain PyTorch tensor operations
so eager inference can run on Ascend NPU (and in CPU unit tests) without
compiling CUDA Triton kernels.

Precision notes, matching the Triton kernels:

* the WY inverse, write transform ``w`` and value transform ``u`` are stored
  back in the activation dtype (BF16 for the published checkpoint);
* the state scan accumulates in FP32, but rounds the state to the activation
  dtype before the ``w @ S`` product and rounds ``v_new`` before the rank-one
  state update, exactly like the two ``tl.dot`` calls in ``_fwd_h_kernel``;
* chunk-local cumulative decay is computed in FP32 and scaled by ``1/ln(2)``
  so the kernels can use ``exp2``.
"""

from __future__ import annotations

import torch

# Approximate 1/ln(2), identical to memt_sglang._vendor.fla.ops.utils.constant.
# Kept local so importing this module does not import the Triton-backed vendor
# package on machines without Triton.
RCP_LN2 = 1.4426950216


def _int_list(tensor):
    return [int(value) for value in tensor.detach().to("cpu").tolist()]


def chunk_local_cumsum_reference(
    g: torch.Tensor,
    *,
    chunk_size: int,
    scale: float,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
) -> torch.Tensor:
    """FP32 chunk-local inclusive prefix sum of ``g`` along tokens.

    Equivalent to ``memt_sglang._vendor.fla.ops.utils.cumsum.chunk_local_cumsum``
    with ``cu_seqlens`` and explicit ``chunk_indices`` for a 4-D tensor
    ``[1, T, H, D]``: each (event, chunk) segment restarts the prefix sum and
    multiplies it by ``scale``.  Tokens not covered by a chunk stay zero.
    """
    if g.ndim != 4 or g.shape[0] != 1:
        raise ValueError(f"Expected g of shape [1, T, H, D], got {tuple(g.shape)}")
    out = torch.zeros(g.shape, dtype=torch.float32, device=g.device)
    g32 = g.float()
    cu = _int_list(cu_seqlens)
    for event, chunk in chunk_indices.detach().to("cpu").tolist():
        start, end = cu[int(event)], cu[int(event) + 1]
        t0 = start + int(chunk) * chunk_size
        t1 = min(t0 + chunk_size, end)
        if t0 >= t1:
            continue
        out[0, t0:t1] = g32[0, t0:t1].cumsum(dim=0) * scale
    return out


def _solve_unit_lower(M: torch.Tensor) -> torch.Tensor:
    """Invert a unit lower-triangular [H, T, T] matrix in FP32.

    ``torch.linalg.solve_triangular`` is the fast path.  The forward
    substitution fallback is used where that op is unavailable (some NPU
    CANN/torch_npu combinations) and keeps the same math.
    """
    try:
        # The batched RHS must be contiguous: an expanded stride-0 identity is
        # misread by some LAPACK/OneDNN solve_triangular paths.
        eye = (
            torch.eye(M.shape[-1], dtype=torch.float32, device=M.device)
            .expand_as(M)
            .contiguous()
        )
        return torch.linalg.solve_triangular(
            M, eye, upper=False, unitriangular=True
        )
    except (RuntimeError, NotImplementedError):
        pass
    heads, length, _ = M.shape
    A = torch.zeros_like(M)
    A[:, 0, 0] = 1.0
    for i in range(1, length):
        # A[i, :] = e_i - sum_{j < i} L[i, j] * A[j, :]
        row = torch.matmul(M[:, i : i + 1, :i], A[:, :i, :])
        A[:, i : i + 1, :] = -row
        A[:, i, i] += 1.0
    return A


def _intra_inverse(
    k: torch.Tensor, g: torch.Tensor, b: torch.Tensor | None
) -> torch.Tensor:
    """Return ``(I + tril(Akk, -1))^{-1}`` in FP32 for one chunk.

    ``k``/``g``/``b`` are [T, H, K] tensors for one WY tile.  The block-wise
    factorisation mirrors the two Triton kernels: diagonal 16-token sub-blocks
    use the direct causal score, off-diagonal blocks use the first token of the
    row block as the decay reference so every ``exp2`` argument is non-positive.
    """
    length, heads, dim = k.shape
    block = 16
    kf = k.float()
    gf = g.float()
    bf = None if b is None else b.float()
    lower = torch.zeros(heads, length, length, dtype=torch.float32, device=k.device)
    for i0 in range(0, length, block):
        i1 = min(i0 + block, length)
        ki = kf[i0:i1].permute(1, 0, 2)  # [H, li, K]
        gi = gf[i0:i1].permute(1, 0, 2)
        if bf is not None:
            ki = ki * bf[i0:i1].permute(1, 0, 2)
        li = i1 - i0
        tril = torch.ones(li, li, dtype=torch.bool, device=k.device).tril(-1)
        for h in range(heads):
            diff = gi[h][:, None, :] - gi[h][None, :, :]
            diff = diff.masked_fill(~tril[:, :, None], 0.0)
            prod = ki[h][:, None, :] * ki[h][None, :, :] * torch.exp2(diff)
            prod = prod.masked_fill(~tril[:, :, None], 0.0)
            lower[h, i0:i1, i0:i1] = prod.sum(-1)
        g_ref = gf[i0]  # [H, K], first token of the row block
        row_factor = torch.exp2(gi - g_ref[:, None, :])  # [H, li, K], <= 1
        row_base = ki * row_factor
        for j0 in range(0, i0, block):
            j1 = j0 + block
            kj = kf[j0:j1].permute(1, 0, 2)
            gj = gf[j0:j1].permute(1, 0, 2)
            col_factor = torch.exp2(g_ref[:, None, :] - gj)  # [H, lj, K], <= 1
            col_base = kj * col_factor
            lower[:, i0:i1, j0:j1] = torch.einsum("hik,hjk->hij", row_base, col_base)
    identity = torch.eye(length, dtype=torch.float32, device=k.device).expand_as(lower)
    inverse = _solve_unit_lower(identity + lower)
    return inverse


def write_only_intra_reference(k, v, g, b, w_gate, plan):
    """Torch equivalent of ``_triton.intra.write_only_intra``.

    Inputs are ``[1, T, H, D]`` (``g`` is FP32 chunk-local log2 decay) and
    ``plan`` is a :class:`...ops.layout.ChunkPlan`.  Returns
    ``(write_transform, value_transform, scaled_key)`` in the activation dtype.
    """
    tokens, heads, dim = k.shape[1], k.shape[2], k.shape[3]
    write_transform = torch.empty_like(k)
    value_transform = torch.empty_like(v)
    scaled_key = torch.empty_like(k)
    tok0s = _int_list(plan.chunk_tok0)
    lengths = _int_list(plan.chunk_len)
    for tok0, clen in zip(tok0s, lengths):
        t0, t1 = tok0, tok0 + clen
        kc = k[0, t0:t1]
        vc = v[0, t0:t1]
        gc = g[0, t0:t1].float()
        bc = None if b is None else b[0, t0:t1]
        inverse = _intra_inverse(kc, gc, bc)  # FP32 [H, T, T]
        inverse_act = inverse.to(k.dtype)
        k_float = kc.float()
        # u = A @ (v * write_gate), stored in activation dtype.
        value = (vc * w_gate[0, t0:t1]) if w_gate is not None else vc
        value = value.to(v.dtype)
        u = torch.matmul(inverse_act.float(), value.float().permute(1, 0, 2))
        # w = A @ (k * exp2(g)), stored in activation dtype.
        key = (k_float * torch.exp2(gc)).to(k.dtype)
        w = torch.matmul(inverse_act.float(), key.float().permute(1, 0, 2))
        # scaled_key = k * exp2(g_last - g), used for the state update.
        g_last = gc[clen - 1]  # [H, K]
        kg = (k_float * torch.exp2(g_last[None, :, :] - gc)).to(k.dtype)
        write_transform[0, t0:t1] = w.to(k.dtype).permute(1, 0, 2)
        value_transform[0, t0:t1] = u.to(v.dtype).permute(1, 0, 2)
        scaled_key[0, t0:t1] = kg
    return write_transform, value_transform, scaled_key


def memt_gdn2_fwd_h_reference(
    kg,
    w_wy,
    u_wy,
    gk,
    plan,
    initial_state=None,
    output_final_state: bool = True,
    return_snapshots: bool = True,
):
    """Torch equivalent of ``_triton.state.memt_gdn2_fwd_h``.

    Scans per-sample WY write tiles into FP32 snapshots/final states.  The
    state update is ``S <- Diag(exp2(g_last)) S + kg^T v_new`` with
    ``v_new = u - w @ S``; both matrix products round their operands to the
    activation dtype and accumulate in FP32, as in the Triton kernel.
    """
    _, _, heads, key_dim = kg.shape
    value_dim = u_wy.shape[-1]
    num_samples = plan.num_sample
    num_blocks = plan.num_block
    if initial_state is not None:
        state = initial_state.to(torch.float32).clone()
        if state.shape != (num_samples, heads, key_dim, value_dim):
            raise ValueError(
                "initial_state must have shape "
                f"{(num_samples, heads, key_dim, value_dim)}, got {tuple(state.shape)}"
            )
    else:
        state = torch.zeros(
            num_samples,
            heads,
            key_dim,
            value_dim,
            dtype=torch.float32,
            device=kg.device,
        )
    snapshots = (
        torch.zeros(
            num_blocks,
            heads,
            key_dim,
            value_dim,
            dtype=torch.float32,
            device=kg.device,
        )
        if return_snapshots
        else None
    )
    sample_offsets = _int_list(plan.sample_chunk_offsets)
    tok0s = _int_list(plan.chunk_tok0)
    lengths = _int_list(plan.chunk_len)
    block_ids = _int_list(plan.chunk_block_ids)
    block_starts = [bool(value) for value in plan.chunk_is_block_start.detach().to("cpu").tolist()]
    commits = [bool(value) for value in plan.chunk_commits.detach().to("cpu").tolist()]
    for sample in range(num_samples):
        current = state[sample]
        for chunk in range(sample_offsets[sample], sample_offsets[sample + 1]):
            t0 = tok0s[chunk]
            clen = lengths[chunk]
            if snapshots is not None and block_starts[chunk]:
                snapshots[block_ids[chunk]] = current
            if not commits[chunk]:
                continue
            w = w_wy[0, t0 : t0 + clen].float().permute(1, 0, 2)  # [H, T, K]
            u = u_wy[0, t0 : t0 + clen].float().permute(1, 0, 2)  # [H, T, V]
            state_act = current.to(w_wy.dtype).float()  # [H, K, V]
            prediction = torch.matmul(w, state_act)  # [H, T, V], FP32 accum
            v_new = (u - prediction).to(kg.dtype).float()
            k = kg[0, t0 : t0 + clen].float().permute(1, 2, 0)  # [H, K, T]
            update = torch.matmul(k, v_new)  # [H, K, V], FP32 accum
            g_last = gk[0, t0 + clen - 1].float()  # [H, K]
            current = current * torch.exp2(g_last)[:, :, None] + update
        state[sample] = current
    final_state = state if output_final_state else None
    return snapshots, final_state


def token_memory_packed_reference(
    q, k, v, log_decay, write, read_states, write_states, *, lengths, scale, chunk_tokens
):
    """Device-neutral equivalent of ``ops.packed.token_memory_packed``."""
    from memt_sglang.models.deepseek.ops.packed import packed_plan
    from memt_sglang.models.deepseek.ops.read import snapshot_read

    plan = packed_plan(lengths, q.device, chunk_tokens=chunk_tokens)
    k, v, log_decay, write = [tensor.contiguous() for tensor in (k, v, log_decay, write)]
    cumulative_decay = chunk_local_cumsum_reference(
        log_decay,
        chunk_size=plan.wy_tile_tokens,
        scale=RCP_LN2,
        cu_seqlens=plan.event_slice,
        chunk_indices=plan.chunk_indices,
    )
    write_transform, value_transform, scaled_key = write_only_intra_reference(
        k, v, cumulative_decay, None, write, plan
    )
    _, final = memt_gdn2_fwd_h_reference(
        kg=scaled_key,
        w_wy=write_transform,
        u_wy=value_transform,
        gk=cumulative_decay,
        plan=plan,
        initial_state=write_states.contiguous(),
        output_final_state=True,
        return_snapshots=False,
    )
    read = snapshot_read(q, read_states, lengths, scale, bf16_accumulator_output=True)
    return read, final
