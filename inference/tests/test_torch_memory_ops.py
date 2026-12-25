"""CPU correctness tests for the device-neutral DeepSeek-Flash memory writer.

Run with:
    python -m pytest inference/tests/test_torch_memory_ops.py -q

The tests exercise the device-neutral torch fallback of the memory writer
against independent dense formulations.  They do not require Triton,
torch_npu, CUDA or model weights.
"""

from __future__ import annotations

import pathlib
import sys
import unittest

import torch

INFERENCE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

RCP_LN2 = 1.4426950216


def _dense_inverse(k: torch.Tensor, g: torch.Tensor, b: torch.Tensor | None = None):
    """Dense (I + tril(L,-1))^{-1}; k,g,b are [T,H,K]."""
    length, heads, _ = k.shape
    kf = k.float()
    gf = g.float()
    bf = None if b is None else b.float()
    out = torch.zeros(heads, length, length, dtype=torch.float32)
    for h in range(heads):
        for i in range(length):
            for j in range(i):
                decay = torch.exp2(gf[i, h] - gf[j, h])
                value = ((kf[i, h] * kf[j, h]) * decay).sum()
                if bf is not None:
                    value = value * bf[i, h].sum() / bf[i, h].numel()
                out[h, i, j] = value
    eye = torch.eye(length, dtype=torch.float32).expand_as(out)
    return torch.linalg.inv(eye + out)


def _dense_writer(k, v, g, b, write, plan):
    tokens, heads, dim = k.shape[1], k.shape[2], k.shape[3]
    ww = torch.empty_like(k)
    uu = torch.empty_like(v)
    kg = torch.empty_like(k)
    for tok0, clen in zip(plan.chunk_tok0.tolist(), plan.chunk_len.tolist()):
        tok0, clen = int(tok0), int(clen)
        t0, t1 = tok0, tok0 + clen
        kc, vc = k[0, t0:t1], v[0, t0:t1]
        gc = g[0, t0:t1].float()
        bc = None if b is None else b[0, t0:t1]
        inverse = _dense_inverse(kc, gc, bc).to(k.dtype)
        value = (vc * write[0, t0:t1]).to(v.dtype)
        u = torch.matmul(inverse.float(), value.float().permute(1, 0, 2))
        key = (kc.float() * torch.exp2(gc)).to(k.dtype)
        w = torch.matmul(inverse.float(), key.float().permute(1, 0, 2))
        g_last = gc[clen - 1]
        tail = (kc.float() * torch.exp2(g_last[None, :, :] - gc)).to(k.dtype)
        ww[0, t0:t1] = w.to(k.dtype).permute(1, 0, 2)
        uu[0, t0:t1] = u.to(v.dtype).permute(1, 0, 2)
        kg[0, t0:t1] = tail
    return ww, uu, kg


class ReferenceOpsTests(unittest.TestCase):
    def test_chunk_local_cumsum_matches_naive(self):
        from memt_sglang.models.deepseek.ops.packed import packed_plan
        from memt_sglang.models.deepseek.ops.reference import (
            chunk_local_cumsum_reference,
        )

        torch.manual_seed(0)
        lengths = [50, 150, 3]
        total = sum(lengths)
        g = torch.randn(1, total, 2, 4)
        plan = packed_plan(lengths, torch.device("cpu"), chunk_tokens=64)
        got = chunk_local_cumsum_reference(
            g,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=plan.event_slice,
            chunk_indices=plan.chunk_indices,
        )
        expected = torch.zeros_like(g, dtype=torch.float32)
        offset = 0
        for length in lengths:
            for start in range(offset, offset + length, 64):
                end = min(start + 64, offset + length)
                expected[0, start:end] = (
                    g[0, start:end].cumsum(0) * RCP_LN2
                )
            offset += length
        self.assertEqual(got.dtype, torch.float32)
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-5)

    def test_intra_wy_matches_dense_formulation(self):
        from memt_sglang.models.deepseek.ops.layout import single_commit_plan
        from memt_sglang.models.deepseek.ops.reference import (
            RCP_LN2,
            chunk_local_cumsum_reference,
            write_only_intra_reference,
        )

        torch.manual_seed(1)
        length, heads, dim, value_dim = 37, 2, 8, 6
        raw_k = torch.randn(1, length, heads, dim)
        k = (raw_k / raw_k.norm(dim=-1, keepdim=True)).to(torch.bfloat16)
        v = torch.randn(1, length, heads, value_dim).to(torch.bfloat16)
        write = torch.rand(1, length, heads, value_dim).to(torch.bfloat16)
        log_decay = -torch.rand(1, length, heads, dim) * 0.05
        plan = single_commit_plan(length, 64, torch.device("cpu"), chunk_tokens=64)
        g = chunk_local_cumsum_reference(
            log_decay,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=plan.event_slice,
            chunk_indices=plan.chunk_indices,
        )
        ww, uu, kg = write_only_intra_reference(k, v, g, None, write, plan)
        exp_ww, exp_uu, exp_kg = _dense_writer(k, v, g, None, write, plan)
        for got, expected, name in (
            (ww, exp_ww, "write"),
            (uu, exp_uu, "value"),
            (kg, exp_kg, "scaled_key"),
        ):
            self.assertEqual(got.dtype, torch.bfloat16, name)
            torch.testing.assert_close(
                got.float(), expected.float(), rtol=0.03, atol=0.02, msg=name
            )

    def test_state_scan_matches_dense_update(self):
        from memt_sglang.models.deepseek.ops.packed import packed_plan
        from memt_sglang.models.deepseek.ops.reference import (
            RCP_LN2,
            chunk_local_cumsum_reference,
            memt_gdn2_fwd_h_reference,
            write_only_intra_reference,
        )

        torch.manual_seed(2)
        lengths, heads, dim, value_dim = [37, 100, 5], 2, 8, 6
        total = sum(lengths)
        raw_k = torch.randn(1, total, heads, dim)
        k = (raw_k / raw_k.norm(dim=-1, keepdim=True)).to(torch.bfloat16) * 0.5
        v = torch.randn(1, total, heads, value_dim).to(torch.bfloat16) * 0.2
        write = torch.rand(1, total, heads, value_dim).to(torch.bfloat16)
        log_decay = -torch.rand(1, total, heads, dim) * 0.1
        plan = packed_plan(lengths, torch.device("cpu"), chunk_tokens=64)
        g = chunk_local_cumsum_reference(
            log_decay,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=plan.event_slice,
            chunk_indices=plan.chunk_indices,
        )
        ww, uu, kg = write_only_intra_reference(k, v, g, None, write, plan)
        initial = torch.randn(len(lengths), heads, dim, value_dim) * 0.1
        snaps, final = memt_gdn2_fwd_h_reference(
            kg=kg,
            w_wy=ww,
            u_wy=uu,
            gk=g,
            plan=plan,
            initial_state=initial,
            output_final_state=True,
        )
        self.assertEqual(final.dtype, torch.float32)
        self.assertEqual(tuple(final.shape), tuple(initial.shape))
        # Independent per-sample dense recomputation of S' = D S + kg^T (u - w S).
        offset = 0
        for sample, length in enumerate(lengths):
            state = initial[sample].clone()
            for t0 in range(0, length, 64):
                clen = min(64, length - t0)
                sl = slice(offset + t0, offset + t0 + clen)
                w = ww[0, sl].float().permute(1, 0, 2)
                u = uu[0, sl].float().permute(1, 0, 2)
                key = kg[0, sl].float().permute(1, 2, 0)
                v_new = (u - torch.matmul(w, state.to(torch.bfloat16).float())).to(
                    torch.bfloat16
                ).float()
                g_last = g[0, offset + t0 + clen - 1]
                state = (
                    state * torch.exp2(g_last)[:, :, None]
                    + torch.matmul(key, v_new)
                )
            offset += length
            torch.testing.assert_close(
                final[sample], state, rtol=0, atol=1e-4, msg=f"sample {sample}"
            )
        # Snapshots store the state at each sample's block start.
        self.assertGreaterEqual(snaps.shape[0], len(lengths))

    def test_memory_block_packed_cpu(self):
        from memt_sglang.models.deepseek.config import DeepSeekMemoryConfig
        from memt_sglang.models.deepseek.layer import DeepSeekMemoryBlock

        torch.manual_seed(3)
        config = DeepSeekMemoryConfig(
            hidden_size=64,
            num_heads=2,
            head_dim=16,
            q_rank=16,
            kv_rank=8,
            kv_groups=2,
            gate_rank=8,
            norm_eps=1e-6,
            output_softcap=2.0,
            chunk_tokens=64,
            layers=(0,),
        )
        block = DeepSeekMemoryBlock(config, device=torch.device("cpu"), dtype=torch.bfloat16)
        block.eval()
        lengths = [5, 9]
        hidden = torch.randn(sum(lengths), config.hidden_size).to(torch.bfloat16)
        states = torch.zeros(
            len(lengths), config.num_heads, config.head_dim, config.head_dim
        )
        with torch.no_grad():
            read, final = block.packed(
                hidden,
                states,
                lengths=lengths,
                commit=False,
                write_states=states,
            )
            self.assertIsNone(final)
            self.assertEqual(read.dtype, torch.bfloat16)
            self.assertEqual(tuple(read.shape), (sum(lengths), config.num_heads * config.head_dim))
            residual, final_commit = block.packed(
                hidden,
                states,
                lengths=lengths,
                commit=True,
                write_states=states.clone(),
            )
            self.assertEqual(residual.dtype, torch.bfloat16)
            self.assertEqual(tuple(final_commit.shape), tuple(states.shape))
            self.assertEqual(final_commit.dtype, torch.float32)
            self.assertTrue(torch.isfinite(final_commit).all())
            # Query with the committed state must be deterministic and use the pool.
            pool = torch.zeros(4, config.num_heads, config.head_dim, config.head_dim)
            pool[2] = final_commit[0]
            queried, query_final = block.packed_query_slots(
                hidden[:5].contiguous(),
                pool,
                torch.tensor([2]),
                lengths=[5],
            )
            self.assertIsNone(query_final)
            expected, _ = block.packed(
                hidden[:5].contiguous(),
                final_commit[:1],
                lengths=[5],
                commit=False,
                write_states=final_commit[:1],
            )
            torch.testing.assert_close(queried, expected, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
