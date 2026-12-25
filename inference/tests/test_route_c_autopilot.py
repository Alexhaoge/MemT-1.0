"""CPU tests for the route-C verification path: wo_a shadow + auto-session runtime (self-contained).

Uses the same tiny duck-typed native model as ``test_route_c_hook.py`` but the
model forward calls ``self_attn(x=..., positions=..., forward_batch=...)`` with
a keyword ``x`` (the call shape of SGLang's NPU/non-CUDA decoder layers), and
passes real ForwardBatch-like batches with MemT rids so ``StepPlan`` produces
samples.  Exercises:

* FP8-block ``wo_a`` -> BF16 shadow capture used when the native backbone keeps a
  quantized ``wo_a`` (C-a / A5 MXFP8 path);
* ``AutoSessionRuntime`` lazy session create / commit transaction / publish /
  query read lifecycle, including a decode step and stale-query retirement;
* JSONL evidence: zero-state query read == 0, post-commit query read > 0 and a
  non-zero residual delta in front of ``wo_b``.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import torch
from torch import nn

INFERENCE = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE) not in sys.path:
    sys.path.insert(0, str(INFERENCE))

from memt_sglang.models.deepseek.config import parse_native_memory_config
from memt_sglang.route_c.adapter import build_memory_blocks, install_native_memory
from memt_sglang.route_c.autopilot import AutoSessionRuntime
from memt_sglang.route_c.evidence import Evidence, attach_injection_observers
from memt_sglang.route_c.wo_a import WoACapture, dequant_fp8_block as _dequant_fp8_block

SMALL_MEMT = json.loads('{"chunk_tokens":2048,"gate_latent_norm":false,"gate_rank":512,"gdn_version":"stable_gdn2","head_dim":512,"kv_groups":8,"kv_rank":512,"layers":[4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42],"memory_head_mode":"mha","memory_read_scale":"k_inv_sqrt","memory_update_mode":"token","memory_use_short_conv":false,"norm_eps":1e-06,"num_kv_heads":64,"num_memory_heads":64,"output_gate_bias":true,"output_gate_softcap_enabled":true,"output_gate_softcap_limit":2.0,"output_gate_type":"silu","projection":"grouped_kv_low_rank","q_rank":1024,"stable_gdn2_sqrt_erase_gate":true,"tail_policy":"commit"}')


def small_config():
    memt = json.loads(json.dumps(SMALL_MEMT))
    memt.update(
        num_memory_heads=2,
        num_kv_heads=2,
        head_dim=16,
        q_rank=16,
        kv_rank=8,
        kv_groups=2,
        gate_rank=8,
        chunk_tokens=64,
        layers=[0, 1],
    )
    return {"hidden_size": 64, "num_attention_heads": 2, "memt": memt}


def memory_state(memory_config, seed=7):
    torch.manual_seed(seed)
    blocks = build_memory_blocks(memory_config, device=torch.device("cpu"))
    state = {}
    for layer, block in blocks.items():
        for name, tensor in block.state_dict().items():
            state[f"model.layers.{layer}.self_attn.memt.{name}"] = torch.randn(
                tensor.shape, dtype=torch.bfloat16
            )
    return state


class _WoA(nn.Module):
    def __init__(self, shape, dtype=torch.bfloat16):
        super().__init__()
        base = torch.randn(shape, dtype=torch.float32)
        if dtype == torch.float8_e4m3fn:
            base = base.clamp(-240.0, 240.0)
        self.weight = nn.Parameter(base.to(dtype), requires_grad=False)


class _FakeAttention(nn.Module):
    def __init__(self, hidden, heads, head_dim, groups, rank, *, wo_a_dtype=torch.bfloat16):
        super().__init__()
        self.n_heads = heads
        self.head_dim = head_dim
        self.n_local_groups = groups
        self.o_lora_rank = rank
        self.value_dim = heads * head_dim
        self.attn_tp_size = 1
        self.wo_a = _WoA((groups * rank, self.value_dim // groups), dtype=wo_a_dtype)
        self.wo_b = nn.Linear(groups * rank, hidden, bias=False, dtype=torch.bfloat16)
        self.wo_b.output_size = hidden

    def forward(self, x, positions=None, forward_batch=None):
        o = torch.zeros(
            (len(x), self.n_local_groups * self.o_lora_rank),
            dtype=x.dtype,
            device=x.device,
        )
        return self.wo_b(o)


class _FakeLayer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.self_attn = _FakeAttention(*args, **kwargs)


class _FakeInner(nn.Module):
    def __init__(self, config, n_layers, *, wo_a_dtype=torch.bfloat16):
        super().__init__()
        self.start_layer = 0
        self.end_layer = n_layers
        self.layers = nn.ModuleList(
            [
                _FakeLayer(
                    config["hidden_size"],
                    config["num_attention_heads"],
                    config["memt"]["head_dim"],
                    config["memt"]["kv_groups"],
                    config["memt"]["q_rank"],
                    wo_a_dtype=wo_a_dtype,
                )
                for _ in range(n_layers)
            ]
        )


class _FakeConfig:
    def __init__(self, config):
        self._config = config

    def to_dict(self):
        return self._config


class _FakeNativeModel(nn.Module):
    def __init__(self, config, n_layers=2, *, wo_a_dtype=torch.bfloat16):
        super().__init__()
        self.config = _FakeConfig(config)
        self.model = _FakeInner(config, n_layers, wo_a_dtype=wo_a_dtype)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
        hidden = torch.ones(
            (len(input_ids), self.config.to_dict()["hidden_size"]),
            dtype=torch.bfloat16,
        )
        out = torch.zeros_like(hidden)
        for layer in self.model.layers:
            out = out + layer.self_attn(
                x=hidden, positions=positions, forward_batch=forward_batch
            )
        return out


class _Mode:
    def __init__(self, kind):
        self.kind = kind

    def is_idle(self):
        return self.kind == "idle"

    def is_decode(self):
        return self.kind == "decode"

    def is_extend(self):
        return self.kind == "extend"

    def __str__(self):
        return self.kind


class _Batch:
    def __init__(self, kind, rids, lengths=None, prefixes=None):
        self.forward_mode = _Mode(kind)
        self.rids = list(rids)
        if kind == "extend":
            self.extend_seq_lens_cpu = list(lengths or [])
            self.extend_prefix_lens_cpu = list(prefixes or [0] * len(self.extend_seq_lens_cpu))
            self.num_token_non_padded_cpu = None


def _read_events(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines()]


class RouteCAutopilotTests(unittest.TestCase):
    def test_fp8_wo_a_dequant_shadow(self):
        torch.manual_seed(0)
        weight = (torch.randn(64, 128) * 4).to(torch.float8_e4m3fn)
        scale = torch.tensor([[1.0, 2.0], [0.5, 0.25]], dtype=torch.float32)  # 2x2 blocks of 32x64
        shadow = _dequant_fp8_block(weight, scale)
        self.assertEqual(shadow.dtype, torch.bfloat16)
        self.assertEqual(tuple(shadow.shape), (64, 128))
        expected = weight.float() * scale.float().repeat_interleave(32, 0).repeat_interleave(64, 1)
        torch.testing.assert_close(shadow, expected.to(torch.bfloat16), rtol=0, atol=0)

    def test_shadow_satisfies_install_and_is_used_by_hook(self):
        config = small_config()
        memory_config = parse_native_memory_config(config)
        state = memory_state(memory_config)
        model = _FakeNativeModel(config, wo_a_dtype=torch.float8_e4m3fn)
        shadows = {}
        for layer in memory_config.layers:
            attn = model.model.layers[layer].self_attn
            shadows[layer] = torch.randn(
                (attn.n_local_groups * attn.o_lora_rank, attn.n_heads * attn.head_dim // attn.n_local_groups),
                dtype=torch.bfloat16,
            )
        # Without a shadow the quantized wo_a is rejected with a clear error.
        with self.assertRaisesRegex(ValueError, "stay BF16"):
            install_native_memory(model, memory_config=memory_config, memory_tensors=state)
        installation = install_native_memory(
            model, memory_config=memory_config, memory_tensors=state, wo_a_bf16=shadows
        )
        self.assertEqual(installation.loaded_tensors, 30)
        for layer in memory_config.layers:
            attn = model.model.layers[layer].self_attn
            self.assertTrue(hasattr(attn, "memt_wo_a_bf16"))
            torch.testing.assert_close(attn.memt_wo_a_bf16, shadows[layer], rtol=0, atol=0)
        # Wrong shadow dtype/shape is rejected.
        bad = {0: shadows[0].float(), 1: shadows[1]}
        model2 = _FakeNativeModel(config, wo_a_dtype=torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "shadow for layer 0"):
            install_native_memory(
                model2, memory_config=memory_config, memory_tensors=state, wo_a_bf16=bad
            )
        # Attention-TP>1 is rejected.
        model3 = _FakeNativeModel(config)
        model3.model.layers[0].self_attn.attn_tp_size = 2
        with self.assertRaisesRegex(ValueError, "attention TP=1"):
            install_native_memory(model3, memory_config=memory_config, memory_tensors=state)

    def _model_with_auto_runtime(self, tmpdir):
        config = small_config()
        memory_config = parse_native_memory_config(config)
        state = memory_state(memory_config)
        model = _FakeNativeModel(config)
        evidence = Evidence(str(pathlib.Path(tmpdir) / "evidence.jsonl"), enabled=True)

        def factory(pool):
            return AutoSessionRuntime(pool, evidence=evidence)

        installation = install_native_memory(
            model,
            memory_config=memory_config,
            memory_tensors=state,
            runtime_factory=factory,
        )
        attach_injection_observers(model, installation, evidence)
        return model, installation, evidence

    def test_auto_session_query_commit_query(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model, installation, evidence = self._model_with_auto_runtime(tmpdir)
            runtime = model.memt_runtime
            self.assertIsInstance(runtime, AutoSessionRuntime)
            session = "rc"
            query1 = f"memt|{session}|query|q1"
            commit = f"memt|{session}|commit:4|c1"
            query2 = f"memt|{session}|query|q2"

            def run(batch, tokens):
                ids = torch.arange(tokens)
                positions = torch.arange(tokens)
                with torch.no_grad():
                    return model(ids, positions, batch)

            # 1) zero-state query: plan has a query sample, read is exactly zero.
            out_zero = run(_Batch("extend", [query1], [3], [0]), 3)
            self.assertEqual(runtime.pool.sessions, {session: runtime.pool.sessions[session]})
            self.assertEqual(len(runtime.worker_sessions.requests), 1)
            # 2) commit: auto transaction writes the candidate and auto-publishes.
            out_commit = run(_Batch("extend", [commit], [4], [0]), 4)
            self.assertNotIn(session, runtime.worker_sessions.transactions)
            self.assertEqual(runtime.worker_sessions.latest[session]["status"], "published")
            self.assertTrue(runtime.worker_sessions.has_memory[session])
            self.assertEqual(runtime.worker_sessions.requests, {})
            state = runtime.pool.storage[0][runtime.pool.sessions[session]]
            self.assertGreater(float(state.abs().max()), 0.0)
            # 3) query after commit: read is non-zero and injected before wo_b.
            out_query = run(_Batch("extend", [query2], [3], [0]), 3)
            self.assertTrue(torch.isfinite(out_query.float()).all())
            # 4) a decode step with the same query rid keeps its prepared record and plan.
            out_decode = run(_Batch("decode", [query2]), 1)
            self.assertTrue(torch.isfinite(out_decode.float()).all())
            self.assertIn(query2, runtime.worker_sessions.requests)
            # 5) a new query rid retires the stale query record.
            query3 = f"memt|{session}|query|q3"
            run(_Batch("extend", [query3], [2], [0]), 2)

            events = _read_events(evidence.path)
            plans = [e for e in events if e["event"] == "plan"]
            reads = [e for e in events if e["event"] == "mem_read"]
            injects = [e for e in events if e["event"] == "inject"]
            self.assertGreaterEqual(len(plans), 5)
            ops = [p["samples"][0]["operation"] for p in plans if p["samples"]]
            self.assertEqual(ops[:2], ["query", "commit"])
            self.assertIn("query", ops[2:])
            # per-layer mem_read: zero before commit, non-zero for the post-commit query
            self.assertEqual(len(reads), 2 * 5)  # 5 forwards x 2 memory layers
            reads_zero = reads[0:2]
            self.assertTrue(all(0.0 == r["absmax"] for r in reads_zero))
            post_commit_reads = [r for r in reads if r["absmax"] > 0.0]
            self.assertGreaterEqual(len(post_commit_reads), 2)
            self.assertTrue(all(r["finite"] for r in reads if r["numel"]))
            # the residual reaches wo_b: delta = injected - input is non-zero after commit
            post_commit_injects = [e for e in injects if e.get("delta_absmax", 0.0) > 0.0]
            self.assertGreaterEqual(len(post_commit_injects), 2)
            self.assertTrue(all(e.get("delta_finite", False) for e in post_commit_injects))
            self.assertGreater(
                max(e["delta_absmax"] for e in post_commit_injects), 0.0
            )
            ends = [e for e in events if e["event"] == "step_end"]
            self.assertTrue(all(e["success"] for e in ends))


if __name__ == "__main__":
    unittest.main(verbosity=2)
