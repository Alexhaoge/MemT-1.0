"""CPU tests for the route-C native-model memory adapter.

These tests use a tiny duck-typed native DeepSeek-V4 model (no sglang import):
  * memory bundle loading / strict 300-key style validation;
  * BF16-only weights and BF16 ``wo_a`` guard;
  * installing blocks + hooks + StatePool + forward bracket;
  * the attn pre-hook / wo_b pre-hook injection math with a fake runtime.

They do not claim any A5/quantized-kernel behaviour.

Run from the repository root::

    python -m pytest inference/tests/test_route_c_adapter.py -q
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn

INFERENCE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from memt_sglang.models.deepseek.config import parse_native_memory_config
from memt_sglang.models.deepseek.weights import classify_memory
from memt_sglang.route_c.adapter import (
    build_memory_blocks,
    install_native_memory,
    load_memory_bundle,
    load_memory_into_blocks,
)

SHIM_CONFIG = (
    pathlib.Path(__file__).resolve().parent / "fixtures" / "route_c_shim_config.json"
)


def small_config():
    config = json.loads(SHIM_CONFIG.read_text(encoding="utf-8"))
    config["hidden_size"] = 64
    config["num_attention_heads"] = 2
    memt = config["memt"]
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
    return config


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
        self.weight = nn.Parameter(torch.randn(shape, dtype=dtype))


class _FakeAttention(nn.Module):
    def __init__(self, hidden, heads, head_dim, groups, rank, *, wo_a_dtype=torch.bfloat16):
        super().__init__()
        self.n_heads = heads
        self.head_dim = head_dim
        self.n_local_groups = groups
        self.o_lora_rank = rank
        self.value_dim = heads * head_dim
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
            out = out + layer.self_attn(x=hidden, positions=positions, forward_batch=forward_batch)
        return out


class _IdleMode:
    def is_idle(self):
        return True

    def is_decode(self):
        return False

    def is_extend(self):
        return False


class _IdleBatch:
    def __init__(self):
        self.forward_mode = _IdleMode()
        self.rids = []


class _FakeRuntime:
    """Runtime-like object returning a deterministic memory read per layer."""

    def __init__(self, read):
        self.plan = SimpleNamespace(samples=(object(),))
        self.read = read
        self.calls = []

    def begin(self, batch):
        return self.plan

    def finish(self, success):
        pass

    def run_layer(self, layer, hidden, output, compute):
        self.calls.append((layer, len(hidden)))
        output.copy_(self.read[: len(hidden)])
        return output


class RouteCHookTests(unittest.TestCase):
    def test_parse_native_memory_config_on_converter_shim(self):
        native = json.loads(SHIM_CONFIG.read_text(encoding="utf-8"))
        parsed = parse_native_memory_config(native)
        self.assertEqual(parsed.hidden_size, 4096)
        self.assertEqual(parsed.num_heads, 64)
        self.assertEqual(parsed.head_dim, 512)
        self.assertEqual(parsed.layers, tuple(range(4, 44, 2)))
        with self.assertRaisesRegex(ValueError, "no 'memt' object"):
            parse_native_memory_config({"model_type": "deepseek_v4"})

    def test_memory_bundle_loader_and_strict_loading(self):
        config = parse_native_memory_config(small_config())
        state = memory_state(config)
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "memt.safetensors"
            save_file(state, str(path))
            (pathlib.Path(directory) / "memt.safetensors.index.json").write_text(
                json.dumps({"weight_map": {key: path.name for key in state}}), encoding="utf-8"
            )
            loaded = load_memory_bundle(directory)
            self.assertEqual(set(loaded), set(state))
            blocks = build_memory_blocks(config, device=torch.device("cpu"))
            count = load_memory_into_blocks(blocks, loaded)
            self.assertEqual(count, 30)
            for layer, block in blocks.items():
                torch.testing.assert_close(
                    block.in_proj.weight,
                    state[f"model.layers.{layer}.self_attn.memt.in_proj.weight"],
                    rtol=0,
                    atol=0,
                )
            # Wrong dtype is rejected rather than silently cast.
            bad = dict(loaded)
            key = next(iter(bad))
            bad[key] = bad[key].float()
            with self.assertRaisesRegex(ValueError, "shape/dtype mismatch"):
                load_memory_into_blocks(
                    build_memory_blocks(config, device=torch.device("cpu")), bad
                )
            # Non-memory keys are rejected by the bundle loader.
            from safetensors.torch import save_file as save2

            with tempfile.TemporaryDirectory() as other:
                save2({"model.layers.0.self_attn.q_a_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, str(pathlib.Path(other) / "memt.safetensors"))
                with self.assertRaisesRegex(ValueError, "Non-memory tensor"):
                    load_memory_bundle(other)

    def test_install_and_cpu_forward_bracket(self):
        config = small_config()
        memory_config = parse_native_memory_config(config)
        state = memory_state(memory_config)
        model = _FakeNativeModel(config)
        batch = _IdleBatch()
        input_ids = torch.tensor([11, 12, 13, 14])
        with torch.no_grad():
            baseline = model(input_ids, None, batch)
        installation = install_native_memory(
            model,
            memory_config=memory_config,
            memory_tensors=state,
            max_sessions_per_rank=1,
            max_inflight_commits_per_rank=1,
        )
        self.assertEqual(installation.loaded_tensors, 30)
        self.assertIs(model.memt_runtime, installation.runtime)
        self.assertIs(model._memory_hooks, installation.hooks)
        for layer in memory_config.layers:
            self.assertTrue(hasattr(model.model.layers[layer].self_attn, "memt"))
        with torch.no_grad():
            empty = model(input_ids, None, batch)
        # No MemT rid in the batch: zero residual, same baseline output.
        torch.testing.assert_close(empty, baseline, rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "already installed"):
            install_native_memory(model, memory_config=memory_config, memory_tensors=state)
        self.assertEqual(model.memt_runtime.pool.nbytes, 2 * 2 * 2 * 16 * 16 * 4)

    def test_attn_and_wo_b_hooks_inject_projected_memory(self):
        config = small_config()
        memory_config = parse_native_memory_config(config)
        state = memory_state(memory_config)
        model = _FakeNativeModel(config)
        batch = _IdleBatch()
        tokens = 3
        input_ids = torch.tensor([1, 2, 3])
        installation = install_native_memory(
            model, memory_config=memory_config, memory_tensors=state
        )
        hidden = 64
        value_dim = 2 * 16
        read = torch.arange(tokens * value_dim, dtype=torch.bfloat16).reshape(tokens, value_dim)
        read = (read + 1) / 1000.0
        fake_runtime = _FakeRuntime(read)
        model.memt_runtime = fake_runtime
        with torch.no_grad():
            output = model(input_ids, None, batch)
        self.assertEqual(fake_runtime.calls, [(0, tokens), (1, tokens)])
        expected = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        for layer in model.model.layers:
            attn = layer.self_attn
            memory = read.view(tokens, attn.n_heads, attn.head_dim)
            memory = memory.reshape(tokens, attn.n_local_groups, -1)
            weight = attn.wo_a.weight.view(attn.n_local_groups, attn.o_lora_rank, -1)
            projected = torch.einsum("tgd,grd->tgr", memory, weight).flatten(1)
            expected = expected + nn.functional.linear(projected, attn.wo_b.weight)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.02)

    def test_non_bf16_wo_a_is_rejected(self):
        config = small_config()
        memory_config = parse_native_memory_config(config)
        state = memory_state(memory_config)
        model = _FakeNativeModel(config, wo_a_dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "stay BF16"):
            install_native_memory(model, memory_config=memory_config, memory_tensors=state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
