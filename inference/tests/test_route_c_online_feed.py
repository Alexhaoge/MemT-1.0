"""CPU unit tests for the route-C online feed (C-b: MemT BF16 -> native names).

Run from the workspace root:

    python -m pytest memt-a5-adapt/tests/test_route_c_online_feed.py -q

No sglang import, no NPU, no real weights: tensors are tiny synthetic CPU
tensors.  The index-level parity test against the offline converter and the
real MemT-1.0-Flash / DeepSeek-V4-Flash index JSONs is skipped when those
directories are absent (e.g. on the 69 host).
"""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import sys
from types import SimpleNamespace

import pytest
import torch

INFERENCE = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE) not in sys.path:
    sys.path.insert(0, str(INFERENCE))
WORKSPACE = INFERENCE.parent.parent

of = importlib.import_module("memt_sglang.route_c.online_feed")
rc = importlib.import_module("tools.route_c_convert")

REAL_MEMT_DIR = pathlib.Path(
    os.environ.get("MEMT_REAL_MODEL_DIR", str(WORKSPACE / "MemT-1.0-Flash"))
)  # optional, tests skip when absent
REAL_V4_INDEX = pathlib.Path(
    os.environ.get("MEMT_REFERENCE_MODEL_DIR", str(WORKSPACE / "DeepSeek-V4-Flash"))
) / "model.safetensors.index.json"


# --------------------------------------------------------------------------- #
# Tiny synthetic checkpoint: 2 layers, hidden 8, 2 routed experts, inter 4
# --------------------------------------------------------------------------- #
H, I, E, V = 8, 4, 2, 16
MEMT_META = {
    "num_memory_heads": 2,
    "head_dim": 4,
    "kv_groups": 2,
    "kv_rank": 2,
    "q_rank": 4,
    "gate_rank": 2,
    "output_gate_bias": True,
    "layers": [1],
}


def _config() -> dict:
    return {
        "num_hidden_layers": 2,
        "hidden_size": H,
        "n_routed_experts": E,
        "moe_intermediate_size": I,
        "vocab_size": V,
        "memt": dict(MEMT_META),
    }


def _tensor(shape, dtype):
    return torch.zeros(shape, dtype=dtype)


def _synthetic_items():
    """(name, tensor) list in the published MemT HF namespace."""
    items = [
        ("lm_head.weight", _tensor((V, H), torch.bfloat16)),
        ("model.embed_tokens.weight", _tensor((V, H), torch.bfloat16)),
        ("model.norm.weight", _tensor((H,), torch.bfloat16)),
        ("model.hc_head.hc_base", _tensor((2,), torch.float32)),
        ("model.hc_head.hc_fn", _tensor((2,), torch.float32)),
        ("model.hc_head.hc_scale", _tensor((2,), torch.float32)),
    ]
    for layer in range(2):
        p = f"model.layers.{layer}."
        items += [
            (p + "attn_hc.base", _tensor((2,), torch.float32)),
            (p + "attn_hc.fn", _tensor((2,), torch.float32)),
            (p + "attn_hc.scale", _tensor((2,), torch.float32)),
            (p + "ffn_hc.base", _tensor((2,), torch.float32)),
            (p + "ffn_hc.fn", _tensor((2,), torch.float32)),
            (p + "ffn_hc.scale", _tensor((2,), torch.float32)),
            (p + "input_layernorm.weight", _tensor((H,), torch.bfloat16)),
            (p + "post_attention_layernorm.weight", _tensor((H,), torch.bfloat16)),
            (p + "self_attn.q_a_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.q_a_norm.weight", _tensor((4,), torch.bfloat16)),
            (p + "self_attn.q_b_proj.weight", _tensor((8, 4), torch.bfloat16)),
            (p + "self_attn.kv_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.kv_norm.weight", _tensor((4,), torch.bfloat16)),
            (p + "self_attn.o_a_proj.weight", _tensor((4, 8), torch.bfloat16)),
            (p + "self_attn.o_b_proj.weight", _tensor((H, 4), torch.bfloat16)),
            (p + "self_attn.sinks", _tensor((2,), torch.float32)),
            (p + "self_attn.compressor.gate_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.compressor.kv_norm.weight", _tensor((4,), torch.bfloat16)),
            (p + "self_attn.compressor.kv_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.compressor.position_bias", _tensor((4,), torch.float32)),
            (p + "self_attn.compressor.indexer.gate_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.compressor.indexer.kv_norm.weight", _tensor((4,), torch.bfloat16)),
            (p + "self_attn.compressor.indexer.kv_proj.weight", _tensor((4, H), torch.bfloat16)),
            (p + "self_attn.compressor.indexer.position_bias", _tensor((4,), torch.float32)),
            (p + "self_attn.compressor.indexer.q_b_proj.weight", _tensor((8, 4), torch.bfloat16)),
            (
                p + "self_attn.compressor.indexer.scorer.weights_proj.weight",
                _tensor((2, 8), torch.bfloat16),
            ),
            (p + "mlp.gate.e_score_correction_bias", _tensor((E,), torch.float32)),
            (p + "mlp.gate.tid2eid", _tensor((E, 4), torch.int32)),
            (p + "mlp.gate.weight", _tensor((E, H), torch.bfloat16)),
            (p + "mlp.shared_experts.gate_proj.weight", _tensor((I, H), torch.bfloat16)),
            (p + "mlp.shared_experts.up_proj.weight", _tensor((I, H), torch.bfloat16)),
            (p + "mlp.shared_experts.down_proj.weight", _tensor((H, I), torch.bfloat16)),
            # Distinct small values so gate/up/down slicing is checkable in bf16.
            (
                p + "mlp.experts.gate_up_proj",
                (torch.arange(E * 2 * I * H).reshape(E, 2 * I, H) % 7).to(torch.bfloat16),
            ),
            (
                p + "mlp.experts.down_proj",
                (torch.arange(E * H * I).reshape(E, H, I) % 5).to(torch.bfloat16),
            ),
        ]
    # Memory tensors: original HF keys, shapes from the MemT metadata.
    shapes = of.memory_shapes(MEMT_META, H)
    for layer in MEMT_META["layers"]:
        for suffix in of.MEMORY_SUFFIXES:
            if suffix in shapes:
                items.append(
                    (
                        f"model.layers.{layer}.self_attn.memt.{suffix}",
                        (torch.arange(int(torch.tensor(shapes[suffix]).prod())).reshape(shapes[suffix]) % 3)
                        .to(torch.bfloat16),
                    )
                )
    return items


def _run(items, config=None):
    config = _config() if config is None else config
    mapped, memory = of.feed(iter(items), config)
    out = list(mapped)
    return out, memory


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_mapping_and_memory_split():
    items = _synthetic_items()
    out, memory = _run(items)
    by_key = {name: tensor for name, tensor in out}
    assert len(by_key) == len(out), "duplicate native targets"

    # Top-level names.
    assert "embed.weight" in by_key and "lm_head.weight" not in by_key
    assert "head.weight" in by_key and "norm.weight" in by_key
    assert "hc_head_base" in by_key and "hc_head_scale" in by_key

    # Every emitted name is a public native name and no memory key leaks.
    assert all(of.is_native_target(name) for name in by_key)
    assert not any(".memt." in name for name in by_key)
    assert not any(name.startswith("model.") for name in by_key)

    expected_map = {
        "model.layers.0.input_layernorm.weight": "layers.0.attn_norm.weight",
        "model.layers.0.post_attention_layernorm.weight": "layers.0.ffn_norm.weight",
        "model.layers.0.attn_hc.scale": "layers.0.hc_attn_scale",
        "model.layers.0.ffn_hc.base": "layers.0.hc_ffn_base",
        "model.layers.0.self_attn.q_a_proj.weight": "layers.0.attn.wq_a.weight",
        "model.layers.0.self_attn.q_a_norm.weight": "layers.0.attn.q_norm.weight",
        "model.layers.0.self_attn.q_b_proj.weight": "layers.0.attn.wq_b.weight",
        "model.layers.0.self_attn.kv_proj.weight": "layers.0.attn.wkv.weight",
        "model.layers.0.self_attn.kv_norm.weight": "layers.0.attn.kv_norm.weight",
        "model.layers.0.self_attn.o_a_proj.weight": "layers.0.attn.wo_a.weight",
        "model.layers.0.self_attn.o_b_proj.weight": "layers.0.attn.wo_b.weight",
        "model.layers.0.self_attn.sinks": "layers.0.attn.attn_sink",
        "model.layers.0.self_attn.compressor.gate_proj.weight": "layers.0.attn.compressor.wgate.weight",
        "model.layers.0.self_attn.compressor.kv_norm.weight": "layers.0.attn.compressor.norm.weight",
        "model.layers.0.self_attn.compressor.kv_proj.weight": "layers.0.attn.compressor.wkv.weight",
        "model.layers.0.self_attn.compressor.position_bias": "layers.0.attn.compressor.ape",
        "model.layers.0.self_attn.compressor.indexer.gate_proj.weight": "layers.0.attn.indexer.compressor.wgate.weight",
        "model.layers.0.self_attn.compressor.indexer.kv_norm.weight": "layers.0.attn.indexer.compressor.norm.weight",
        "model.layers.0.self_attn.compressor.indexer.kv_proj.weight": "layers.0.attn.indexer.compressor.wkv.weight",
        "model.layers.0.self_attn.compressor.indexer.position_bias": "layers.0.attn.indexer.compressor.ape",
        "model.layers.0.self_attn.compressor.indexer.q_b_proj.weight": "layers.0.attn.indexer.wq_b.weight",
        "model.layers.0.self_attn.compressor.indexer.scorer.weights_proj.weight": "layers.0.attn.indexer.weights_proj.weight",
        "model.layers.0.mlp.gate.e_score_correction_bias": "layers.0.ffn.gate.bias",
        "model.layers.0.mlp.gate.tid2eid": "layers.0.ffn.gate.tid2eid",
        "model.layers.0.mlp.gate.weight": "layers.0.ffn.gate.weight",
        "model.layers.0.mlp.shared_experts.gate_proj.weight": "layers.0.ffn.shared_experts.w1.weight",
        "model.layers.0.mlp.shared_experts.up_proj.weight": "layers.0.ffn.shared_experts.w3.weight",
        "model.layers.0.mlp.shared_experts.down_proj.weight": "layers.0.ffn.shared_experts.w2.weight",
    }
    for target in expected_map.values():
        assert target in by_key, target
    layer0_extra = set(by_key) - set(expected_map.values()) - {
        "embed.weight",
        "head.weight",
        "norm.weight",
        "hc_head_base",
        "hc_head_fn",
        "hc_head_scale",
    } - {t for t in by_key if "layers.1." in t}
    # The remaining layer-0 targets are the 6 mHC parameters and the expanded
    # routed experts (2 experts * w1/w3 + 2 experts * w2).
    assert all(
        t in {
            "layers.0.hc_attn_base",
            "layers.0.hc_attn_fn",
            "layers.0.hc_attn_scale",
            "layers.0.hc_ffn_base",
            "layers.0.hc_ffn_fn",
            "layers.0.hc_ffn_scale",
        }
        or (t.startswith("layers.0.ffn.experts.") and t.endswith((".w1.weight", ".w2.weight", ".w3.weight")))
        for t in layer0_extra
    )
    # hc_attn_scale / hc_ffn_base are already covered by expected_map.
    assert len(layer0_extra) == 4 + 3 * E
    assert len([t for t in by_key if "layers.1." in t]) == len(
        [t for t in by_key if "layers.0." in t]
    )

    # Memory: only layer 1 is configured, all 15 suffixes, original names, BF16.
    assert len(memory) == 15
    assert set(memory) == {
        f"model.layers.1.self_attn.memt.{s}" for s in of.MEMORY_SUFFIXES
    }
    assert all(v.dtype == torch.bfloat16 for v in memory.values())
    assert all("layers.1.self_attn.memt." in k for k in memory)


def test_passthrough_and_expert_views():
    items = _synthetic_items()
    src = dict(items)
    out, _ = _run(items)
    by_key = dict(out)

    # Non-fused tensor objects pass through unchanged (no copy/cast).
    assert by_key["layers.0.attn.wq_a.weight"] is src["model.layers.0.self_attn.q_a_proj.weight"]
    assert by_key["layers.0.attn.wo_a.weight"] is src["model.layers.0.self_attn.o_a_proj.weight"]
    assert by_key["layers.0.ffn.gate.tid2eid"] is src["model.layers.0.mlp.gate.tid2eid"]
    assert by_key["layers.0.ffn.shared_experts.w1.weight"] is src[
        "model.layers.0.mlp.shared_experts.gate_proj.weight"
    ]

    gu = src["model.layers.0.mlp.experts.gate_up_proj"]  # [E, 2I, H]
    down = src["model.layers.0.mlp.experts.down_proj"]  # [E, H, I]
    for e in range(E):
        w1 = by_key[f"layers.0.ffn.experts.{e}.w1.weight"]
        w3 = by_key[f"layers.0.ffn.experts.{e}.w3.weight"]
        w2 = by_key[f"layers.0.ffn.experts.{e}.w2.weight"]
        assert w1.dtype == torch.bfloat16 and w3.dtype == torch.bfloat16
        assert torch.equal(w1, gu[e, :I]) and torch.equal(w3, gu[e, I:])
        assert w1.is_contiguous() and w3.is_contiguous()
        assert torch.equal(w2, down[e]) and w2.is_contiguous()
    # Fused names never leak.
    assert not any("proj" in k.split("experts.")[-1] for k in by_key if ".ffn.experts." in k)
    # No memory key in output stream.
    assert not any(".memt." in k for k in by_key)


def test_config_object_and_attribute_memt():
    # route-c-integration passes ``self.config`` (HF config object), not a dict.
    cfg = _config()
    attrs = {k: v for k, v in cfg.items() if k != "memt"}
    obj = SimpleNamespace(**attrs, memt=SimpleNamespace(**cfg["memt"]))
    out, memory = _run(_synthetic_items(), config=obj)
    assert len(out) > 0 and len(memory) == 15


def test_target_count_and_order():
    items = _synthetic_items()
    cfg = _config()
    out, _ = _run(items)
    expected = []
    for name, _tensor in items:
        if of.classify_memory(name) is not None:
            continue
        expected += list(of.iter_backbone_targets(name, cfg))
    assert [name for name, _ in out] == expected
    assert len(out) == len(set(expected))


def test_missing_memory_raises_on_exhaustion():
    items = [it for it in _synthetic_items() if "memt.g_down.weight" not in it[0]]
    mapped, _memory = of.feed(iter(items), _config())
    with pytest.raises(of.OnlineFeedError, match="missing 1 memory tensor"):
        list(mapped)


def test_malformed_and_unknown_keys_raise():
    base = _synthetic_items()
    # Unknown key.
    with pytest.raises(of.OnlineFeedError):
        _run(base + [("model.layers.0.mystery.weight", _tensor((1,), torch.bfloat16))])
    # Duplicate source key.
    with pytest.raises(of.OnlineFeedError, match="duplicate source"):
        _run(base + [base[0]])
    # Quantization scale key that is not an mHC parameter.
    with pytest.raises(of.OnlineFeedError, match="quantization scale"):
        _run(base + [("model.layers.0.self_attn.q_a_proj.scale", _tensor((1,), torch.float32))])
    # Malformed memory key.
    with pytest.raises(of.OnlineFeedError, match="Malformed"):
        _run(base + [("model.layers.1.memt.bad", _tensor((1,), torch.bfloat16))])


def test_dtype_and_shape_checks():
    base = _synthetic_items()
    # Wrong dtype for a FP32 mHC parameter (bfloat16 where float32 expected).
    bad = [
        (n, _tensor((2,), torch.bfloat16) if n == "model.layers.0.attn_hc.base" else t)
        for n, t in base
    ]
    with pytest.raises(of.OnlineFeedError, match="dtype mismatch"):
        _run(bad)
    # Wrong fused expert shape.
    bad = [
        (n, _tensor((E, I, H), torch.bfloat16) if n.endswith("experts.gate_up_proj") else t)
        for n, t in base
    ]
    with pytest.raises(of.OnlineFeedError, match="shape mismatch"):
        _run(bad)
    # Wrong memory shape.
    bad = [
        (n, _tensor((3, 3), torch.bfloat16) if n.endswith("self_attn.memt.o_norm.weight") else t)
        for n, t in base
    ]
    with pytest.raises(of.OnlineFeedError, match="shape mismatch"):
        _run(bad)
    # Memory tensor not BF16.
    bad = [
        (n, _tensor(tuple(t.shape), torch.float32) if n.endswith("self_attn.memt.o_norm.weight") else t)
        for n, t in base
    ]
    with pytest.raises(of.OnlineFeedError, match="dtype mismatch"):
        _run(bad)


# --------------------------------------------------------------------------- #
# Index-level parity with the offline converter on the real MemT-1.0-Flash index
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not (REAL_MEMT_DIR / "model.safetensors.index.json").is_file(),
    reason="real MemT-1.0-Flash index JSON not present on this host",
)
def test_real_index_parity_with_converter():
    cfg = json.loads((REAL_MEMT_DIR / "config.json").read_text(encoding="utf-8"))
    index = json.loads(
        (REAL_MEMT_DIR / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    keys = list(index["weight_map"])
    assert len(keys) == 1585

    dims = rc.ModelDims.from_config(cfg)
    plan = rc.plan_checkpoint(keys, dims)
    assert not plan.unmapped, plan.unmapped[:3]
    assert not plan.missing_memory, plan.missing_memory[:3]
    assert not plan.target_collisions, plan.target_collisions[:3]
    assert not plan.structure_errors, plan.structure_errors

    memory_keys = set(plan.memory)
    backbone_keys = set(plan.backbone)
    assert len(keys) == len(memory_keys) + len(backbone_keys)
    assert len(memory_keys) == 300
    assert plan.fused_expert_keys == 86  # 43 layers * (gate_up_proj + down_proj)

    total = 0
    for key in keys:
        if key in memory_keys:
            assert of.classify_memory(key) is not None
            assert plan.memory[key].target == key
            assert plan.memory[key].dtype == "bfloat16"
            continue
        got = list(of.iter_backbone_targets(key, cfg))
        want = [spec.target for spec in plan.backbone[key]]
        assert got == want, key
        total += len(got)
    assert total == len(plan.targets()) - len(memory_keys)
    # 34223 named backbone targets for this checkpoint (task statement).
    assert total == 34223, total

    # Every mapped target must exist in the public native DeepSeek-V4-Flash index.
    if REAL_V4_INDEX.is_file():
        official = set(
            json.loads(REAL_V4_INDEX.read_text(encoding="utf-8"))["weight_map"]
        )
        official_no_scale = {k for k in official if not k.endswith(".scale")}
        targets = set(plan.targets()) - memory_keys
        missing = targets - official_no_scale
        assert not missing, sorted(missing)[:5]
    else:
        pytest.skip("official DeepSeek-V4-Flash index not present; skipped namespace cross-check")


def test_real_index_parity_name_only_synthetic_config_is_consistent():
    """If the MemT index is present, every memory key classifies and has a shape."""
    cfg_path = REAL_MEMT_DIR / "config.json"
    if not cfg_path.is_file():
        pytest.skip("real MemT-1.0-Flash not present")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    keys = list(
        json.loads(
            (REAL_MEMT_DIR / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
    )
    dims = of._dims_from_config(cfg)
    assert len(dims.memt_layers) == 20 and len(dims.memt_suffixes) == 15
    expected_mem = of._expected_memory_keys(dims)
    seen_mem = set()
    for key in keys:
        classified = of.classify_memory(key)
        if classified is not None:
            layer, suffix = classified
            assert layer in dims.memt_layers and suffix in dims.memt_shapes
            seen_mem.add(key)
    assert seen_mem == expected_mem and len(seen_mem) == 300
