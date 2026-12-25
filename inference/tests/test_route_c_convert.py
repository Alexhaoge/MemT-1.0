"""Route C converter tests (CPU / index-level only).

Run from the repository root::

    python -m pytest inference/tests/test_route_c_convert.py -v

The converter lives at ``inference/tools/route_c_convert.py``.  No sglang
import, no NPU, no real (576 GB) weights: LFS pointer shards are only used to
prove that real conversion refuses them with a clear error.

Tests that need the real checkpoint metadata (the two ``index.json`` files and
``config.json``; no weight shards) read ``../MemT-1.0-Flash`` and
``../DeepSeek-V4-Flash`` next to the repository by default and are skipped
when those directories are absent.  Override with ``MEMT_REAL_MODEL_DIR`` and
``MEMT_REFERENCE_MODEL_DIR``.
"""

from __future__ import annotations

import collections
import copy
import importlib
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

INFERENCE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = INFERENCE_ROOT.parent
REAL_MEMT_DIR = Path(
    os.environ.get("MEMT_REAL_MODEL_DIR", str(WORKSPACE / "MemT-1.0-Flash"))
)
REAL_V4_DIR = Path(
    os.environ.get(
        "MEMT_REFERENCE_MODEL_DIR", str(WORKSPACE / "DeepSeek-V4-Flash")
    )
)
HAVE_REAL_MEMT = (REAL_MEMT_DIR / "model.safetensors.index.json").is_file() and (
    REAL_MEMT_DIR / "config.json"
).is_file()
HAVE_REAL_V4 = (REAL_V4_DIR / "model.safetensors.index.json").is_file() and (
    REAL_V4_DIR / "config.json"
).is_file()
needs_real_checkpoints = pytest.mark.skipif(
    not (HAVE_REAL_MEMT and HAVE_REAL_V4),
    reason=(
        "real MemT/DeepSeek-V4 metadata not found; set MEMT_REAL_MODEL_DIR and "
        "MEMT_REFERENCE_MODEL_DIR to the checkpoint directories"
    ),
)

if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))
rc = importlib.import_module("tools.route_c_convert")


# --------------------------------------------------------------------------- #
# Synthetic small MemT checkpoint (real safetensors on disk, tiny shapes)
# --------------------------------------------------------------------------- #
H, I, E, V = 8, 4, 2, 16


def _synthetic_config() -> dict:
    """Two layers: L0 hash_moe + sliding attention, L1 moe + compressed attention + memory."""
    return {
        "_name_or_path": "",
        "architectures": ["MemTDeepseekV4ForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_memt.MemTDeepseekV4Config",
            "AutoModelForCausalLM": "modeling_memt.MemTDeepseekV4ForCausalLM",
        },
        "compress_rope_theta": 160000,
        "dtype": "bfloat16",
        "expert_dtype": "bf16",
        "hidden_size": H,
        "vocab_size": V,
        "n_routed_experts": E,
        "n_shared_experts": 1,
        "moe_intermediate_size": I,
        "num_hidden_layers": 2,
        "num_experts_per_tok": 1,
        "num_nextn_predict_layers": 0,
        "layer_types": ["sliding_attention", "compressed_sparse_attention"],
        "mlp_layer_types": ["hash_moe", "moe"],
        "max_position_embeddings": 1048576,
        "rope_theta": 10000,
        "rope_parameters": {
            "main": {
                "rope_theta": 10000,
                "rope_type": "default",
                "partial_rotary_factor": 0.125,
            },
            "compress": {
                "attention_factor": 1.0,
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 65536,
                "partial_rotary_factor": 0.125,
                "rope_theta": 160000,
                "rope_type": "yarn",
                "type": "yarn",
            },
        },
        "memt": {
            "chunk_tokens": 8,
            "gate_latent_norm": False,
            "gate_rank": 4,
            "gdn_version": "stable_gdn2",
            "head_dim": 4,
            "kv_groups": 2,
            "kv_rank": 4,
            "layers": [1],
            "memory_head_mode": "mha",
            "memory_read_scale": "k_inv_sqrt",
            "memory_update_mode": "token",
            "memory_use_short_conv": False,
            "norm_eps": 1e-6,
            "num_kv_heads": 2,
            "num_memory_heads": 2,
            "output_gate_bias": True,
            "output_gate_softcap_enabled": True,
            "output_gate_softcap_limit": 2.0,
            "output_gate_type": "silu",
            "projection": "grouped_kv_low_rank",
            "q_rank": 8,
            "stable_gdn2_sqrt_erase_gate": True,
            "tail_policy": "commit",
        },
    }


def _rand(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32).to(dtype)


def _synthetic_tensors(config: dict) -> dict[str, torch.Tensor]:
    """Every source family the converter handles, with shapes valid for the tiny config."""
    tensors: dict[str, torch.Tensor] = {}

    def add(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        assert name not in tensors, name
        tensors[name] = _rand(shape, dtype)

    bf16, fp32, i32 = torch.bfloat16, torch.float32, torch.int32
    add("model.embed_tokens.weight", (V, H), bf16)
    add("lm_head.weight", (V, H), bf16)
    add("model.norm.weight", (H,), bf16)
    for suffix in ("fn", "base", "scale"):
        add(f"model.hc_head.hc_{suffix}", (4, H) if suffix == "fn" else (4,), fp32)

    for layer in range(2):
        p = f"model.layers.{layer}"
        for group in ("attn_hc", "ffn_hc"):
            for suffix in ("fn", "base", "scale"):
                add(f"{p}.{group}.{suffix}", (4, H) if suffix == "fn" else (4,), fp32)
        add(f"{p}.input_layernorm.weight", (H,), bf16)
        add(f"{p}.post_attention_layernorm.weight", (H,), bf16)
        # Attention projections (HF names).
        add(f"{p}.self_attn.q_a_proj.weight", (8, H), bf16)
        add(f"{p}.self_attn.q_a_norm.weight", (8,), bf16)
        add(f"{p}.self_attn.q_b_proj.weight", (H, 8), bf16)
        add(f"{p}.self_attn.kv_proj.weight", (8, H), bf16)
        add(f"{p}.self_attn.kv_norm.weight", (8,), bf16)
        add(f"{p}.self_attn.o_a_proj.weight", (H, 8), bf16)
        add(f"{p}.self_attn.o_b_proj.weight", (H, H), bf16)
        add(f"{p}.self_attn.sinks", (4,), fp32)
        # Router / shared experts / fused routed experts.
        add(f"{p}.mlp.gate.weight", (E, H), bf16)
        add(f"{p}.mlp.shared_experts.gate_proj.weight", (I, H), bf16)
        add(f"{p}.mlp.shared_experts.up_proj.weight", (I, H), bf16)
        add(f"{p}.mlp.shared_experts.down_proj.weight", (H, I), bf16)
        add(f"{p}.mlp.experts.gate_up_proj", (E, 2 * I, H), bf16)
        add(f"{p}.mlp.experts.down_proj", (E, H, I), bf16)
        if layer == 0:
            add(f"{p}.mlp.gate.tid2eid", (E, V), i32)
        else:
            add(f"{p}.mlp.gate.e_score_correction_bias", (E,), fp32)

    # Compressor + nested indexer exist on the compressed layer only (layer 1).
    p = "model.layers.1"
    add(f"{p}.self_attn.compressor.kv_proj.weight", (8, H), bf16)
    add(f"{p}.self_attn.compressor.gate_proj.weight", (8, H), bf16)
    add(f"{p}.self_attn.compressor.kv_norm.weight", (8,), bf16)
    add(f"{p}.self_attn.compressor.position_bias", (4, H), fp32)
    add(f"{p}.self_attn.compressor.indexer.kv_proj.weight", (4, H), bf16)
    add(f"{p}.self_attn.compressor.indexer.gate_proj.weight", (4, H), bf16)
    add(f"{p}.self_attn.compressor.indexer.kv_norm.weight", (4,), bf16)
    add(f"{p}.self_attn.compressor.indexer.position_bias", (4, 4), fp32)
    add(f"{p}.self_attn.compressor.indexer.q_b_proj.weight", (H, 4), bf16)
    add(f"{p}.self_attn.compressor.indexer.scorer.weights_proj.weight", (2, H), bf16)

    # 15 memory tensors on layer 1, shaped exactly as modeling_memt.MemTMemory.
    shapes = rc.memory_shapes(config["memt"], H)
    assert len(shapes) == 15
    for suffix, shape in shapes.items():
        add(f"{p}.self_attn.memt.{suffix}", shape, bf16)
    return tensors


def _write_synthetic_checkpoint(root: Path, config: dict, tensors: dict[str, torch.Tensor], num_shards: int = 3) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # Tiny "tokenizer" files: the converter only checks they are not LFS pointers and copies them.
    (root / "tokenizer.json").write_text('{"dummy": true}\n', encoding="utf-8")
    (root / "tokenizer_config.json").write_text('{"tokenizer_class": "Dummy"}\n', encoding="utf-8")

    names = list(tensors)
    weight_map: dict[str, str] = {}
    total = 0
    for shard_index in range(num_shards):
        part = names[shard_index::num_shards]
        shard_name = f"model-{shard_index + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file({name: tensors[name] for name in part}, str(root / shard_name), metadata={"format": "pt"})
        for name in part:
            weight_map[name] = shard_name
            total += tensors[name].numel() * tensors[name].element_size()
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


def _load_bundle(dirpath: Path, index_name: str) -> tuple[dict[str, torch.Tensor], dict]:
    index = json.loads((dirpath / index_name).read_text(encoding="utf-8"))
    by_file: dict[str, list[str]] = collections.defaultdict(list)
    for name, shard in index["weight_map"].items():
        by_file[shard].append(name)
    tensors: dict[str, torch.Tensor] = {}
    for shard, names in by_file.items():
        with safe_open(str(dirpath / shard), framework="pt", device="cpu") as handle:
            for name in names:
                assert name not in tensors, f"duplicate key across shards: {name}"
                tensors[name] = handle.get_tensor(name)
    return tensors, index


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Index-only: real MemT index vs real public DeepSeek-V4-Flash index
# --------------------------------------------------------------------------- #
@needs_real_checkpoints
def test_index_only_real_checkpoints(tmp_path: Path) -> None:
    out = tmp_path / "out"
    report = rc.convert_checkpoint(
        REAL_MEMT_DIR,
        out,
        index_only=True,
        reference_index=REAL_V4_DIR / "model.safetensors.index.json",
        emit_shim_config=True,
        log=lambda _msg: None,
    )
    assert report["status"] == "ok", report["errors"]
    assert report["mode"] == "index-only"
    assert report["errors"] == []

    counts = report["counts"]
    assert counts["source_tensors"] == 1585
    assert counts["source_backbone_index_keys"] == 1285
    assert counts["source_memory_tensors"] == 300
    assert counts["source_fused_expert_keys"] == 86
    assert counts["source_plain_backbone_keys"] == 1199
    assert counts["backbone_output_tensors"] == 34223
    assert counts["backbone_output_dense_tensors"] == 1199
    assert counts["expert_output_tensors"] == 33024
    assert counts["memory_output_tensors"] == 300
    assert counts["total_output_tensors"] == 34523
    assert counts["unmapped_source_keys"] == 0
    assert counts["missing_memory_tensors"] == 0
    assert counts["duplicate_target_names"] == 0

    reference = report["reference"]
    assert reference["total_keys"] == 69187
    assert reference["scale_keys"] == 34167
    assert reference["mtp_keys"] == 1575
    assert reference["mtp_weight_keys"] == 797
    assert reference["mtp_scale_keys"] == 778
    assert reference["weight_only_targets"] == 34223
    assert reference["output_targets"] == 34223
    assert reference["matched"] == 34223
    assert reference["coverage"] == 1.0
    assert reference["missing_from_output"] == []
    assert reference["extra_in_output"] == []
    assert reference["mtp_converted"] == 0

    # Dtype expectations derived from names only (no weight files were opened).
    assert report["dtypes"]["basis"].startswith("expected-by-rule")
    assert report["dtypes"]["expected_source"] == {"bfloat16": 1176, "float32": 406, "int32": 3}
    assert report["dtypes"]["expected_output"] == {"bfloat16": 34114, "float32": 406, "int32": 3}
    assert report["dtypes"]["memory_expected"] == {"bfloat16": 300}
    assert report["dtypes"]["observed_source"] is None
    assert report["dtypes"]["observed_output"] is None
    assert report["dtypes"]["mismatches"] == []

    # Memory: 20 layers x 15 original HF keys, preserved verbatim.
    assert report["memory"]["tensors"] == 300
    assert report["memory"]["layers"] == list(range(4, 43, 2))
    assert sorted(report["memory"]["suffixes"]) == sorted(rc.MEMORY_SUFFIXES)
    assert len(rc.MEMORY_SUFFIXES) == 15
    assert report["memory"]["keys_preserved"] is True

    # Index-only must not fabricate weights/index: only report + shim files exist.
    assert list((out / "backbone").glob("*.safetensors")) == []
    assert not (out / "backbone" / "model.safetensors.index.json").exists()
    assert not (out / "memory").exists()
    assert sorted(report["written_files"]) == [
        "backbone/config.json",
        "backbone/config.memt.json",
        "conversion-report.json",
    ]
    on_disk = _read_json(out / "conversion-report.json")
    assert on_disk["status"] == "ok"
    assert on_disk["counts"] == counts
    assert on_disk["reference"]["coverage"] == 1.0
    source_config = _read_json(REAL_MEMT_DIR / "config.json")
    assert _read_json(out / "backbone" / "config.memt.json") == source_config
    shim = _read_json(out / "backbone" / "config.json")
    assert rc.validate_shim_config(shim, source_config) == []
    assert shim["memt"] == source_config["memt"]
    assert report["shim"]["emitted"] is True
    assert report["shim"]["validation"] == {"ok": True, "errors": []}


@needs_real_checkpoints
def test_real_index_memory_key_layout() -> None:
    index = _read_json(REAL_MEMT_DIR / "model.safetensors.index.json")
    names = list(index["weight_map"])
    memory = [name for name in names if ".memt." in name]
    assert len(memory) == 300
    per_layer = collections.Counter()
    suffix_sets: dict[int, set[str]] = collections.defaultdict(set)
    for name in memory:
        layer, suffix = rc.classify_memory(name)
        per_layer[layer] += 1
        suffix_sets[layer].add(suffix)
    layers = list(range(4, 43, 2))
    assert sorted(per_layer) == layers
    assert all(per_layer[layer] == 15 for layer in layers)
    assert all(suffix_sets[layer] == set(rc.MEMORY_SUFFIXES) for layer in layers)
    # The other 1285 keys are the backbone; 43 layers x 2 fused expert tensors = 86.
    backbone = [name for name in names if ".memt." not in name]
    assert len(backbone) == 1285
    assert sum(1 for name in backbone if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))) == 86
    # No MTP and no quantization scale key exists in the MemT index.
    assert not any(name.startswith("mtp.") or ".mtp." in name for name in names)
    assert not any(rc.is_scale_name(name) and not name.endswith((".attn_hc.scale", ".ffn_hc.scale")) for name in names)


def test_real_name_mapping_examples() -> None:
    cases = {
        "model.embed_tokens.weight": "embed.weight",
        "lm_head.weight": "head.weight",
        "model.norm.weight": "norm.weight",
        "model.hc_head.hc_fn": "hc_head_fn",
        "model.hc_head.hc_base": "hc_head_base",
        "model.hc_head.hc_scale": "hc_head_scale",
        "model.layers.0.input_layernorm.weight": "layers.0.attn_norm.weight",
        "model.layers.0.post_attention_layernorm.weight": "layers.0.ffn_norm.weight",
        "model.layers.7.attn_hc.fn": "layers.7.hc_attn_fn",
        "model.layers.7.ffn_hc.base": "layers.7.hc_ffn_base",
        "model.layers.7.self_attn.q_a_proj.weight": "layers.7.attn.wq_a.weight",
        "model.layers.7.self_attn.q_a_norm.weight": "layers.7.attn.q_norm.weight",
        "model.layers.7.self_attn.q_b_proj.weight": "layers.7.attn.wq_b.weight",
        "model.layers.7.self_attn.kv_proj.weight": "layers.7.attn.wkv.weight",
        "model.layers.7.self_attn.kv_norm.weight": "layers.7.attn.kv_norm.weight",
        "model.layers.7.self_attn.o_a_proj.weight": "layers.7.attn.wo_a.weight",
        "model.layers.7.self_attn.o_b_proj.weight": "layers.7.attn.wo_b.weight",
        "model.layers.7.self_attn.sinks": "layers.7.attn.attn_sink",
        "model.layers.7.self_attn.compressor.kv_proj.weight": "layers.7.attn.compressor.wkv.weight",
        "model.layers.7.self_attn.compressor.gate_proj.weight": "layers.7.attn.compressor.wgate.weight",
        "model.layers.7.self_attn.compressor.kv_norm.weight": "layers.7.attn.compressor.norm.weight",
        "model.layers.7.self_attn.compressor.position_bias": "layers.7.attn.compressor.ape",
        "model.layers.7.self_attn.compressor.indexer.kv_proj.weight": "layers.7.attn.indexer.compressor.wkv.weight",
        "model.layers.7.self_attn.compressor.indexer.gate_proj.weight": "layers.7.attn.indexer.compressor.wgate.weight",
        "model.layers.7.self_attn.compressor.indexer.kv_norm.weight": "layers.7.attn.indexer.compressor.norm.weight",
        "model.layers.7.self_attn.compressor.indexer.position_bias": "layers.7.attn.indexer.compressor.ape",
        "model.layers.7.self_attn.compressor.indexer.q_b_proj.weight": "layers.7.attn.indexer.wq_b.weight",
        "model.layers.7.self_attn.compressor.indexer.scorer.weights_proj.weight": "layers.7.attn.indexer.weights_proj.weight",
        "model.layers.7.mlp.gate.weight": "layers.7.ffn.gate.weight",
        "model.layers.7.mlp.gate.e_score_correction_bias": "layers.7.ffn.gate.bias",
        "model.layers.0.mlp.gate.tid2eid": "layers.0.ffn.gate.tid2eid",
        "model.layers.7.mlp.shared_experts.gate_proj.weight": "layers.7.ffn.shared_experts.w1.weight",
        "model.layers.7.mlp.shared_experts.up_proj.weight": "layers.7.ffn.shared_experts.w3.weight",
        "model.layers.7.mlp.shared_experts.down_proj.weight": "layers.7.ffn.shared_experts.w2.weight",
    }
    for source, expected in cases.items():
        assert rc.hf_to_native_weight_name(source) == expected, source
        assert rc.is_native_target(expected), expected

    # Dtype rules from modeling_memt.py:46 and the tid2eid storage dtype.
    assert rc.expected_dtype("model.layers.0.attn_hc.scale") == "float32"
    assert rc.expected_dtype("model.layers.0.ffn_hc.fn") == "float32"
    assert rc.expected_dtype("model.hc_head.hc_fn") == "float32"
    assert rc.expected_dtype("model.layers.3.self_attn.sinks") == "float32"
    assert rc.expected_dtype("model.layers.3.self_attn.compressor.indexer.position_bias") == "float32"
    assert rc.expected_dtype("model.layers.3.mlp.gate.e_score_correction_bias") == "float32"
    assert rc.expected_dtype("model.layers.0.mlp.gate.tid2eid") == "int32"
    assert rc.expected_dtype("model.layers.3.mlp.gate.weight") == "bfloat16"
    assert rc.expected_dtype("model.layers.3.self_attn.q_a_proj.weight") == "bfloat16"
    assert rc.expected_dtype("model.layers.4.self_attn.memt.in_proj.weight") == "bfloat16"


def test_plan_never_invents_targets_for_unknown_keys() -> None:
    config = _synthetic_config()
    dims = rc.ModelDims.from_config(config)
    keys = [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.mystery_proj.weight",
        "model.layers.1.self_attn.memt.unknown_tensor",
        "mtp.0.e_proj.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.0.mlp.gate.tid2eid",
    ]
    plan = rc.plan_checkpoint(keys, dims)
    unmapped = {item["source"]: item["reason"] for item in plan.unmapped}
    assert "model.layers.0.self_attn.mystery_proj.weight" in unmapped
    assert "not in the public DeepSeek-V4 native weight namespace" in unmapped["model.layers.0.self_attn.mystery_proj.weight"]
    assert "unknown MemT memory tensor suffix" in unmapped["model.layers.1.self_attn.memt.unknown_tensor"]
    assert "MTP" in unmapped["mtp.0.e_proj.weight"]
    assert not any("mystery" in target for target in plan.targets())
    # Every emitted target matches the public native namespace pattern.
    assert all(rc.is_native_target(target) for target in plan.targets())
    # The plan is flow-incomplete here (the remaining layer-1 memory tensors are missing), and says so.
    assert plan.missing_memory  # no other layer-1 memory tensors were supplied


@needs_real_checkpoints
def test_dtype_rule_counts_cover_real_index_without_weights() -> None:
    config = _read_json(REAL_MEMT_DIR / "config.json")
    dims = rc.ModelDims.from_config(config)
    index = _read_json(REAL_MEMT_DIR / "model.safetensors.index.json")
    plan = rc.plan_checkpoint(list(index["weight_map"]), dims)
    assert plan.unmapped == []
    assert plan.missing_memory == []
    assert plan.structure_errors == []
    fp32_targets = [spec.target for spec in plan.specs() if spec.dtype == "float32"]
    int32_targets = [spec.target for spec in plan.specs() if spec.dtype == "int32"]
    assert len(fp32_targets) == 406
    assert len(int32_targets) == 3
    assert sorted(int32_targets) == [
        "layers.0.ffn.gate.tid2eid",
        "layers.1.ffn.gate.tid2eid",
        "layers.2.ffn.gate.tid2eid",
    ]
    # Auxiliary tensors that must never be cast to BF16.
    assert "layers.0.hc_attn_fn" in fp32_targets
    assert "layers.0.hc_ffn_scale" in fp32_targets
    assert "layers.42.attn.attn_sink" in fp32_targets
    assert "layers.42.attn.compressor.ape" in fp32_targets
    assert "layers.42.attn.indexer.compressor.ape" in fp32_targets
    assert "layers.42.ffn.gate.bias" in fp32_targets
    assert "hc_head_fn" in fp32_targets
    # The public V4 weight-only set is exactly the set this rule set emits.
    reference = _read_json(REAL_V4_DIR / "model.safetensors.index.json")["weight_map"]
    weight_only = {
        name
        for name in reference
        if not name.startswith("mtp.") and not rc.is_scale_name(name)
    }
    assert set(plan.targets()) - set(plan.memory) == weight_only
    assert len(weight_only) == 34223


@needs_real_checkpoints
def test_real_memory_shapes_match_documented_parameter_count() -> None:
    """The config-derived memory shapes must reproduce the documented 3.609B params."""
    config = _read_json(REAL_MEMT_DIR / "config.json")
    shapes = rc.memory_shapes(config["memt"], config["hidden_size"])
    assert len(shapes) == 15
    assert shapes["in_proj.weight"] == (11264, 4096)
    assert shapes["q_up.weight"] == (32768, 1024)
    assert shapes["k_group_up"] == (8, 4096, 512)
    assert shapes["o_norm.weight"] == (512,)
    per_layer = sum(math.prod(shape) for shape in shapes.values())
    assert per_layer == 180_430_400
    total_params = per_layer * len(config["memt"]["layers"])
    assert total_params == 3_608_608_000
    memory_bytes = total_params * 2  # BF16
    assert memory_bytes == 7_217_216_000
    index = _read_json(REAL_MEMT_DIR / "model.safetensors.index.json")
    assert index["metadata"]["total_size"] - memory_bytes == 568_744_420_444


# --------------------------------------------------------------------------- #
# Config shim
# --------------------------------------------------------------------------- #
@needs_real_checkpoints
def test_shim_from_real_memt_config() -> None:
    source = _read_json(REAL_MEMT_DIR / "config.json")
    public_v4 = _read_json(REAL_V4_DIR / "config.json")
    shim = rc.build_shim_config(source)

    assert shim["architectures"] == ["DeepseekV4ForCausalLM"]
    assert shim["model_type"] == "deepseek_v4"
    assert shim["num_hidden_layers"] == 43
    assert len(shim["compress_ratios"]) == 43
    # Public V4 has a 44th entry for its MTP layer; route C has no MTP and derives 43
    # entries from MemT layer_types.  The backbone prefix must be identical.
    assert len(public_v4["compress_ratios"]) == 44
    assert shim["compress_ratios"] == public_v4["compress_ratios"][:43]
    assert shim["compress_ratios"][:6] == [0, 0, 4, 128, 4, 128]
    assert shim["compress_ratios"][-1] == 4
    assert collections.Counter(shim["compress_ratios"]) == {0: 2, 4: 21, 128: 20}

    assert shim["num_hash_layers"] == 3
    assert shim["num_hash_layers"] == source["mlp_layer_types"].count("hash_moe")
    assert shim["n_group"] == 8
    assert shim["topk_group"] == 8

    assert shim["rope_scaling"] == public_v4["rope_scaling"]
    assert shim["rope_scaling"] == {
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 16,
        "original_max_position_embeddings": 65536,
        "type": "yarn",
    }
    assert shim["rope_theta"] == 10000 == source["rope_theta"] == public_v4["rope_theta"]
    assert shim["compress_rope_theta"] == 160000 == source["compress_rope_theta"] == public_v4["compress_rope_theta"]
    assert "rope_parameters" not in shim

    assert shim["memt"] == source["memt"]
    assert shim["memt"]["layers"] == list(range(4, 43, 2))
    assert len(shim["memt"]["layers"]) == 20

    assert shim["num_nextn_predict_layers"] == 0
    assert public_v4["num_nextn_predict_layers"] == 1
    assert shim["dtype"] == "bfloat16"
    assert shim["expert_dtype"] == "bf16"
    assert "quantization_config" not in shim
    assert "auto_map" not in shim
    for key in (
        "hidden_size",
        "n_routed_experts",
        "moe_intermediate_size",
        "num_experts_per_tok",
        "vocab_size",
        "o_groups",
        "o_lora_rank",
        "q_lora_rank",
        "head_dim",
        "max_position_embeddings",
        "layer_types",
        "mlp_layer_types",
    ):
        assert shim[key] == source[key], key

    assert rc.validate_shim_config(shim, source) == []
    assert rc.validate_shim_config(shim) == []

    # Optional quantization_config is embedded verbatim only when explicitly supplied.
    quant = {"quant_method": "mxfp8", "fmt": "e4m3", "weight_block_size": [1, 32]}
    shim_q = rc.build_shim_config(source, quantization_config=quant)
    assert shim_q["quantization_config"] == quant
    assert shim_q["memt"] == source["memt"]
    assert rc.validate_shim_config(shim_q, source) == []
    assert rc.validate_shim_config(shim) == []

    # Raw MemT config is not a valid route C shim.
    raw_errors = rc.validate_shim_config(source)
    assert raw_errors
    joined = " | ".join(raw_errors)
    for needle in (
        "architectures",
        "model_type",
        "compress_ratios",
        "num_hash_layers",
        "rope_parameters",
        "rope_scaling",
        "auto_map",
    ):
        assert needle in joined, (needle, raw_errors)

    # Mutations are caught (guards against silent numeric regressions).
    bad = copy.deepcopy(shim)
    bad.pop("num_hash_layers")
    assert any("num_hash_layers" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["compress_ratios"][2] = 128
    assert any("compress_ratios" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["rope_scaling"]["factor"] = 8
    assert any("rope_scaling" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["rope_parameters"] = copy.deepcopy(source["rope_parameters"])
    assert any("rope_parameters" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["num_nextn_predict_layers"] = 1
    assert any("num_nextn_predict_layers" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["memt"]["layers"] = bad["memt"]["layers"][:-1]
    assert any("memt" in error for error in rc.validate_shim_config(bad, source))

    bad = copy.deepcopy(shim)
    bad["architectures"] = ["MemTDeepseekV4ForCausalLM"]
    bad["model_type"] = "memt_deepseek_v4"
    errors = rc.validate_shim_config(bad, source)
    assert any("architectures" in error for error in errors)
    assert any("model_type" in error for error in errors)


# --------------------------------------------------------------------------- #
# Real conversion on a tiny synthetic checkpoint
# --------------------------------------------------------------------------- #
def test_synthetic_conversion_expert_split_dtypes_and_memory(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = _synthetic_config()
    source = tmp_path / "src"
    out = tmp_path / "out"
    tensors = _synthetic_tensors(config)
    source_index = _write_synthetic_checkpoint(source, config, tensors, num_shards=3)

    report = rc.convert_checkpoint(
        source,
        out,
        index_only=False,
        safetensors_dir=source,
        emit_shim_config=True,
        max_shard_bytes=512,  # force many backbone shards
        max_memory_bytes=128,  # force multiple memory shards
        log=lambda _msg: None,
    )
    assert report["status"] == "ok", report["errors"]
    assert report["errors"] == []
    assert report["mode"] == "convert"

    dims = rc.ModelDims.from_config(config)
    plan = rc.plan_checkpoint(list(source_index["weight_map"]), dims)
    assert plan.unmapped == [] and plan.missing_memory == [] and plan.structure_errors == []
    backbone_specs = [spec for specs in plan.backbone.values() for spec in specs]
    backbone_targets = {spec.target for spec in backbone_specs}
    memory_targets = set(plan.memory)
    assert len(backbone_targets) == len(backbone_specs)
    assert len(memory_targets) == 15

    counts = report["counts"]
    assert counts["source_tensors"] == len(tensors)
    assert counts["source_tensors_read"] == len(tensors)
    assert counts["source_shards_read"] == 3
    assert counts["source_memory_tensors"] == 15
    assert counts["source_fused_expert_keys"] == 4  # 2 layers x (gate_up + down)
    assert counts["backbone_output_tensors"] == len(backbone_specs)
    assert counts["expert_output_tensors"] == 2 * E * 3
    assert counts["memory_output_tensors"] == 15
    assert counts["unmapped_source_keys"] == 0

    # Index of the backbone: only native backbone names, no memt/mtp/scale keys.
    backbone, backbone_index = _load_bundle(out / "backbone", "model.safetensors.index.json")
    assert set(backbone) == backbone_targets
    assert set(backbone_index["weight_map"]) == backbone_targets
    assert not any(".memt." in name for name in backbone)
    assert not any(name.startswith("mtp.") for name in backbone)
    assert not any(rc.is_scale_name(name) for name in backbone)
    backbone_shards = sorted((out / "backbone").glob("model-*.safetensors"))
    assert len(backbone_shards) > 1
    for shard in backbone_shards:
        assert re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard.name)
    assert backbone_index["metadata"]["total_size"] == report["bytes"]["backbone_output"]
    assert sum(t.numel() * t.element_size() for t in backbone.values()) == backbone_index["metadata"]["total_size"]

    # Memory: own directory/files, original HF keys, BF16 bitwise equality.
    memory, memory_index = _load_bundle(out / "memory", "memt.safetensors.index.json")
    assert set(memory) == memory_targets
    assert set(memory_index["weight_map"]) == memory_targets
    assert all(name.startswith("model.layers.1.self_attn.memt.") for name in memory)
    memory_files = sorted((out / "memory").glob("memt-*.safetensors"))
    assert len(memory_files) > 1  # max_memory_bytes=128 forced multiple files
    for shard in memory_files:
        assert re.fullmatch(r"memt-\d{5}-of-\d{5}\.safetensors", shard.name)
    assert not (out / "memory" / "memt.safetensors").exists()
    for name, tensor in memory.items():
        assert tensor.dtype == torch.bfloat16, name
        assert torch.equal(tensor, tensors[name]), f"memory value changed: {name}"
    assert memory_index["metadata"]["total_size"] == report["bytes"]["memory_output"]
    assert len(report["files"]["memory_files"]) == len(memory_files)

    # Fused expert split is bitwise equivalent to plugin semantics.
    for layer in range(2):
        gate_up = tensors[f"model.layers.{layer}.mlp.experts.gate_up_proj"]
        down = tensors[f"model.layers.{layer}.mlp.experts.down_proj"]
        for expert in range(E):
            w1 = backbone[f"layers.{layer}.ffn.experts.{expert}.w1.weight"]
            w3 = backbone[f"layers.{layer}.ffn.experts.{expert}.w3.weight"]
            w2 = backbone[f"layers.{layer}.ffn.experts.{expert}.w2.weight"]
            assert w1.dtype == w3.dtype == w2.dtype == torch.bfloat16
            assert torch.equal(w1, gate_up[expert, :I]), (layer, expert, "w1")
            assert torch.equal(w3, gate_up[expert, I:]), (layer, expert, "w3")
            assert torch.equal(w2, down[expert]), (layer, expert, "w2")
            # The split tensors are the right native names for sglang's expert mapping.
            assert rc.is_native_target(f"layers.{layer}.ffn.experts.{expert}.w1.weight")
            assert rc.is_native_target(f"layers.{layer}.ffn.experts.{expert}.w2.weight")
            assert rc.is_native_target(f"layers.{layer}.ffn.experts.{expert}.w3.weight")
    # No fused names or HF intermediate names survive in the backbone.
    forbidden = ("gate_up_proj", "q_a_proj", "q_b_proj", "o_a_proj", "o_b_proj", "kv_proj", "attn_hc", "ffn_hc", "scorer.")
    assert not any(any(token in name for token in forbidden) for name in backbone)

    # Dense mapping + exact dtype preservation (FP32 aux / int32 tid2eid / BF16 weights).
    src = "model.layers.1"
    assert torch.equal(backbone["layers.0.attn.wq_a.weight"], tensors["model.layers.0.self_attn.q_a_proj.weight"])
    assert torch.equal(backbone["layers.0.attn.wq_b.weight"], tensors["model.layers.0.self_attn.q_b_proj.weight"])
    assert torch.equal(backbone["layers.0.attn.wkv.weight"], tensors["model.layers.0.self_attn.kv_proj.weight"])
    assert torch.equal(backbone["layers.0.attn.wo_a.weight"], tensors["model.layers.0.self_attn.o_a_proj.weight"])
    assert torch.equal(backbone["layers.0.attn.wo_b.weight"], tensors["model.layers.0.self_attn.o_b_proj.weight"])
    assert torch.equal(backbone["layers.0.attn.q_norm.weight"], tensors["model.layers.0.self_attn.q_a_norm.weight"])
    assert torch.equal(backbone["layers.0.attn.kv_norm.weight"], tensors["model.layers.0.self_attn.kv_norm.weight"])
    assert torch.equal(backbone["layers.0.attn_norm.weight"], tensors["model.layers.0.input_layernorm.weight"])
    assert torch.equal(backbone["layers.0.ffn_norm.weight"], tensors["model.layers.0.post_attention_layernorm.weight"])
    assert torch.equal(backbone["embed.weight"], tensors["model.embed_tokens.weight"])
    assert torch.equal(backbone["head.weight"], tensors["lm_head.weight"])
    assert torch.equal(backbone["norm.weight"], tensors["model.norm.weight"])
    assert torch.equal(backbone["hc_head_fn"], tensors["model.hc_head.hc_fn"])
    assert torch.equal(backbone["hc_head_base"], tensors["model.hc_head.hc_base"])
    assert torch.equal(backbone["hc_head_scale"], tensors["model.hc_head.hc_scale"])
    for key in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
        assert backbone[key].dtype == torch.float32, key
    for layer in range(2):
        for suffix in ("fn", "base", "scale"):
            assert torch.equal(backbone[f"layers.{layer}.hc_attn_{suffix}"], tensors[f"model.layers.{layer}.attn_hc.{suffix}"])
            assert torch.equal(backbone[f"layers.{layer}.hc_ffn_{suffix}"], tensors[f"model.layers.{layer}.ffn_hc.{suffix}"])
            assert backbone[f"layers.{layer}.hc_attn_{suffix}"].dtype == torch.float32
            assert backbone[f"layers.{layer}.hc_ffn_{suffix}"].dtype == torch.float32
        assert torch.equal(backbone[f"layers.{layer}.attn.attn_sink"], tensors[f"model.layers.{layer}.self_attn.sinks"])
        assert backbone[f"layers.{layer}.attn.attn_sink"].dtype == torch.float32
    assert torch.equal(backbone["layers.0.ffn.gate.tid2eid"], tensors["model.layers.0.mlp.gate.tid2eid"])
    assert backbone["layers.0.ffn.gate.tid2eid"].dtype == torch.int32
    assert torch.equal(backbone["layers.1.ffn.gate.bias"], tensors["model.layers.1.mlp.gate.e_score_correction_bias"])
    assert backbone["layers.1.ffn.gate.bias"].dtype == torch.float32
    assert torch.equal(backbone["layers.0.ffn.gate.weight"], tensors["model.layers.0.mlp.gate.weight"])
    assert backbone["layers.0.ffn.gate.weight"].dtype == torch.bfloat16

    # Shared experts: HF gate/up/down -> native w1/w3/w2.
    for layer in range(2):
        assert torch.equal(backbone[f"layers.{layer}.ffn.shared_experts.w1.weight"], tensors[f"model.layers.{layer}.mlp.shared_experts.gate_proj.weight"])
        assert torch.equal(backbone[f"layers.{layer}.ffn.shared_experts.w3.weight"], tensors[f"model.layers.{layer}.mlp.shared_experts.up_proj.weight"])
        assert torch.equal(backbone[f"layers.{layer}.ffn.shared_experts.w2.weight"], tensors[f"model.layers.{layer}.mlp.shared_experts.down_proj.weight"])

    # Compressor + indexer: names, values and FP32 position_bias/ape.
    assert torch.equal(backbone["layers.1.attn.compressor.wkv.weight"], tensors[f"{src}.self_attn.compressor.kv_proj.weight"])
    assert torch.equal(backbone["layers.1.attn.compressor.wgate.weight"], tensors[f"{src}.self_attn.compressor.gate_proj.weight"])
    assert torch.equal(backbone["layers.1.attn.compressor.norm.weight"], tensors[f"{src}.self_attn.compressor.kv_norm.weight"])
    assert torch.equal(backbone["layers.1.attn.compressor.ape"], tensors[f"{src}.self_attn.compressor.position_bias"])
    assert backbone["layers.1.attn.compressor.ape"].dtype == torch.float32
    assert torch.equal(backbone["layers.1.attn.indexer.compressor.wkv.weight"], tensors[f"{src}.self_attn.compressor.indexer.kv_proj.weight"])
    assert torch.equal(backbone["layers.1.attn.indexer.compressor.wgate.weight"], tensors[f"{src}.self_attn.compressor.indexer.gate_proj.weight"])
    assert torch.equal(backbone["layers.1.attn.indexer.compressor.norm.weight"], tensors[f"{src}.self_attn.compressor.indexer.kv_norm.weight"])
    assert torch.equal(backbone["layers.1.attn.indexer.compressor.ape"], tensors[f"{src}.self_attn.compressor.indexer.position_bias"])
    assert backbone["layers.1.attn.indexer.compressor.ape"].dtype == torch.float32
    assert torch.equal(backbone["layers.1.attn.indexer.wq_b.weight"], tensors[f"{src}.self_attn.compressor.indexer.q_b_proj.weight"])
    assert torch.equal(backbone["layers.1.attn.indexer.weights_proj.weight"], tensors[f"{src}.self_attn.compressor.indexer.scorer.weights_proj.weight"])
    assert backbone["layers.1.attn.indexer.wq_b.weight"].dtype == torch.bfloat16
    assert backbone["layers.1.attn.indexer.weights_proj.weight"].dtype == torch.bfloat16

    # Observed dtype stats match the rule-derived expectation and the loaded tensors.
    expected_output = dict(sorted(plan.output_dtype_counts().items()))
    assert report["dtypes"]["observed_output"] == expected_output
    assert report["dtypes"]["observed_source"] == dict(sorted(plan.source_dtype_counts().items()))
    assert expected_output == {"bfloat16": 64, "float32": 20, "int32": 1}
    assert report["dtypes"]["mismatches"] == []
    loaded_counts = collections.Counter()
    for tensor in (*backbone.values(), *memory.values()):
        loaded_counts[str(tensor.dtype).removeprefix("torch.")] += 1
    assert dict(sorted(loaded_counts.items())) == expected_output

    # Byte accounting: split views copy exactly the source bytes once.
    assert report["bytes"]["source_total_size_from_index"] == source_index["metadata"]["total_size"]
    assert report["bytes"]["total_output"] == source_index["metadata"]["total_size"]
    assert report["bytes"]["backbone_output"] + report["bytes"]["memory_output"] == report["bytes"]["total_output"]

    # Tokenizer files copied into the sglang model dir; shim + original config present.
    assert report["files"]["tokenizer"] == ["tokenizer.json", "tokenizer_config.json"]
    assert _read_json(out / "backbone" / "config.json")["model_type"] == "deepseek_v4"
    assert _read_json(out / "backbone" / "config.memt.json") == config
    assert rc.validate_shim_config(_read_json(out / "backbone" / "config.json"), config) == []
    shim = _read_json(out / "backbone" / "config.json")
    assert shim["compress_ratios"] == [0, 4]
    assert shim["num_hash_layers"] == 1
    assert shim["rope_scaling"]["factor"] == 16
    assert shim["memt"]["layers"] == [1]
    assert (out / "backbone" / "tokenizer.json").read_bytes() == (source / "tokenizer.json").read_bytes()

    # Production report is saved and agrees with the returned dict.
    on_disk = _read_json(out / "conversion-report.json")
    assert on_disk["status"] == "ok"
    assert on_disk["counts"] == report["counts"]
    assert on_disk["dtypes"]["observed_output"] == expected_output
    assert on_disk["files"] == report["files"]
    assert "conversion-report.json" in report["written_files"]


def test_synthetic_memory_single_file_when_large_threshold(tmp_path: Path) -> None:
    torch.manual_seed(1)
    config = _synthetic_config()
    source = tmp_path / "src"
    out = tmp_path / "out"
    tensors = _synthetic_tensors(config)
    _write_synthetic_checkpoint(source, config, tensors, num_shards=2)
    report = rc.convert_checkpoint(
        source,
        out,
        index_only=False,
        safetensors_dir=source,
        max_shard_bytes=1 << 20,
        max_memory_bytes=1 << 20,
        log=lambda _msg: None,
    )
    assert report["status"] == "ok", report["errors"]
    assert (out / "memory" / "memt.safetensors").is_file()
    assert [record["file"] for record in report["files"]["memory_files"]] == ["memory/memt.safetensors"]
    assert len(list((out / "backbone").glob("model-*.safetensors"))) == 1
    assert list((out / "backbone").glob("model-*.safetensors"))[0].name == "model-00001-of-00001.safetensors"
    memory, _ = _load_bundle(out / "memory", "memt.safetensors.index.json")
    assert len(memory) == 15
    assert all(torch.equal(memory[name], tensors[name]) for name in memory)


def test_real_mode_refuses_lfs_pointer_shards(tmp_path: Path) -> None:
    """A checkpoint whose shards are git-lfs pointer files fails preflight.

    Uses a synthetic checkpoint (no real weights): one shard is replaced by an
    LFS pointer, which is what a plain ``git clone`` of the HF repository gives.
    """
    torch.manual_seed(0)
    config = _synthetic_config()
    source = tmp_path / "src"
    out = tmp_path / "out"
    _write_synthetic_checkpoint(source, config, _synthetic_tensors(config), num_shards=2)
    index = _read_json(source / "model.safetensors.index.json")
    shard = sorted(set(index["weight_map"].values()))[0]
    (source / shard).write_text(
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "0" * 64 + "\n"
        "size 12345\n",
        encoding="utf-8",
    )
    report = rc.convert_checkpoint(
        source,
        out,
        index_only=False,
        safetensors_dir=source,
        emit_shim_config=True,
        log=lambda _msg: None,
    )
    assert report["status"] == "failed"
    assert all(problem["type"] == "lfs_pointer_shard" for problem in report["preflight_problems"])
    assert len(report["preflight_problems"]) == 1
    assert any("lfs_pointer_shard" in error and "LFS pointer" in error for error in report["errors"])
    # Nothing that looks like a converted checkpoint was produced.
    assert not (out / "backbone").exists()
    assert not (out / "memory").exists()
    assert report["files"]["backbone_shards"] == []
    on_disk = _read_json(out / "conversion-report.json")
    assert on_disk["status"] == "failed"
    assert on_disk["preflight_problems"] == report["preflight_problems"]


# --------------------------------------------------------------------------- #
# CLI smoke tests
# --------------------------------------------------------------------------- #
@needs_real_checkpoints
def test_cli_dry_run_alias_prints_report_without_writing(capsys: pytest.CaptureFixture[str]) -> None:
    code = rc.main(
        [
            "--source-dir",
            str(REAL_MEMT_DIR),
            "--dry-run",
            "--reference-index",
            str(REAL_V4_DIR / "model.safetensors.index.json"),
            "--quiet",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "index-only"
    assert payload["status"] == "ok"
    assert payload["output_dir"] is None
    assert payload["counts"]["backbone_output_tensors"] == 34223
    assert payload["counts"]["memory_output_tensors"] == 300
    assert payload["reference"]["coverage"] == 1.0
    assert payload["files"]["report"] is None
    assert not (REAL_MEMT_DIR / "conversion-report.json").exists()


@needs_real_checkpoints
def test_cli_index_only_with_quantization_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    quant_path = tmp_path / "quant.json"
    quant = {"quant_method": "mxfp8", "fmt": "e4m3", "weight_block_size": [1, 32]}
    quant_path.write_text(json.dumps(quant), encoding="utf-8")
    code = rc.main(
        [
            "--source-dir",
            str(REAL_MEMT_DIR),
            "--output-dir",
            str(out),
            "--index-only",
            "--reference-index",
            str(REAL_V4_DIR / "model.safetensors.index.json"),
            "--emit-shim-config",
            "--quantization-config",
            str(quant_path),
            "--quiet",
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "status=ok" in stdout
    assert "34223/34223 = 100.00%" in stdout
    assert "compress_ratios_len=43" in stdout
    assert "num_hash_layers=3" in stdout
    shim = _read_json(out / "backbone" / "config.json")
    assert shim["quantization_config"] == quant
    report = _read_json(out / "conversion-report.json")
    assert report["shim"]["quantization_config"]["embedded"] is True
    assert report["shim"]["quantization_config"]["quant_method"] == "mxfp8"
    assert any("wo_a" in warning for warning in report["warnings"])
    # The embedded quantization config was supplied by the user; no weight was quantized.
    assert report["dtypes"]["observed_output"] is None
    assert not list((out / "backbone").glob("*.safetensors"))


def test_cli_real_conversion_synthetic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    torch.manual_seed(2)
    config = _synthetic_config()
    source = tmp_path / "src"
    out = tmp_path / "out"
    tensors = _synthetic_tensors(config)
    _write_synthetic_checkpoint(source, config, tensors, num_shards=2)
    args = [
        "--source-dir",
        str(source),
        "--safetensors-dir",
        str(source),
        "--output-dir",
        str(out),
        "--emit-shim-config",
        "--max-shard-bytes",
        "1024",
        "--max-memory-bytes",
        "1024",
        "--quiet",
    ]
    code = rc.main(args)
    assert code == 0
    stdout = capsys.readouterr().out
    assert "mode=convert status=ok" in stdout
    assert "backbone output tensors=" in stdout
    assert (out / "backbone" / "model.safetensors.index.json").is_file()
    assert list((out / "memory").glob("memt*.safetensors"))
    assert (out / "memory" / "memt.safetensors.index.json").is_file()
    report = _read_json(out / "conversion-report.json")
    assert report["mode"] == "convert" and report["status"] == "ok"
    first_memory_files = sorted(path.name for path in (out / "memory").glob("memt*.safetensors"))

    # Non-empty output dir requires --overwrite; a second run replaces it cleanly.
    code = rc.main(args)
    assert code == 2
    captured = capsys.readouterr()
    assert "--overwrite" in captured.err
    code = rc.main([*args, "--overwrite"])
    assert code == 0
    assert _read_json(out / "conversion-report.json")["status"] == "ok"
    second_memory_files = sorted(path.name for path in (out / "memory").glob("memt*.safetensors"))
    assert second_memory_files == first_memory_files

    # Without --emit-shim-config no config.json is written.
    out2 = tmp_path / "out2"
    code = rc.main(
        [
            "--source-dir",
            str(source),
            "--safetensors-dir",
            str(source),
            "--output-dir",
            str(out2),
            "--max-shard-bytes",
            "1024",
            "--max-memory-bytes",
            "1024",
            "--quiet",
        ]
    )
    assert code == 0
    assert not (out2 / "backbone" / "config.json").exists()
    assert not (out2 / "backbone" / "config.memt.json").exists()
    assert _read_json(out2 / "conversion-report.json")["shim"]["emitted"] is False
