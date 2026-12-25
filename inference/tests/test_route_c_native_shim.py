"""CPU tests for the route-C native model shim helper (stdlib only)."""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

INFERENCE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

from tools.route_c_native_shim import build_native_shim, main


def _native(root: pathlib.Path, *, quant=None) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 4096,
        "num_attention_heads": 64,
        "num_hidden_layers": 43,
    }
    if quant is not None:
        cfg["quantization_config"] = quant
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (root / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    return root


def _memt_config(root: pathlib.Path) -> pathlib.Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    path.write_text(
        json.dumps(
            {
                "model_type": "memt_deepseek_v4",
                "hidden_size": 4096,
                "memt": {"layers": [4, 6], "num_memory_heads": 64, "num_kv_heads": 64},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_shim_adds_memt_block_and_keeps_native_fields(tmp_path):
    quant = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    native = _native(tmp_path / "native", quant=quant)
    memt = _memt_config(tmp_path / "memt")
    out = tmp_path / "shim"
    summary = build_native_shim(native, memt, out, copy=True, quiet=True)
    shim = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert shim["memt"] == {
        "layers": [4, 6],
        "num_memory_heads": 64,
        "num_kv_heads": 64,
    }
    assert shim["architectures"] == ["DeepseekV4ForCausalLM"]
    assert shim["model_type"] == "deepseek_v4"
    assert shim["quantization_config"] == quant
    assert shim["hidden_size"] == 4096
    assert (out / "model-00001-of-00001.safetensors").read_bytes() == b"weights"
    assert (out / "model.safetensors.index.json").is_file()
    assert summary["copied_entries"] == 2
    assert summary["linked_entries"] == 0
    assert summary["memt_layers"] == [4, 6]

    # Re-running against the same output replaces the previous entries.
    again = build_native_shim(native, memt, out, copy=True, quiet=True)
    assert again["copied_entries"] == 2


def test_shim_rejects_bad_inputs(tmp_path):
    native = _native(tmp_path / "native")
    memt = _memt_config(tmp_path / "memt")
    with pytest.raises(ValueError, match="output-dir must differ"):
        build_native_shim(native, memt, native, copy=True, quiet=True)
    not_memt = tmp_path / "plain.json"
    not_memt.write_text(json.dumps({"hidden_size": 4096}), encoding="utf-8")
    with pytest.raises(ValueError, match="no 'memt' object"):
        build_native_shim(native, not_memt, tmp_path / "out", copy=True, quiet=True)
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty"):
        build_native_shim(native, memt, other, copy=True, quiet=True)


def test_cli_returns_2_on_bad_input(tmp_path, capsys):
    code = main(
        [
            "--native-model",
            str(tmp_path / "missing"),
            "--memt-config",
            str(tmp_path / "missing.json"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert code == 2
    assert "ERROR" in capsys.readouterr().err
