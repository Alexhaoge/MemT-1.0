"""CPU unit tests for the Ascend-950 BF16 configuration path (no NPU needed).

The NPU availability probe is patched to ``True`` so the launcher/validation
branches can be exercised on the development machine.  This verifies policy
and argument wiring only; it does not claim an NPU run.
"""

from __future__ import annotations

import os
import pathlib
import sys
import unittest
from importlib import metadata as importlib_metadata
from types import SimpleNamespace
from unittest import mock

INFERENCE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(INFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(INFERENCE_ROOT))

#: Directory of a MemT-1.0-Flash checkpoint (only config.json is read).  The
#: launcher tests are skipped when it is absent; point MEMT_MODEL_DIR at the
#: checkpoint directory to run them.
MODEL_DIR = pathlib.Path(
    os.environ.get("MEMT_MODEL_DIR", str(INFERENCE_ROOT.parent / "MemT-1.0-Flash"))
)
needs_model_dir = unittest.skipUnless(
    (MODEL_DIR / "config.json").is_file(),
    "MemT-1.0-Flash config.json not found; set MEMT_MODEL_DIR",
)

from memt_sglang.runtime import device
from memt_sglang.runtime.device import NPU_BF16_ENV, apply_npu_bf16_environment


def _flash_args(**overrides):
    values = {
        "disable_radix_cache": True,
        "pp_size": 1,
        "attn_cp_size": 1,
        "dcp_size": 1,
        "tokenizer_worker_num": 1,
        "nnodes": 1,
        "quantization": None,
        "speculative_algorithm": None,
        "disaggregation_mode": "null",
        "grpc_port": None,
        "dtype": "bfloat16",
        "load_format": "auto",
        "model_config_parser": "auto",
        "model_impl": "auto",
        "trust_remote_code": False,
        "use_ray": False,
        "skip_tokenizer_init": False,
        "enable_lora": False,
        "tp_size": 8,
        "dp_size": 8,
        "attn_dp_size": 8,
        "kv_cache_dtype": "bfloat16",
        "attention_backend": "dsv4",
        "max_prefill_tokens": 16384,
        "chunked_prefill_size": -1,
        "disable_overlap_schedule": True,
        "model_path": str(MODEL_DIR),
        "json_model_override_args": '{"memt_runtime": {}}',
        "enable_prefill_delayer": False,
        "max_total_tokens": 65536,
        "cuda_graph_config": {
            "prefill": {"backend": "disabled"},
            "decode": {"backend": "disabled"},
        },
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class NpuConfigTests(unittest.TestCase):
    def _environment(self):
        env = {key: value for key, value in __import__("os").environ.items()}
        for name in ("PREFILL_GRAPH", "DECODE_GRAPH", "MEMORY_DECODE_GRAPH", "C4_STABLE_TOPK",
                     "QUERY_CHUNKS", "NANO_COMPILE", "OVERLAP", "DECODE_ONLY_OVERLAP",
                     "PREFILL_OVERLAP", "DECODE_OVERLAP"):
            env.pop("MEMT_EXPERIMENT_" + name, None)
        env.update(NPU_BF16_ENV)
        return env

    def test_environment_is_set_and_conflicts_rejected(self):
        env = {}
        apply_npu_bf16_environment(env)
        for key, value in NPU_BF16_ENV.items():
            self.assertEqual(env[key], value)
        env["SGLANG_OPT_FUSE_WQA_WKV"] = "True"
        with self.assertRaisesRegex(ValueError, "conflicting environment"):
            apply_npu_bf16_environment(env)

    @needs_model_dir
    def test_launcher_adds_dsv4_backend_and_requires_env(self):
        from memt_sglang import launch

        with mock.patch.object(device, "is_npu_available", return_value=True), mock.patch.dict(
            __import__("os").environ, {}, clear=False
        ):
            options, engine, identity = launch.prepare(
                [
                    "--model-path", str(MODEL_DIR),
                    "--tp-size", "8", "--ep", "8", "--dp-size", "8",
                    "--kv-cache-dtype", "bfloat16",
                ]
            )
            self.assertIn("--attention-backend", engine)
            self.assertEqual(engine[engine.index("--attention-backend") + 1], "dsv4")
            self.assertIn("--kv-cache-dtype", engine)
            self.assertEqual(engine[engine.index("--kv-cache-dtype") + 1], "bfloat16")
            self.assertIn("--attn-dp-size=8", engine)
            self.assertEqual(identity["model"], "memt-flash")
            for key, value in NPU_BF16_ENV.items():
                self.assertEqual(__import__("os").environ[key], value)

    @needs_model_dir
    def test_launcher_translates_legacy_dp_size_to_attn_dp_size(self):
        from memt_sglang import launch

        with mock.patch.object(device, "is_npu_available", return_value=True):
            _, engine, _ = launch.prepare(
                [
                    "--model-path", str(MODEL_DIR),
                    "--tp-size", "8", "--ep", "8", "--dp-size", "8",
                    "--kv-cache-dtype", "bfloat16",
                ]
            )
            self.assertNotIn("--dp-size", engine)
            self.assertNotIn("--data-parallel-size", engine)
            self.assertEqual(engine.count("--attn-dp-size=8"), 1)
            _, canonical, _ = launch.prepare(
                [
                    "--model-path", str(MODEL_DIR),
                    "--tp-size", "8", "--ep-size", "8", "--attn-dp-size", "8",
                    "--kv-cache-dtype", "bfloat16",
                ]
            )
            self.assertEqual(canonical.count("--attn-dp-size=8"), 1)
            self.assertNotIn("--dp-size", canonical)
            with self.assertRaisesRegex(ValueError, "Conflicting Flash parallelism"):
                launch.prepare(
                    [
                        "--model-path", str(MODEL_DIR),
                        "--tp-size", "8", "--dp-size", "8", "--attn-dp-size", "8",
                    ]
                )

    def test_validation_accepts_eager_bf16(self):
        from memt_sglang.validation import validate_server_args

        env = self._environment()
        with mock.patch.object(device, "is_npu_available", return_value=True):
            validate_server_args(
                _flash_args(),
                "memt-flash",
                chunk_tokens=2048,
                model_path=str(MODEL_DIR),
                runtime={},
                environment=env,
            )

    def test_validation_rejects_fp8_kv_on_npu(self):
        from memt_sglang.validation import validate_server_args

        env = self._environment()
        with mock.patch.object(device, "is_npu_available", return_value=True):
            with self.assertRaisesRegex(ValueError, "BF16 requires --kv-cache-dtype"):
                validate_server_args(
                    _flash_args(kv_cache_dtype="fp8_e4m3"),
                    "memt-flash",
                    chunk_tokens=2048,
                    model_path=str(MODEL_DIR),
                    runtime={},
                    environment=env,
                )

    def test_validation_rejects_cuda_graph_experiments_on_npu(self):
        from memt_sglang.validation import validate_server_args

        env = self._environment()
        env["MEMT_EXPERIMENT_PREFILL_GRAPH"] = "1"
        with mock.patch.object(device, "is_npu_available", return_value=True):
            with self.assertRaisesRegex(ValueError, "eager path"):
                validate_server_args(
                    _flash_args(),
                    "memt-flash",
                    chunk_tokens=2048,
                    model_path=str(MODEL_DIR),
                    runtime={},
                    environment=env,
                )

    def test_validation_rejects_ascend_attention_backend(self):
        from memt_sglang.validation import validate_server_args

        env = self._environment()
        with mock.patch.object(device, "is_npu_available", return_value=True):
            with self.assertRaisesRegex(ValueError, "attention-backend dsv4"):
                validate_server_args(
                    _flash_args(attention_backend="ascend"),
                    "memt-flash",
                    chunk_tokens=2048,
                    model_path=str(MODEL_DIR),
                    runtime={},
                    environment=env,
                )

    def test_validation_requires_explicit_max_prefill_tokens(self):
        from memt_sglang.validation import validate_server_args

        args = _flash_args(max_prefill_tokens=None, kv_cache_dtype="fp8_e4m3")
        with mock.patch.object(device, "is_npu_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "explicit --max-prefill-tokens"):
                validate_server_args(
                    args,
                    "memt-flash",
                    chunk_tokens=2048,
                    model_path=str(MODEL_DIR),
                    runtime={},
                    environment=self._environment(),
                )

    def test_cpu_path_unchanged(self):
        from memt_sglang.runtime.device import memory_ops_backend, torch_compile_enabled

        with mock.patch.dict(__import__("os").environ, {"MEMT_MEMORY_OPS": "auto", "MEMT_TORCH_COMPILE": "auto"}):
            self.assertEqual(memory_ops_backend("cpu"), "torch")
            self.assertFalse(torch_compile_enabled())

    def test_version_gate_accepts_sglang_main_and_npu_wheel(self):
        from memt_sglang import require_sglang

        def run(dist, version):
            def fake_version(name):
                if name == dist:
                    return version
                raise importlib_metadata.PackageNotFoundError(name)

            with mock.patch("memt_sglang.metadata.version", side_effect=fake_version):
                require_sglang()

        run("sglang", "1.0.2.dev593+g25411fdb4")
        run("sglang", "0.0.0.dev0")  # editable source checkout placeholder
        run("sglang-npu", "1.0.2")
        with self.assertRaisesRegex(RuntimeError, "requires SGLang >= 1.0"):
            run("sglang", "0.5.16")
        with self.assertRaisesRegex(RuntimeError, "requires SGLang >= 1.0"):
            with mock.patch(
                "memt_sglang.metadata.version",
                side_effect=importlib_metadata.PackageNotFoundError("sglang"),
            ):
                require_sglang()

    @needs_model_dir
    def test_memT_config_has_explicit_native_v4_defaults_without_sglang(self):
        import json

        from memt_sglang.models.deepseek.hf_config import MemTDeepseekV4Config

        raw = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        config = MemTDeepseekV4Config(**raw)
        self.assertEqual(config.architectures, ["DeepseekV4ForCausalLM"])
        self.assertEqual(config.first_k_dense_replace, 0)
        self.assertEqual(config.intermediate_size, 2048)
        self.assertEqual(config.qk_nope_head_dim, 448)
        self.assertEqual(config.v_head_dim, 512)
        self.assertEqual(config.topk_group, 8)
        self.assertEqual(config.n_hash_layers, 3)
        self.assertEqual(len(config.compress_ratios), 43)
        self.assertEqual(config.compress_ratios[:4], [0, 0, 4, 128])
        self.assertIsNone(config.quantization_config)
        self.assertEqual(config.memory_config.layers[-1], 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
