# Ascend 950 (A5) deployment

This page describes the experimental Ascend 950 (A5) support for
MemT-1.0-Flash on SGLang 1.0.  The A5 stack is Linux with the Ascend CANN /
`torch_npu` runtime and either the `sglang` or `sglang-npu` distribution.  The
`[server]` pins in `pyproject.toml` describe the original CUDA 0.5.16 baseline;
the A5 profile below is written for SGLang >= 1.0 (`require_sglang()` accepts
both distributions).

Two routes are provided.  They share the same BF16 memory block
(`DeepSeekMemoryBlock`), the FP32 `StatePool` and the `DeepSeekMemoryHooks`
injection points:

| Route | Backbone | Memory weights | Status |
| --- | --- | --- | --- |
| A/B (plugin-owned model) | MemT-1.0-Flash BF16, loaded by the plugin's `MemTDeepseekV4ForCausalLM` | BF16 blocks, device-neutral eager torch reference ops | eager BF16 profile (`start_memt_flash_npu.sh`) |
| C (native backbone + adapter) | `route_c_convert.py` output `backbone/`, loaded by SGLang's native `DeepseekV4ForCausalLM` (BF16 or quantized) | BF16 blocks in a separate `memory/` bundle, mounted by `memt_sglang.route_c` | experimental; see [Route C](#route-c-native-deepseek-v4-backbone--bf16-memt-memory) |

The exact validation evidence (commands, timestamps, hardware, logs) is kept in
the internal report referenced at the end of this file; this page documents the
reproducible procedure and the invariants the code enforces.

## Route A/B: plugin-owned MemT model (eager BF16)

`start_memt_flash_npu.sh` is the A5 profile of `start_memt_flash.sh`:

```sh
sh start_memt_flash_npu.sh /path/to/MemT-1.0-Flash
```

It follows SGLang's Ascend-950 DeepSeek-V4 BF16 rollout:

* `--attention-backend dsv4` (the launcher also adds it when an A5 device is
  detected), BF16 KV cache (`--kv-cache-dtype bfloat16`);
* the memory writer/reader runs as the pure PyTorch reference implementation
  (`memt_sglang/models/deepseek/ops/reference.py`); Triton is not required;
* graph/overlap/stable-C4/query-chunk experiments are rejected on A5:
  `MEMT_EXPERIMENT_{PREFILL_GRAPH,DECODE_GRAPH,MEMORY_DECODE_GRAPH,C4_STABLE_TOPK,QUERY_CHUNKS,...}=1`
  raises before the server starts.  Keep them unset (eager);
* the launcher exports the kernel switches required by SGLang's BF16
  validation (`SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT`, `SGLANG_OPT_FUSE_WQA_WKV=False`,
  `SGLANG_OPT_FP8_WO_A_GEMM=False`, `SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch`,
  `SGLANG_OPT_USE_TILELANG_MHC_PRE/POST=False`, `SGLANG_OPT_DEEPGEMM_HC_PRENORM=False`,
  `SGLANG_DSV4_FP4_EXPERTS/DEQUANT=False`, `SGLANG_DSV4_COMPRESS_STATE_DTYPE=float32`,
  ...).  They are set by
  `memt_sglang.runtime.device.apply_npu_bf16_environment()`; a conflicting
  pre-existing value (for example `SGLANG_OPT_FUSE_WQA_WKV=True`) is refused;
* explicit `--max-prefill-tokens` and `--max-sessions-per-rank` values should be
  chosen from the available HBM: each session costs 1.25 GiB of FP32 state per
  rank and each in-flight commit slot costs another 1.25 GiB, on top of the
  6.72 GiB BF16 memory weights per attention rank.

The legacy `--dp-size N` flag is translated to `--attn-dp-size=N` on SGLang 1.0.
The CPU policy tests are `inference/tests/test_npu_config.py` and
`inference/tests/test_torch_memory_ops.py`.

## Route C: native DeepSeek-V4 backbone + BF16 MemT memory

Route C keeps SGLang's native `DeepseekV4ForCausalLM` and its native
Ascend kernels for the backbone.  The MemT checkpoint is converted offline into
two disjoint bundles:

* `backbone/` — the 34223 target tensors under the public DeepSeek-V4 native
  weight names (43 layers, fused experts split into per-expert `w1/w2/w3`),
  dtypes preserved (BF16 / FP32 / INT32), plus a config shim (`config.json`)
  that keeps the `memt` block and drops the HF remote-code `auto_map`;
* `memory/` — the 300 original `model.layers.N.self_attn.memt.*` BF16 tensors
  (20 memory layers x 15 tensors, 6.72 GiB) in their own safetensors bundle.

The native loader never sees the memory tensors.  `memt_sglang.route_c` loads
`memory/` strictly, creates one BF16 `DeepSeekMemoryBlock` per memory layer,
attaches them as `layer.self_attn.memt`, installs the plugin
`DeepSeekMemoryHooks`, and brackets `model.forward` with
`MemoryRuntime.begin/finish`.

### 1. Convert the checkpoint (offline)

The converter only needs `torch` + `safetensors` and can run on a CPU host.
It streams shards one at a time (the 576 GB checkpoint is never loaded as a
whole) and requires about twice the checkpoint size in free disk space during
conversion (`--output-dir` staging + the source shards).

```bash
python inference/tools/route_c_convert.py \
  --source-dir /models/MemT-1.0-Flash \
  --safetensors-dir /models/MemT-1.0-Flash \
  --output-dir /models/memt-route-c \
  --reference-index /models/DeepSeek-V4-Flash/model.safetensors.index.json \
  --emit-shim-config \
  --max-shard-bytes 8589934592 \
  --max-memory-bytes 8589934592
```

`--reference-index` is optional but recommended: it checks that the 34223
weight-only targets cover the public DeepSeek-V4-Flash namespace exactly
(100%, no missing/extra).  `--index-only` (alias `--dry-run`) performs the same
mapping and coverage checks using only `index.json` and `config.json`, without
opening or writing any weights.  Add `--overwrite` to replace a non-empty
output directory, `--quiet` to silence progress logs.

A successful run exits 0 and prints `mode=convert status=ok`.  Before using the
bundle, check `conversion-report.json`:

* `status == "ok"`, `errors == []`, `counts.unmapped_source_keys == 0`;
* `counts.source_tensors_read == 1585`, `counts.backbone_output_tensors == 34223`,
  `counts.memory_output_tensors == 300`;
* `dtypes.observed_source == dtypes.expected_source` and the same for output;
* `reference.coverage == 1.0`;
* `bytes.total_output == 575961636444` and `preflight_problems == []`.

The output layout is:

```text
<output-dir>/
  backbone/      # pass this directory to SGLang as --model-path
    config.json  # route-C shim (--emit-shim-config)
    config.memt.json  # original MemT config, for provenance
    model-*.safetensors, model.safetensors.index.json
    tokenizer*.json, generation_config.json (copied from the source when present)
  memory/        # consumed only by memt_sglang.route_c
    memt.safetensors (or memt-0000N-of-0000M.safetensors)
    memt.safetensors.index.json
  conversion-report.json
```

Notes and constraints:

* `memory/` must stay outside `backbone/`: SGLang's native loader scans
  `*.safetensors` under the model path and would treat unknown memory keys as
  skipped weights.
* `backbone/` is the transformed MemT-1.0-Flash backbone (native names); it is
  **not** the public `DeepSeek-V4-Flash` checkpoint and must not be replaced by
  one.  The public checkpoint is only used as the namespace reference.
* Conversion is deterministic: the same source and options give the same
  output.  Keep `conversion-report.json` next to the bundle for provenance.
* Do not quantize `wo_a`: the memory read injection uses the BF16 `wo_a`
  projection.  The adapter refuses to mount if `attn.wo_a.weight.dtype` is not
  `bfloat16` (see [Invariants](#4-invariants)).

### 2. Mount the memory on the native model

The adapter is SGLang-agnostic: it needs a `DeepseekV4ForCausalLM`-shaped model
whose `model.layers[L].self_attn` exposes `wo_a`, `wo_b`, `n_heads`, `head_dim`,
`n_local_groups`, `o_lora_rank`, and whose `config` carries the `memt` block
from the route-C shim.

```python
from memt_sglang.route_c import install_native_memory

# `native` is a fully constructed DeepseekV4ForCausalLM whose native weights
# have already been loaded (for example by SGLang's model loader).
installation = install_native_memory(
    native,
    memory_dir="/models/memt-route-c/memory",
    max_sessions_per_rank=1,
    max_inflight_commits_per_rank=1,
)
```

After the call, `native.forward` runs the original forward inside
`MemoryRuntime.begin/finish`, and the plugin's `attn` pre-hook and `wo_b`
pre-hook inject the projected memory read.  `installation.loaded_tensors` is
300 for the real checkpoint.  `memory_tensors=` can be passed instead of
`memory_dir=` (a mapping in the original HF key namespace); pass `runtime=` to
reuse an existing `StatePool`/`MemoryRuntime`.

`load_memory_bundle()`, `build_memory_blocks()` and `load_memory_into_blocks()`
are exported separately for offline validation.

### 3. Run with the route-C external model package

Route C does not start through `memt_sglang.launch`; it runs the stock SGLang
server and swaps in one thin model subclass through SGLang's external model
package mechanism.  With
`SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models`, SGLang registers
`memt_sglang.route_c.models.deepseek_v4.DeepseekV4ForCausalLM` under the
architecture name `DeepseekV4ForCausalLM`.  The subclass keeps the native
backbone construction, quantized kernels and forward untouched and only
extends `load_weights`: after the native strict load it installs the BF16
memory blocks, hooks, FP32 `StatePool` and `MemoryRuntime`
(`install_native_memory`).

Two modes share the class:

* **C-a: native low-precision backbone + MemT memory.**  The model path is a
  config shim of a native DeepSeek-V4 checkpoint (for example the official
  `DeepSeek-V4-Flash-0731` with its FP8 dense + packed FP4 expert weights) whose
  `config.json` carries the `memt` block, and the memory tensors come from a
  directory holding only the MemT `memt-*.safetensors` shards
  (`MEMT_ROUTE_C_MEMORY_DIR`).  On A5 the native loader converts the
  checkpoint's `wo_a` to MXFP8, so the subclass intercepts the original FP8
  `wo_a.weight` / `wo_a.weight_scale_inv` pair while the stream passes through
  `super().load_weights`, dequantizes it once into a BF16 shadow and attaches
  it to the memory layer's attention as `memt_wo_a_bf16`.  The native quantized
  `wo_a` still runs the attention projection; only the memory read projection
  (`wo_a(read)` in front of `wo_b`) uses the shadow.  This is an engineering
  configuration: the official backbone weights are not MemT's trained
  backbone, so it validates the memory mounting/injection path, not MemT
  quality.
* **C-b: MemT-1.0-Flash backbone, mapped and quantized online.**  With
  `MEMT_ROUTE_C_FEED=online` the subclass feeds SGLang's weight stream through
  `memt_sglang.route_c.online_feed.feed(weights, config)`: MemT HF names are
  translated to the public native DeepSeek-V4 namespace on the fly (fused
  experts are split, no intermediate checkpoint on disk) and the 300
  `*.self_attn.memt.*` tensors are collected for the memory blocks.  Launching
  the model path as a MemT-1.0-Flash config shim with `--quantization mxfp8`
  lets the native loader quantize the BF16 backbone at load time; `wo_a` stays
  BF16 under that configuration, so no shadow is needed.

Environment variables read by the route-C model:

| Variable | Purpose |
| --- | --- |
| `SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models` | register the route-C `DeepseekV4ForCausalLM` (required) |
| `MEMT_ROUTE_C_CONFIG` | path to a JSON with the MemT `memt` block (the MemT `config.json` or the route-C shim); optional when the model's `config.json` already carries `memt` |
| `MEMT_ROUTE_C_MEMORY_DIR` | C-a: directory with only `memt*.safetensors` (and optionally `memt.safetensors.index.json`) |
| `MEMT_ROUTE_C_FEED=online` | C-b: translate the MemT HF weight stream online; default `native` (model path already in native names) |
| `MEMT_ROUTE_C_MAX_SESSIONS`, `MEMT_ROUTE_C_MAX_COMMITS` | `StatePool` slot counts (default 1 / 1) |
| `MEMT_ROUTE_C_AUTO_SESSION` | verification-only single-rank auto session runtime (commit auto-publish, query); not the production MemT control plane |
| `MEMT_ROUTE_C_EVIDENCE=1`, `MEMT_ROUTE_C_EVIDENCE_DIR` | verification-only JSONL evidence of install / plan / per-layer read / residual |

<!-- C-A-LAUNCH-COMMAND -->

### 4. Invariants

These are enforced in code, not just documented:

* **The memory read projection is BF16.**  For every memory layer the adapter
  needs either a BF16 `attn.wo_a.weight`, or a BF16 shadow passed as
  `wo_a_bf16={layer: tensor}` (shape `[n_local_groups * o_lora_rank,
  n_heads * head_dim // n_local_groups]`).  Without both it raises
  `ValueError("Route C requires attn.wo_a.weight to stay BF16 ...")`.
  The route-C model subclass builds the shadow for a quantized native
  backbone (C-a) and registers it as `attn.memt_wo_a_bf16`; the hook uses it
  for `wo_a(read)` and leaves the native quantized `wo_a` for attention.
  For online quantization keep `SGLANG_OPT_FP8_WO_A_GEMM=False` (with
  `--quantization mxfp8` the loader keeps `wo_a` BF16 anyway); for offline
  quantization exclude `wo_a` in the description.
* **Memory weights are BF16 and complete.**  The bundle loader accepts only
  `*.self_attn.memt.*` keys and rejects non-memory keys, duplicates, missing or
  unexpected tensors, and dtype/shape mismatches (no silent cast).  Loading is
  `strict=True` over all configured layers (300 tensors for the real model).
* **Memory state is FP32.**  `StatePool` allocates FP32 state: 20 layers x
  `[64, 512, 512]` per session = 1.25 GiB plus one in-flight commit slot per
  rank by default (2 slots per session at `max_sessions_per_rank=1`).
* **Eager only.**  Route C relies on the plugin's `DeepSeekMemoryHooks`, which
  have no NPU graph path.  Keep `MEMT_EXPERIMENT_*GRAPH=0`; the A5 launcher
  refuses graph/overlap switches anyway.
* **Attention TP is 1.**  The adapter rejects any memory layer whose
  attention reports `attn_tp_size != 1` (launch with
  `--attn-dp-size == --tp-size`); the hook does not shard memory heads, so the
  memory weights are replicated on every rank that runs attention.
* **No double wrapping.**  Calling `install_native_memory` twice on the same
  model raises `RuntimeError`.
* **Native loading order.**  Install after the native model has finished
  loading its weights and before the first forward.  Do not feed the converted
  `backbone/` weights to the plugin's HF weight-norm rewrite; they are already
  in native names.

## Tests

From the repository root (or with `memt-sglang` installed editable):

```bash
python -m pytest inference/tests/test_route_c_convert.py -q   # converter
python -m pytest inference/tests/test_route_c_adapter.py -q   # adapter + hooks (CPU)
python -m pytest inference/tests/test_torch_memory_ops.py -q  # eager torch writer
python -m pytest inference/tests/test_npu_config.py -q        # A5 launch/validation policy
```

Tests that need real checkpoint *metadata* (the two `index.json` files and
`config.json`, no weight shards) are skipped unless the directories exist next
to the repository.  Point them at the checkpoints with
`MEMT_MODEL_DIR=/models/MemT-1.0-Flash` and
`MEMT_REFERENCE_MODEL_DIR=/models/DeepSeek-V4-Flash` (converter tests use
`MEMT_REAL_MODEL_DIR` for the MemT directory).  The LFS-pointer refusal test
uses a synthetic checkpoint and requires no real weights.

## Verification on Ascend 950

See the validation record in the internal delivery report (kept with the
project notes).  At minimum, a route-C bring-up should check, in order:

1. converter `index-only` and real conversion report (`status=ok`, 100%
   coverage, 1585 source tensors, 34223 backbone + 300 memory outputs);
2. native model construction from `backbone/config.json` (shim accepted,
   `DeepseekV4ForCausalLM` selected);
3. all 34223 backbone weights loaded, no missing/unknown keys;
4. `attn.wo_a.weight.dtype == bfloat16`;
5. `install_native_memory` loads 300 memory tensors and mounts 20 blocks;
6. a zero-state forward (no MemT session) matches the same model without the
   adapter (zero residual);
7. with a session, the memory read is injected and the logits change as
   expected against the MemT HF reference;
8. end-to-end multi-turn commit/query through the serving control plane.

Steps 1-6 are covered by the unit tests above at the CPU/toy-model level.
Steps 7-8 require the target hardware and are reported separately.

## Known limitations

* **Session control plane.**  `install_native_memory` creates the
  `StatePool`/`MemoryRuntime` and wraps `model.forward`, but the MemT HTTP
  control routes (`/sessions`, commit/query/export) are installed by the
  plugin's `memt_sglang.runtime.http` / `runtime.hooks` for the plugin-owned
  model.  Route C through SGLang's native server has no production control
  plane yet.  The verification-only `AutoSessionRuntime`
  (`MEMT_ROUTE_C_AUTO_SESSION`) accepts `memt|<session>|<op>|<nonce>` rids on
  the normal `/generate` endpoint and auto-publishes single-shot commits so a
  single rank can test commit -> query; it has no leases, snapshots, export or
  cross-rank state and must not be treated as the production protocol.
* **Performance.**  Memory read/write uses the pure PyTorch reference
  implementation; the A5 route is a correctness bring-up, not a throughput
  result.  Backbone kernels are the native SGLang/NPU ones.
* **Quantization.**  The offline converter emits BF16/FP32/INT32 weights only.
  Two low-precision options exist: quantize the converted `backbone/`
  afterwards with the platform toolchain (for example modelslim), keeping
  `wo_a` (and compressor/indexer/gate/mHC/sinks/memory) out of the quantized
  set; or C-b, loading the MemT checkpoint stream directly with
  `--quantization mxfp8` (online load-time quantization, `wo_a` stays BF16).
  A native low-precision backbone (official FP8/FP4 checkpoint) can be used
  with the BF16 `wo_a` shadow as described for C-a, but that backbone is not
  MemT's trained one.
* **Attention fusion path.**  Verify on the target SGLang version that the NPU
  attention path does not bypass the `wo_b` module the hook is attached to;
  the CPU tests prove the hook math on a duck-typed attention module only.
* **Single node.**  The A5 bring-up targets one Ascend 950 node; multi-node and
  disaggregated serving are untested.
