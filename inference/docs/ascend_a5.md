# Ascend 950 (A5) deployment

This page is the Ascend 950 (A5) overview for MemT-1.0-Flash on SGLang 1.0.
The A5 stack is Linux with the Ascend CANN / `torch_npu` runtime and either the
`sglang` or `sglang-npu` distribution.  The `[server]` pins in
`pyproject.toml` describe the original CUDA 0.5.16 baseline; the A5 profile is
written for SGLang >= 1.0 (`require_sglang()` accepts both distributions).

Two routes are provided.  They share the same BF16 memory block
(`DeepSeekMemoryBlock`), the FP32 `StatePool` and the `DeepSeekMemoryHooks`
injection points:

| Route | Backbone | Memory weights | Launch | Status |
| --- | --- | --- | --- | --- |
| A/B (plugin-owned model) | MemT-1.0-Flash BF16, loaded by the plugin's `MemTDeepseekV4ForCausalLM` | BF16 blocks, device-neutral eager torch reference ops | `start_memt_flash_npu.sh` | A5 eager BF16 profile; CPU-tested only |
| C (native backbone + memory adapter) | SGLang's native `DeepseekV4ForCausalLM`: low-precision native checkpoint (C-a) or the MemT BF16 checkpoint mapped online (C-b) | BF16 blocks, eager torch reference ops | `start_memt_route_c_npu.sh`, see [README_ROUTE_C.md](../README_ROUTE_C.md) | **C-a and C-b verified on 8x Ascend 950DT** (mechanism); converted `backbone/` not yet run on NPU |

Detailed route-C instructions, the environment reference and the verified
C-a/C-b caveats live in [README_ROUTE_C.md](../README_ROUTE_C.md).  This page covers
the shared constraints, the A/B profile and the validation record.

Round-2 measurements (C-a full-model accuracy/performance vs baseline, BF16
backbone feasibility and the reduced-layer MXFP8-vs-BF16 comparison) are
recorded in [ascend_a5_eval_bf16.md](ascend_a5_eval_bf16.md).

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

## Route C in one paragraph

Route C keeps SGLang's native `DeepseekV4ForCausalLM`, its native loader and its
native quantized kernels, and adds only the BF16 MemT memory: a thin model
subclass (registered through
`SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models`) installs one
`DeepSeekMemoryBlock` per memory layer (20 layers, 300 BF16 tensors, 6.72 GiB)
after the native weight load and brackets `model.forward` with
`MemoryRuntime.begin/finish`.  The memory read is projected with a BF16 `wo_a`
matrix and added in front of `wo_b`; if the native backbone keeps `wo_a`
quantized (the official A5 FP8 checkpoint is repacked to MXFP8), the wrapper
builds a BF16 **shadow of the dequantized checkpoint `wo_a`** for the memory
read only while the native attention keeps its quantized weight.

Two low-precision modes and one offline path are described in
[README_ROUTE_C.md](../README_ROUTE_C.md):

| Mode | Backbone | Memory source | Status |
| --- | --- | --- | --- |
| C-a | official native checkpoint + config shim (`memt` block), e.g. DeepSeek-V4-Flash-0731 FP8 dense + FP4 experts, `--quantization fp8` | directory holding only the `memt-*.safetensors` shards | **verified on 8x Ascend 950DT (2026-12-26)** |
| C-b | MemT-1.0-Flash BF16 checkpoint streamed in place, `MEMT_ROUTE_C_FEED=online`, `--quantization mxfp8` | 300 memory tensors split out of the same stream | **verified on 8x Ascend 950DT (2026-12-26; mechanism only)** |
| converted `backbone/` | `tools/route_c_convert.py` output (34223 native-named tensors + config shim) | `memory/` bundle | converter CPU-tested; end-to-end not yet run on NPU |

Tools:

* `inference/tools/route_c_convert.py` — offline converter MemT HF checkpoint to
  a native-named `backbone/` plus a separate `memory/` bundle (streaming; full
  procedure in the converter docstring and README_ROUTE_C.md).
* `inference/tools/route_c_native_shim.py` — builds the C-a config shim:
  native `config.json` + the MemT `memt` block, with every other native
  checkpoint entry linked (or copied with `--copy`) into the shim directory.
  Standard library only.
* `inference/start_memt_route_c_npu.sh` — the A5 launch profile (A5 recipe,
  route-C environment variables; `MEMT_ROUTE_C_FEED=native` for C-a, `online`
  for C-b; `MEMT_ROUTE_C_TOKENIZER_PATH` passes `--tokenizer-path` for the C-b
  shim; `MEMT_ROUTE_C_DEFER_INSTALL` defaults to 1 only for the online feed).
* `inference/memt_sglang/route_c/` — `adapter` (strict memory loading, mount,
  hooks, StatePool), `models` (SGLang external model package), `wo_a` (BF16
  shadow capture/dequantization), `online_feed` (C-b name mapping),
  `autopilot` + `evidence` (verification-only session/JSONL helpers).

### Invariants enforced by the route-C code

* **The memory read projection is BF16.**  For every memory layer the adapter
  needs either a BF16 `attn.wo_a.weight`, or a BF16 shadow passed as
  `wo_a_bf16={layer: tensor}` (shape `[n_local_groups * o_lora_rank,
  n_heads * head_dim // n_local_groups]`).  Without both it raises
  `ValueError("Route C requires attn.wo_a.weight to stay BF16 ...")`.  The
  route-C model subclass builds the shadow for a quantized native backbone
  (C-a) and registers it as the non-persistent buffer `attn.memt_wo_a_bf16`;
  the hook uses it for `wo_a(read)` and leaves the native quantized `wo_a` for
  attention.  With `--quantization mxfp8` the loader keeps `wo_a` BF16, so C-b
  needs no shadow.  For offline quantization exclude `wo_a` in the description;
  for online quantization keep `SGLANG_OPT_FP8_WO_A_GEMM=False`.
* **Memory weights are BF16 and complete.**  The bundle loader accepts only
  `*.self_attn.memt.*` keys and rejects non-memory keys, duplicates, missing or
  unexpected tensors, and dtype/shape mismatches (no silent cast).  Loading is
  `strict=True` over all configured layers (300 tensors for the real model).
* **Memory state is FP32.**  `StatePool` allocates FP32 state: 20 layers x
  `[64, 512, 512]` per session = 1.25 GiB plus one in-flight commit slot per
  rank by default (2 slots per rank at `max_sessions_per_rank=1`;
  2,684,354,560 bytes per rank).
* **Eager only.**  Route C relies on the plugin's `DeepSeekMemoryHooks`, which
  have no NPU graph path.  Keep `MEMT_EXPERIMENT_*GRAPH=0` and launch SGLang
  with `--disable-decode-cuda-graph --disable-prefill-cuda-graph`.
* **Attention TP is 1.**  The adapter rejects any memory layer whose
  attention reports `attn_tp_size != 1` (launch with
  `--attn-dp-size == --tp-size`); the hook does not shard memory heads, so the
  memory weights are replicated on every rank that runs attention.
* **No double wrapping.**  Calling `install_native_memory` twice on the same
  model raises `RuntimeError`; a native weight reload after installation is
  delegated to the native loader only (the memory blocks are frozen BF16).
* **Native loading order.**  Install after the native model has finished
  loading its weights and before the first forward.  Do not feed the converted
  `backbone/` weights to the plugin's HF weight-norm rewrite; they are already
  in native names.
* **Deferred install for online MXFP8.**  For `MEMT_ROUTE_C_FEED=online` the
  wrapper defaults `MEMT_ROUTE_C_DEFER_INSTALL=1`: `load_weights` only keeps
  the 300 memory tensors and the first `forward` calls `install_native_memory`
  before dispatching through the bracketed wrapper.  This lets SGLang's
  `DefaultModelLoader.postprocess_weights` quantize the BF16 staging weights
  (online MXFP8) before the 6.72 GiB memory weights + 2.5 GiB FP32 StatePool
  occupy HBM; installing at the end of `load_weights` OOM'd a 96 GiB A5 die at
  90.63 GiB allocated.  C-a (native feed) keeps the immediate install.

## Tests

From the repository root (or with `memt-sglang` installed editable):

```bash
python -m pytest inference/tests/test_route_c_convert.py -q      # converter
python -m pytest inference/tests/test_route_c_adapter.py -q      # adapter + hooks (CPU)
python -m pytest inference/tests/test_route_c_autopilot.py -q    # wo_a shadow + auto session
python -m pytest inference/tests/test_route_c_online_feed.py -q  # C-b name mapping
python -m pytest inference/tests/test_route_c_native_shim.py -q  # C-a config shim helper
python -m pytest inference/tests/test_torch_memory_ops.py -q     # eager torch writer
python -m pytest inference/tests/test_npu_config.py -q           # A/B launch/validation policy
```

Tests that need real checkpoint *metadata* (the two `index.json` files and
`config.json`, no weight shards) are skipped unless the directories exist next
to the repository.  Point them at the checkpoints with
`MEMT_MODEL_DIR=/models/MemT-1.0-Flash` and
`MEMT_REFERENCE_MODEL_DIR=/models/DeepSeek-V4-Flash` (converter tests use
`MEMT_REAL_MODEL_DIR` for the MemT directory).  The LFS-pointer refusal test
uses a synthetic checkpoint and requires no real weights.

## Validation record on Ascend 950 (2026-12-26)

Environment of the recorded runs: one node with 8x Ascend 950DT (96 GiB HBM per
card), CANN 9.3.0.P250, `torch 2.13.0+cpu`, `torch_npu 2.13.0.post1`, Python
3.12.16, SGLang `1.0.2.dev826+g85f2e2f55` (the Ascend image
`lmsysorg/sglang:cann9.3.0.P250-950-20261224`), 384 host CPUs, 1.3 TB host RAM.
Both runs used `--tp-size 8 --attn-dp-size 8 --enable-dp-lm-head
--moe-a2a-backend ascend_ops`, graphs disabled and `MEMT_MEMORY_OPS=torch`
(eager torch memory ops); C-a used `--quantization fp8` with the official
checkpoint and C-b used `--quantization mxfp8` over the MemT BF16 checkpoint.
Full commands, logs and the evidence JSONL are kept in the internal delivery
notes (`memt-a5-adapt/docs/35-route-c-a5-validation.md`,
`memt-a5-adapt/notes/remote-route-c-integration.md`, `remote-cb.md`; artifacts
`memt-a5-adapt/artifacts/route-c-ca-a5-69/` and `route-c-cb-a5-69/`).

**C-a: official DeepSeek-V4-Flash-0731 backbone (FP8 dense + FP4 experts,
48 shards) + the 300 BF16 memory tensors of MemT-1.0-Flash — PASS.**

* All 8 ranks loaded the native checkpoint, built the route-C model and
  installed the memory: 300 memory tensors, 20 blocks (layers 4, 6, ..., 42),
  StatePool 2,684,354,560 bytes (2 x 1.25 GiB) per rank on `npu:0..7`.
* Native `wo_a` at install time was `torch.float8_e4m3fn`
  (`use_npu_arch35_mxfp8_wo_a=True`, quant_config `fp8`) with an F8_E8M0
  `[64, 32]` block scale; a BF16 shadow `[8192, 4096]` was built for all 20
  memory layers from the checkpoint FP8 weight + scale pair.
* The server started and served `/generate`.  A zero-state query
  (`rid=memt|rc|query|q0`) read exactly zero from all 20 layers and produced the
  **same ids and per-token logprobs as a plain non-MemT request** (max diff
  0.0).
* `memt|rc|commit:16|c1` wrote a non-zero state in all 20 layers (per-layer
  absmax up to 11.98) and auto-published it.  The following query read non-zero
  from all 20 layers and added a residual in front of `wo_b` on all 20 layers
  (max `delta_absmax` 6.176; 260 non-zero injection events in rank 0's
  evidence); its generated ids/logprobs differed from the zero-state query.  A
  second commit changed the output again.
* Boundaries of this result: the backbone is the **official** 0731 checkpoint,
  not MemT's trained backbone, so this verifies memory mounting, read/write and
  injection on A5 — not MemT model quality or accuracy.  Requests were routed
  to DP rank 0 only (ranks 1-7 show zero reads).  The session control was the
  verification-only `AutoSessionRuntime` (single rank, single-shot
  auto-publish, no leases/HTTP control/snapshots/cross-rank state).  One
  successful run was recorded; no concurrency, long-run or restart testing.
  A 32-token greedy text prompt showed near-tie ordering differences from a
  stored baseline; native outputs already vary across DP ranks (eager vs
  graph), and non-MemT / zero-state forwards had exactly zero memory delta —
  this is not an accuracy claim.

**C-b: MemT-1.0-Flash BF16 backbone read in place, mapped online to native
names, quantized at load time with `--quantization mxfp8`, plus the same 300
BF16 memory tensors — PASS (mechanism).**

* Launch profile: the converter's native shim config for MemT-1.0-Flash
  (`architectures=["DeepseekV4ForCausalLM"]`, `model_type=deepseek_v4`,
  top-level `memt`, no `quantization_config`, `expert_dtype=bf16`) with
  shard/index/tokenizer symlinks into the MemT checkpoint;
  `MEMT_ROUTE_C_FEED=online`, `--quantization mxfp8`,
  `SGLANG_DSV4_FP4_EXPERTS=0`, `SGLANG_DSV4_FP4_DEQUANT=0`,
  `SGLANG_OPT_FP8_WO_A_GEMM=False`, `SGLANG_OPT_FUSE_WQA_WKV=0`,
  `--moe-runner-backend auto`, `--mem-fraction-static 0.60`,
  `--max-running-requests 8`.
* Tokenizer: the MemT `tokenizer_config.json` declares the custom
  `MemTDeepseekTokenizer` through `auto_map: modeling_memt.MemTDeepseekTokenizer`
  (remote code not present in the shim), so the first launch failed in
  `init_tokenizer` with `OSError ... modeling_memt.py` before any weight load.
  Passing `--tokenizer-path /models/DeepSeek-V4-Flash-0731` (same 129280-token
  vocab) fixed it; the generic script passes it when
  `MEMT_ROUTE_C_TOKENIZER_PATH` is set.  C-b used the official 0731 tokenizer,
  not the MemT custom tokenizer class.
* HBM: installing the 6.72 GiB memory weights + 2.5 GiB FP32 StatePool at the
  end of `load_weights` (before `DefaultModelLoader.postprocess_weights`) left
  a 96 GiB A5 die at 90.63 GiB allocated and OOM'd inside
  `NPUMXFP8OnlineMoEMethod` (`npu_format_cast`, 512 MiB request).  For
  `MEMT_ROUTE_C_FEED=online` the wrapper now defaults
  `MEMT_ROUTE_C_DEFER_INSTALL=1`: `load_weights` only keeps the 300 memory
  tensors and the first `forward` calls `install_native_memory` before
  dispatching through the bracketed wrapper.  C-a keeps the immediate install.
* With the fix: weight load + online mapping + MXFP8 post-processing took
  ~24.5 s; all 8 ranks log `DEFERRED memory install until first forward
  (online feed; memory_tensors=300)` and then `INSTALLED memory tensors=300
  layers=20 wo_a_dtype=torch.bfloat16 shadow=None(0 layers, None)
  use_npu_arch35_mxfp8_wo_a=False quant_config=mxfp8
  runtime=AutoSessionRuntime pool_bytes=2684354560 device=npu:0..7`.  HBM after
  install was ~74 GiB/card; the server became ready at 04:56:43 and served.
* r0 evidence (1707 lines): `mem_read` 360, non-zero 260 (max 7.59375);
  `inject` 620, non-zero delta 260 (max delta 6.904296875); all finite.
  Ranks 1-7: zero memory delta (requests routed to DP rank 0).  r7's `install`
  evidence line is missing because the evidence directory was cleaned between
  its first forward and later traffic; the server log still has its `npu:7`
  INSTALLED line and r7's later events are present (zero delta).
* Requests: `q0` `[320,62,80,5809]` identical to a plain stock request (ids and
  per-token logprobs, max diff 0.0); `commit:16` auto-published; `q1`
  `[201,1718,5333,1018]` (max logprob diff 1.755); a second commit changed the
  logprobs again (max diff 0.805 vs q1; ids unchanged).
* Boundaries: mechanism only — no accuracy/quality evaluation of the online
  MXFP8 path; single session and short prompts; one successful run after two
  failed launches (tokenizer path, then OOM); verification-only
  `AutoSessionRuntime`; only DP rank 0 hit; graphs disabled;
  `MEMT_MEMORY_OPS=torch`.

**Memory block NPU smoke (eager torch fallback) — PASS.**  On the same node,
one `DeepSeekMemoryBlock` (layer 4, real BF16 weights loaded from the MemT
shards) ran commit / query / multi-sample packed forward on `npu:0` with
random FP32 state and hidden inputs.  Outputs and state were finite, the initial
state was unchanged by commit, state was updated by commit, query did not
write state, and CPU-vs-NPU relative L2 was 0.49%-1.11% (cosine ~1) on BF16
outputs/states — within the expected BF16 tolerance.  This covers the memory
module only (not attention injection); see the internal
`memt-a5-adapt/notes/remote-memory-smoke.md`.

**Not verified yet / pending:**

* **Converted MemT `backbone/`** end-to-end on NPU: the offline converter is
  CPU-tested (index-only mapping: 1585 source tensors -> 34223 backbone targets
  + 300 memory tensors, 100% coverage of the public weight-only namespace) but
  the converted backbone has not been run on A5.
* **Accuracy / quality.** Round 2 measured C-a (official backbone + BF16
  memory) against the native baseline and it did **not** pass the POC-like
  thresholds in the current configuration (input logprob rel L2 5.90%, output
  common-prefix 14.73%, token agreement 26.17%); see
  [ascend_a5_eval_bf16.md](ascend_a5_eval_bf16.md).  C-b full-model
  accuracy/performance was not measured; the reduced-layer MXFP8-vs-BF16
  comparison is a feasibility check only.  No LoCoMo/MemoryAgentBench
  evaluation was run.
* Production control plane, graph capture, concurrency, multi-session and
  cross-rank state; performance on A5.

## Known limitations

* **Session control plane.**  `install_native_memory` creates the
  `StatePool`/`MemoryRuntime` and wraps `model.forward`, but the MemT HTTP
  control routes (`/sessions`, commit/query/export) are installed by the
  plugin's `memt_sglang.runtime.http` / `runtime.hooks` for the plugin-owned
  model.  Route C through SGLang's native server has no production control
  plane yet.  The verification-only `AutoSessionRuntime`
  (`MEMT_ROUTE_C_AUTO_SESSION`, default 1 in the wrapper) accepts
  `memt|<session>|<op>|<nonce>` rids on the normal `/generate` endpoint and
  auto-publishes single-shot commits so a single rank can test commit ->
  query; it has no leases, snapshots, export or cross-rank state and must not
  be treated as the production protocol.  Set `MEMT_ROUTE_C_AUTO_SESSION=0`
  for plain `MemoryRuntime` semantics.
* **Performance.**  Memory read/write uses the pure PyTorch reference
  implementation (`MEMT_MEMORY_OPS=torch` on A5); the A5 route is a correctness
  bring-up, not a throughput result.  Backbone kernels are the native
  SGLang/NPU ones.  Short-prompt timings in the record (query 1.45-1.54 s,
  commit 1.05 s incl. queueing/JIT) are not production numbers.
* **Quantization.**  The offline converter emits BF16/FP32/INT32 weights only.
  Two low-precision options exist: quantize the converted `backbone/`
  afterwards with the platform toolchain (for example modelslim), keeping
  `wo_a` (and compressor/indexer/gate/mHC/sinks/memory) out of the quantized
  set; or C-b, loading the MemT checkpoint stream directly with
  `--quantization mxfp8` (online load-time quantization, `wo_a` stays BF16).
  C-b has been run on 8x Ascend 950DT (mechanism only; no accuracy evaluation).
  A native low-precision backbone (official FP8/FP4 checkpoint) can be used
  with the BF16 `wo_a` shadow as described for C-a, but that backbone is not
  MemT's trained one.
* **Attention fusion path.**  The C-a and C-b runs prove the `wo_b` hook fires
  on the A5 DP8 path (official FP8/FP4 checkpoint and the online-MXFP8 MemT
  checkpoint).  Any different attention backend, fusion setting or SGLang
  version should re-check that the injection still lands in front of `wo_b`
  (evidence: `inject.delta_absmax > 0`).
* **Single node.**  The A5 bring-up targets one Ascend 950 node; multi-node and
  disaggregated serving are untested.
