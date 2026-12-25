# Route C on Ascend A5: native DeepSeek-V4 backbone + BF16 MemT memory

Route C mounts the MemT-1.0-Flash **memory module** (300 BF16 tensors, 20 layers
4,6,...,42) on SGLang's native `DeepseekV4ForCausalLM`, keeping the native
backbone loader, quantization kernels and forward path.  `wo_a` must be readable
as BF16 for the memory read projection; if the native checkpoint keeps `wo_a`
quantized (e.g. the official DeepSeek-V4-Flash-0731 FP8 checkpoint, which A5
repacks into MXFP8 via `use_npu_arch35_mxfp8_wo_a`), the wrapper keeps a BF16
**shadow** of the dequantized checkpoint matrix for the memory read only.  The
native attention projection keeps using its quantized weight.

## Modes

| Mode | Backbone weights | CLI | Memory source | Status |
| --- | --- | --- | --- | --- |
| C-a native | Official DeepSeek-V4-Flash-0731 (FP8 block-128 dense + FP4 experts) + `/memt` config block | `--quantization fp8` (from config) | dir with only the two `memt-*.safetensors` shards | **Verified on 69, 8×Ascend950DT** (2026-12-26) |
| C-b online | MemT-1.0-Flash BF16 checkpoint read in place via a shim, mapped to native names in `load_weights` | `--quantization mxfp8 --moe-runner-backend auto|ascend` | 300 `*.self_attn.memt.*` tensors split from the same stream | **Verified on 69, 8×Ascend950DT** (2026-12-26; mechanism only) |
| Converted MemT `backbone/` | `inference/tools/route_c_convert.py` output | native loader | memory bundle | Converter CPU-tested; not yet run end-to-end on NPU |

Both modes are selected with SGLang's external model package mechanism:

```bash
export SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models   # registers DeepseekV4ForCausalLM wrapper
export PYTHONPATH=<repo>/inference:${PYTHONPATH:-}
```

No SGLang source file is patched.  `memt_sglang.launch` remains the launcher for
the plugin's own `model_type=memt_deepseek_v4` path; route C is launched directly
with `python -m sglang.launch_server` / `sglang serve`.

## C-a launch (Ascend A5, inside the SGLang container)

1. Build a shim directory: copy the official `config.json`, add the top-level
   `"memt"` block from `MemT-1.0-Flash/config.json` (keep
   `architectures=["DeepseekV4ForCausalLM"]`, `model_type="deepseek_v4"` and the
   original `quantization_config`), and symlink everything else from the
   checkpoint.  Do not modify the original checkpoint.  `tools/route_c_native_shim.py`
   does this in one step (standard library only; `--copy` copies instead of
   symlinking):

   ```bash
   python inference/tools/route_c_native_shim.py \
     --native-model /models/DeepSeek-V4-Flash-0731 \
     --memt-config /models/MemT-1.0-Flash/config.json \
     --output-dir /models/route-c/model-ca
   ```
2. Create a memory directory containing **only** symlinks to
   `memt-00001-of-00002.safetensors` and `memt-00002-of-00002.safetensors`.
3. Run:

```bash
MEMT_ROUTE_C_MODEL=/path/to/model-ca \
MEMT_ROUTE_C_MEMORY_DIR=/path/to/memory \
MEMT_ROUTE_C_CONFIG=/path/to/MemT-1.0-Flash/config.json \
MEMT_ROUTE_C_CODE=/path/to/repo/inference \
bash start_memt_route_c_npu.sh
```

`start_memt_route_c_npu.sh` carries the known-good A5 DP8 recipe (attn TP = 1,
`--tp-size 8 --attn-dp-size 8 --enable-dp-lm-head`, `--moe-a2a-backend ascend_ops`,
graphs disabled for the first eager verification, `MEMT_MEMORY_OPS=torch`), sets
`MEMT_ROUTE_C_FEED=native`, `SGLANG_OPT_FP8_WO_A_GEMM=False`,
`SGLANG_OPT_FUSE_WQA_WKV=0` and the `MEMT_ROUTE_C_*` variables.  Override paths,
port, HBM fraction and quantization via the `MEMT_ROUTE_C_*` environment
variables documented at the top of the script.

For C-b the shim's `config.json` is the converter's native shim (architectures
`["DeepseekV4ForCausalLM"]`, model_type `deepseek_v4`, flat MemT geometry plus
the `memt` block) and the shard/index/tokenizer files are symlinks into
`MemT-1.0-Flash`.  **The MemT `tokenizer_config.json` declares the custom
`MemTDeepseekTokenizer` via `auto_map: modeling_memt.MemTDeepseekTokenizer`**,
which is not present in the shim; either pass
`--tokenizer-path /path/to/DeepSeek-V4-Flash-0731` (same 129280 vocab; this is
what the 69 run used and what `start_memt_route_c_npu.sh` does when
`MEMT_ROUTE_C_TOKENIZER_PATH` is set) or symlink `modeling_memt.py` into the
shim.  Without this SGLang fails in `init_tokenizer` with
`does not appear to have a file named modeling_memt.py` before any weight is
loaded.

## Environment reference

| Variable | Meaning |
| --- | --- |
| `MEMT_ROUTE_C_CONFIG` | Path to MemT `config.json` (or shim config) with the `memt` geometry block. |
| `MEMT_ROUTE_C_MEMORY_DIR` | Dir with only the memory shards (C-a); loaded strictly through `route_c.adapter.load_memory_bundle`. |
| `MEMT_ROUTE_C_FEED` | `native` (C-a: native checkpoint loader) or `online` (C-b: `route_c.online_feed.feed` maps the MemT HF stream to native names and splits out the 300 memory tensors). |
| `MEMT_ROUTE_C_DEFER_INSTALL` | Defaults to `1` for `MEMT_ROUTE_C_FEED=online`: memory blocks/StatePool are installed on the **first forward**, after `DefaultModelLoader.postprocess_weights` has quantized the BF16 staging weights. Required for C-b: installing the 6.7 GiB memory weights + 2.5 GiB FP32 pool before online MXFP8 post-processing left a 96 GiB A5 die at 90.6 GiB allocated and OOM'd inside `npu_format_cast`. C-a keeps the immediate install path (unchanged). |
| `MEMT_ROUTE_C_AUTO_SESSION` | **Verification only** (default 1): worker-side `AutoSessionRuntime` makes `memt\|<session>\|<op>\|<nonce>` rids usable on the native server: lazily creates the session, auto-opens and auto-publishes a single-shot commit transaction, and retires query records. Not the plugin's production lease/HTTP control protocol. |
| `MEMT_ROUTE_C_EVIDENCE` / `MEMT_ROUTE_C_EVIDENCE_DIR` | **Verification only**: JSONL evidence of install, plans, per-layer reads and the residual added in front of `wo_b`. |
| `MEMT_ROUTE_C_MAX_SESSIONS` / `_MAX_COMMITS` | FP32 StatePool slots per rank (defaults 1/1 → 2×1.25 GiB/rank). |
| `MEMT_ROUTE_C_FEED=online` extras | `--quantization mxfp8`, `SGLANG_DSV4_FP4_EXPERTS=0`, `SGLANG_DSV4_FP4_DEQUANT=0`, `--moe-runner-backend auto`; **wo_a stays BF16**, so no shadow is built. |

## What was verified (69, 8×Ascend950DT, 2026-12-26)

- All 8 ranks loaded the native checkpoint and installed **300 memory tensors /
  20 memory blocks** (`DeepSeekMemoryBlock`, BF16 weights, FP32 StatePool
  2,684,354,560 bytes/rank); server started and served.
- Native `wo_a` at install time: `torch.float8_e4m3fn` with F8_E8M0 `[64,32]`
  block scale, `use_npu_arch35_mxfp8_wo_a=True`; a BF16 shadow `[8192,4096]` was
  built for all 20 memory layers from the checkpoint FP8 weight/scale pair.
- A zero-state `memt|rc|query|q0` request read exactly zero from all 20 layers
  and produced the **same ids and logprobs as a plain non-MemT request**.
- `memt|rc|commit:16|c1` wrote a non-zero state in all 20 layers (layer absmax up
  to 11.98) and auto-published it; the following query read non-zero from all 20
  layers and added a residual in front of `wo_b` on all 20 layers (max
  `delta_absmax` 6.176); its generated ids/logprobs differed from the zero-state
  query. A second commit changed the output again.
- Caveat: a 32-token greedy text prompt on this server differed from the
  stored baseline output in near-tie country ordering; native outputs already
  differ across DP ranks (rank 7 matched the baseline's first 12 tokens, ranks
  0–6 did not), while non-MemT / zero-state forwards had exactly zero memory
  delta. This is native numeric variation (DP rank, eager vs graph), not a
  memory effect, and is not an accuracy claim.

### C-b (MemT-1.0-Flash BF16 checkpoint read in place -> online `--quantization mxfp8`)

- Startup with `--tokenizer-path /home/weights/DeepSeek-V4-Flash-0731`: weight
  load + online name mapping + MXFP8 post-processing finished in ~24.5 s
  (`load_weight=24.49`); no weight is written to disk.
- Before the fix, memory was installed at the end of `load_weights` (7.2 GiB
  memory blocks + 2.5 GiB StatePool per rank); the MXFP8 online post-process
  then OOM'd at 90.63 GiB allocated on a 91.75 GiB-usable die
  (`npu_format_cast` in `NPUMXFP8OnlineMoEMethod`).  With deferred install
  (`MEMT_ROUTE_C_DEFER_INSTALL=1`, default for online) the first forward
  installed on all 8 ranks:
  `INSTALLED memory tensors=300 layers=20 wo_a_dtype=torch.bfloat16 shadow=None(0 layers, None) use_npu_arch35_mxfp8_wo_a=False quant_config=mxfp8 runtime=AutoSessionRuntime pool_bytes=2684354560` (device `npu:0..7`).
  HBM after install was ~74 GiB/card; server became ready and generated.
- r0 evidence: `mem_read` 360 events, 260 non-zero, max absmax 7.59375;
  `inject` 620 events, 260 non-zero delta, max delta 6.904296875, all finite.
  Other ranks had zero memory delta (requests pinned to DP rank 0).
- Requests: `q0` (zero-state query, 12-token prompt, greedy 4) =
  `[320,62,80,5809]`, **identical to a plain stock non-MemT request** (ids and
  per-token logprobs, max abs diff 0.0); `commit:16` c1 auto-published;
  `q1` = `[201,1718,5333,1018]` (different ids; max logprob diff 1.755);
  a second commit c2 changed logprobs again (max diff 0.805 vs q1, ids same).
- Caveat: same as C-a, this is a mechanism verification of the MemT-own
  backbone online-quantized to MXFP8 on A5.  No accuracy/benchmark evaluation,
  no performance claim, no production session control plane (verification-only
  `AutoSessionRuntime`), graphs disabled.  r7's `install` evidence line is
  missing because the evidence directory was cleaned between r7's earlier
  first forward and later traffic; the server log still shows its INSTALLED
  line and r7's later `attn`/`inject` events are present (all zero delta).

See `memt-a5-adapt/notes/remote-route-c-integration.md` (C-a) and
`memt-a5-adapt/notes/remote-cb.md` (C-b) for the full commands, logs and
caveats.

### Round 2: accuracy/performance and BF16 feasibility

A second run on the same 8x Ascend 950DT node measured:

* **C-a full-model accuracy vs native baseline** (8 prompts, greedy 32 tokens):
  prompt ids 8/8 equal; greedy outputs fully equal on only 1/8 prompts; token
  agreement 26.17%; input logprob rel L2 5.90%; output common-prefix logprob
  rel L2 14.73% — **does not pass the POC-like thresholds** (logprob rel L2
  < 5%, token agreement >= 99%) in the current configuration.
* **C-a performance vs baseline**: short 0.793 -> 8.709 s, medium 2.226 ->
  18.034 s, concurrency-4 aggregate 104.4 -> 3.664 tok/s (graphs disabled,
  pure-torch memory ops, serial admission; not a production configuration).
* **BF16 backbone**: full 43-layer BF16 + memory is estimated at 87.41 GiB/rank
  and is **not feasible** on 8x96 GiB; a reduced 5-layer BF16 + memory run
  **passed** as a feasibility check (load 3.68-4.07 s, 15 tensors / 1 layer,
  `wo_a` BF16, shadow 0, max inject delta 1.368); a reduced-layer MXFP8 vs
  BF16 comparison showed token agreement 34.375% and logprob rel L2 0.6866
  (not a full-model accuracy result).

Full numbers, method and boundaries: [docs/ascend_a5_eval_bf16.md](docs/ascend_a5_eval_bf16.md).
