#!/bin/bash
# Route C C-a: native low-precision DeepSeek-V4 backbone + BF16 MemT memory.
#
# Run this INSIDE the SGLang Ascend A5 container (the official
# lmsysorg/sglang:cann9.3.0.P250-950-... image ships SGLang at
# /sgl-workspace/sglang). Required inputs:
#
#   MEMT_ROUTE_C_MODEL       model dir (shim config.json with a top-level "memt"
#                            block + symlinks to the native checkpoint shards), OR
#                            the original native checkpoint together with
#                            MEMT_ROUTE_C_CONFIG pointing at the MemT config.json
#   MEMT_ROUTE_C_MEMORY_DIR  directory containing ONLY the MemT memory shards
#                            (memt-00001/00002-of-00002.safetensors)
#   MEMT_ROUTE_C_CONFIG      MemT-1.0-Flash/config.json (source of memory geometry)
#   MEMT_ROUTE_C_CODE        this repo's inference/ directory (for PYTHONPATH)
#
# The wrapper (memt_sglang.route_c.models.DeepseekV4ForCausalLM) is selected via
# SGLANG_EXTERNAL_MODEL_PACKAGE; the sglang source tree is not modified.  For an
# official A5 FP8 checkpoint the native loader quantizes wo_a to MXFP8, so the
# wrapper keeps a BF16 shadow of the dequantized checkpoint wo_a for the memory
# read projection.  C-b (online `--quantization mxfp8` over the MemT BF16 shards)
# sets MEMT_ROUTE_C_FEED=online and needs no shadow; see the notes for details.
#
# Verification-only knobs (defaults below):
#   MEMT_ROUTE_C_AUTO_SESSION=1  auto session/transaction control for memt rids
#   MEMT_ROUTE_C_EVIDENCE=1      JSONL evidence directory (MEMT_ROUTE_C_EVIDENCE_DIR)
set -euo pipefail

: "${MEMT_ROUTE_C_MODEL:?set MEMT_ROUTE_C_MODEL to the model/shim directory}"
: "${MEMT_ROUTE_C_MEMORY_DIR:?set MEMT_ROUTE_C_MEMORY_DIR to the dir with only memt shards}"
: "${MEMT_ROUTE_C_CONFIG:?set MEMT_ROUTE_C_CONFIG to the MemT config.json}"
MEMT_ROUTE_C_CODE="${MEMT_ROUTE_C_CODE:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PORT="${MEMT_ROUTE_C_PORT:-30020}"
TP_SIZE="${MEMT_ROUTE_C_TP_SIZE:-8}"
ATTN_DP_SIZE="${MEMT_ROUTE_C_ATTN_DP_SIZE:-$TP_SIZE}"
MEM_FRAC="${MEMT_ROUTE_C_MEM_FRACTION:-0.60}"
MAX_RUNNING="${MEMT_ROUTE_C_MAX_RUNNING:-8}"
QUANTIZATION="${MEMT_ROUTE_C_QUANTIZATION:-fp8}"   # C-a native: fp8 (from config); C-b: mxfp8
TOKENIZER_PATH="${MEMT_ROUTE_C_TOKENIZER_PATH:-}" # C-b shim: official 0731 tokenizer (shim lacks modeling_memt.py)

export ASCEND_USE_FIA=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export INF_NAN_MODE_FORCE_DISABLE="${INF_NAN_MODE_FORCE_DISABLE:-1}"
export SGLANG_DEFAULT_THINKING="${SGLANG_DEFAULT_THINKING:-1}"
export SGLANG_DSV4_REASONING_EFFORT="${SGLANG_DSV4_REASONING_EFFORT:-max}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-2048}"
export HCCL_INTRA_DMA_ENABLE="${HCCL_INTRA_DMA_ENABLE:-1}"
export IS_DEEPSEEK_V4="${IS_DEEPSEEK_V4:-1}"
export USE_FUSED_HC_PRE_ASCENDC="${USE_FUSED_HC_PRE_ASCENDC:-1}"
export SGLANG_DSV4_NPU_FUSED_COMPRESSOR="${SGLANG_DSV4_NPU_FUSED_COMPRESSOR:-1}"
export SGLANG_DSV4_NPU_FUSED_COMPRESSOR_PREFILL="${SGLANG_DSV4_NPU_FUSED_COMPRESSOR_PREFILL:-1}"
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
export SGLANG_NPU_USE_MULTI_STREAM="${SGLANG_NPU_USE_MULTI_STREAM:-1}"
export USE_NPU_MOE_GATING_TOP_K="${USE_NPU_MOE_GATING_TOP_K:-1}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-1}"
export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
# C-b (online mxfp8 over MemT BF16 experts) sets these to 0; C-a native uses FP4 experts.
export SGLANG_DSV4_FP4_EXPERTS="${SGLANG_DSV4_FP4_EXPERTS:-True}"

# ---- route C ----
export PYTHONPATH="${MEMT_ROUTE_C_CODE}:${PYTHONPATH:-}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=memt_sglang.route_c.models
export MEMT_ROUTE_C_FEED="${MEMT_ROUTE_C_FEED:-native}"
export MEMT_ROUTE_C_CONFIG
export MEMT_ROUTE_C_MEMORY_DIR
export MEMT_ROUTE_C_AUTO_SESSION="${MEMT_ROUTE_C_AUTO_SESSION:-1}"
export MEMT_ROUTE_C_EVIDENCE="${MEMT_ROUTE_C_EVIDENCE:-1}"
export MEMT_ROUTE_C_EVIDENCE_DIR="${MEMT_ROUTE_C_EVIDENCE_DIR:-${MEMT_ROUTE_C_MODEL%/}/../route_c_evidence}"
export MEMT_ROUTE_C_MAX_SESSIONS="${MEMT_ROUTE_C_MAX_SESSIONS:-1}"
export MEMT_ROUTE_C_MAX_COMMITS="${MEMT_ROUTE_C_MAX_COMMITS:-1}"
# online feed installs memory on the first forward (after MXFP8 post-process);
# see README_ROUTE_C.md.  native/C-a keeps the immediate install.
export MEMT_ROUTE_C_DEFER_INSTALL="${MEMT_ROUTE_C_DEFER_INSTALL:-$([ "$MEMT_ROUTE_C_FEED" = online ] && echo 1 || echo 0)}"
export MEMT_MEMORY_OPS="${MEMT_MEMORY_OPS:-torch}"
export MEMT_EXPERIMENT_PREFILL_GRAPH=0
export MEMT_EXPERIMENT_DECODE_GRAPH=0
export MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH=0
export MEMT_EXPERIMENT_SLOT_READ=0
export MEMT_EXPERIMENT_PADDED_DECODE_QUERY=0
export MEMT_EXPERIMENT_METADATA_CACHE=1

cd /sgl-workspace/sglang
exec python -m sglang.launch_server \
  --model-path "$MEMT_ROUTE_C_MODEL" \
  ${TOKENIZER_PATH:+--tokenizer-path "$TOKENIZER_PATH"} \
  --host "${MEMT_ROUTE_C_HOST:-0.0.0.0}" --port "$PORT" \
  --trust-remote-code \
  --page-size 128 \
  --tp-size "$TP_SIZE" \
  --attention-backend dsv4 \
  --device npu \
  --watchdog-timeout "${MEMT_ROUTE_C_WATCHDOG_TIMEOUT:-9000}" \
  --mem-fraction-static "$MEM_FRAC" \
  --max-running-requests "$MAX_RUNNING" \
  --chunked-prefill-size "${MEMT_ROUTE_C_CHUNKED_PREFILL:-8192}" \
  --max-prefill-tokens "${MEMT_ROUTE_C_MAX_PREFILL_TOKENS:-8192}" \
  --kv-cache-dtype auto \
  --enable-dp-lm-head \
  --disable-radix-cache \
  --attn-dp-size "$ATTN_DP_SIZE" \
  --reasoning-parser deepseek-v4 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"allgather","decode":"low_latency"}' \
  --quantization "$QUANTIZATION" \
  --disable-decode-cuda-graph \
  --disable-prefill-cuda-graph \
  "$@"
