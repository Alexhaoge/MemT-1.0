#!/bin/sh
# MemT-1.0-Flash eager BF16 serving on Ascend 950 (A5), 8 NPU.
#
# Unlike start_memt_flash.sh (CUDA: fp8 KV, Triton MoE, CUDA Graph options),
# this profile follows SGLang's Ascend-950 DeepSeek-V4 BF16 rollout:
#   * --attention-backend dsv4 (the launcher also adds it when absent)
#   * BF16 KV cache
#   * eager memory module, no graph/overlap/stable-C4/query-chunk experiments
# The launcher sets the eight SGLANG_OPT_*/SGLANG_NPU_* switches required by
# sglang/srt/hardware_backend/npu/dsv4/bf16_weights.py::_validate_rollout.
set -eu
if [ "$#" -lt 1 ]; then
    printf '%s\n' 'Usage: sh start_memt_flash_npu.sh MODEL_PATH [extra launcher arguments]' >&2
    exit 2
fi
model_path=$1
shift
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
exec "${MEMT_PYTHON:-python}" -m memt_sglang.launch \
    --model-path "$model_path" --port "${MEMT_PORT:-30000}" \
    --tp-size 8 --attn-dp-size 8 --ep-size 8 --moe-a2a-backend none \
    --max-prefill-tokens 16384 \
    --state-directory "${MEMT_STATE_DIRECTORY:-./memt-state}" \
    --max-sessions-per-rank 6 --max-inflight-commits-per-rank 1 \
    --min-kv-tokens 2048 --max-total-tokens 65536 \
    --max-running-requests 48 --context-length 16384 \
    --mem-fraction-static 0.70 --dtype bfloat16 \
    --kv-cache-dtype bfloat16 --attention-backend dsv4 \
    --sampling-backend pytorch \
    --disable-custom-all-reduce \
    --enable-streaming-session --stream-interval 1 "$@"
