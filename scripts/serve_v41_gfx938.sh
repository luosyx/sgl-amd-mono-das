#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export PYTHONPATH="${DAS_ROOT:-$repo/../sglang-das}/python:$repo${PYTHONPATH:+:$PYTHONPATH}"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RCCL_MODEL_MATCHING_DISABLE=1
export SGLANG_HCU_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_ENABLE_DSV41_ENGRAM_DROP_PAGE_CACHE=0
export SGLANG_DSV41_CHANNELWISE_FP8_RUNTIME=auto
export SGLANG_USE_LIGHTOP=1 SGLANG_USE_LIGHTOP_DSV41_PAGED_INDEXER=1
export SGLANG_USE_FP8_W8A8_MOE=0 SGLANG_ROCM_USE_AITER_MOE=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export SGLANG_PLUGINS=sgl_amd_mono_gfx938
export SGLANG_DSV4_KV_LAYOUT=v4
backend=()
entrypoint=sglang.launch_server
case ${1:---flydsl} in
    --flydsl)
        backend=(--monokernel-backend hcu-flydsl)
        entrypoint=sgl_amd_mono.deepseek_v41.gfx938.serve ;;
    --baseline) ;;
    *) echo "Expected --baseline or --flydsl" >&2; exit 2 ;;
esac
if (($#)); then shift; fi
model=/model/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8-wo_a-markov_head-lm_head
exec python3 -m "$entrypoint" --model-path "${MODEL_PATH:-$model}" \
    --served-model-name default --tp-size 8 --ep-size 1 --language-only \
    --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled \
    --skip-server-warmup --disable-custom-all-reduce \
    --moe-runner-backend triton --moe-a2a-backend none --trust-remote-code \
    --host 0.0.0.0 --port 10128 --context-length 4096 --max-running-requests 1 \
    --mem-fraction-static 0.85 "${backend[@]}" "$@"
