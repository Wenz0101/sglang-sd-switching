#!/usr/bin/env bash
# Override MODEL, SPEC_MODEL, GPU, PORT, TP, and other settings via env vars.
# DRY_RUN=1 prints the launch command without activating Conda or starting SGLang.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

MODEL="${MODEL:-/NVME1/wenv/Qwen3-4B-Instruct-2507}"
SPEC_MODEL="${SPEC_MODEL:-/NVME1/wenv/Qwen3-4B-Instruct-2507-Eagle3}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-4B}"
GPU="${GPU:-1}"
PORT="${PORT:-8002}"
TP="${TP:-1}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-3}"
NUM_SPEC_STEPS="${NUM_SPEC_STEPS:-2}"
EAGLE_TOPK="${EAGLE_TOPK:-1}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-20480}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.60}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-flashinfer}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-16384}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-16}"
CUDA_GRAPH_MAX_BS_DECODE="${CUDA_GRAPH_MAX_BS_DECODE:-16}"
CONDA_ENV="${CONDA_ENV:-sglang-v0.5.19}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
DRY_RUN="${DRY_RUN:-0}"

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/logs/serve_sglang_eagle3.log}"
ADAPTIVE_CONFIG="${ADAPTIVE_CONFIG:-$SCRIPT_DIR/eagle3-adaptive-config.json}"

for name in PORT TP NUM_SPEC_TOKENS NUM_SPEC_STEPS EAGLE_TOPK CONTEXT_LENGTH MAX_PREFILL_TOKENS MAX_RUNNING_REQUESTS CUDA_GRAPH_MAX_BS_DECODE; do
    if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer" >&2
        exit 1
    fi
done
if [[ "$DRY_RUN" != "0" && "$DRY_RUN" != "1" ]]; then
    echo "DRY_RUN must be 0 or 1" >&2
    exit 1
fi
if [[ ! -f "$ADAPTIVE_CONFIG" ]]; then
    echo "Adaptive config not found: $ADAPTIVE_CONFIG" >&2
    exit 1
fi

COMMAND=(
    python -m sglang.launch_server
    --model-path "$MODEL"
    --host 0.0.0.0
    --port "$PORT"
    --tp-size "$TP"
    --context-length "$CONTEXT_LENGTH"
    --served-model-name "$SERVED_MODEL_NAME"
    --mem-fraction-static "$MEM_FRACTION_STATIC"
    --attention-backend "$ATTENTION_BACKEND"
    --max-prefill-tokens "$MAX_PREFILL_TOKENS"
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS_DECODE"
    --disable-prefill-cuda-graph
    --speculative-algorithm EAGLE3
    --speculative-draft-model-path "$SPEC_MODEL"
    --speculative-num-steps "$NUM_SPEC_STEPS"
    --speculative-eagle-topk "$EAGLE_TOPK"
    --speculative-num-draft-tokens "$NUM_SPEC_TOKENS"
    --speculative-adaptive
    --speculative-adaptive-config "$ADAPTIVE_CONFIG"
    --skip-server-warmup
    --enable-deterministic-inference
    "$@"
)

printf '%s\n' \
    "Launching SGLang v0.5.19 with EAGLE3" \
    "Target: $MODEL" \
    "Draft: $SPEC_MODEL" \
    "Draft tokens / steps / topk: $NUM_SPEC_TOKENS / $NUM_SPEC_STEPS / $EAGLE_TOPK" \
    "GPU: $GPU | TP: $TP | port: $PORT | context: $CONTEXT_LENGTH" \
    "Memory fraction: $MEM_FRACTION_STATIC | max running requests: $MAX_RUNNING_REQUESTS" \
    "Decode CUDA graph max batch: $CUDA_GRAPH_MAX_BS_DECODE | prefill CUDA graph: disabled" \
    "Attention backend: $ATTENTION_BACKEND" \
    "Adaptive config: $ADAPTIVE_CONFIG" \
    "Log file: $LOG_FILE"

if [[ "$DRY_RUN" == "1" ]]; then
    printf 'Command: '
    printf '%q ' "${COMMAND[@]}"
    printf '\n'
    exit 0
fi

source "$CONDA_SH"
conda activate "$CONDA_ENV"
cd -- "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p -- "$(dirname -- "$LOG_FILE")"

nohup "${COMMAND[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "SGLang launch process PID: $PID (service readiness is not guaranteed yet)"
printf 'View logs: tail -f %q\n' "$LOG_FILE"
printf 'Stop: kill %s\n' "$PID"
printf "Toggle SD off: curl -X POST http://127.0.0.1:%s/v1/engine/speculative_decoding -H 'Content-Type: application/json' -d '{\"enabled\":false}'\n" "$PORT"
printf "Toggle SD on:  curl -X POST http://127.0.0.1:%s/v1/engine/speculative_decoding -H 'Content-Type: application/json' -d '{\"enabled\":true}'\n" "$PORT"
