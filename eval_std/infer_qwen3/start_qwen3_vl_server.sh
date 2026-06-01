#!/usr/bin/env bash
set -euo pipefail

# Qwen3-VL vLLM OpenAI server launcher (single-node or multi-node DP/TP).
# Multi-node: run this script on every node with the same model config, and set:
#   NNODES=<node_count> NODE_RANK=<0..N-1> MASTER_ADDR=<rank0_ip> MASTER_PORT=<rpc_port>

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PREPARE_SCRIPT="${PREPARE_SCRIPT:-${REPO_ROOT}/utils/prepare_vllm_compat_model.py}"

SFT_MODEL_PATH="${SFT_MODEL_PATH:-/path/to/Qwen3-VL-235B-A22B-Instruct}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/path/to/Qwen3-VL-235B-A22B-Instruct}"

if [[ "${SFT_MODEL_PATH##*/}" == "sft" ]]; then
  _default_model_name="$(basename "$(dirname "${SFT_MODEL_PATH}")")"
else
  _default_model_name="$(basename "${SFT_MODEL_PATH}")"
fi
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${_default_model_name}}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8102}"
CUDA_DEVICE_LIST="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# Defaults target a large Qwen3-VL model on 8 GPUs. Adjust for smaller models/hardware.
TP_SIZE="${TP_SIZE:-8}"
DP_SIZE_LOCAL="${DP_SIZE_LOCAL:-1}"
PP_SIZE="${PP_SIZE:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29570}"
GLOBAL_DP_SIZE="${GLOBAL_DP_SIZE:-$((DP_SIZE_LOCAL * NNODES))}"

DTYPE="${DTYPE:-bfloat16}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-24576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-100000}"
MAX_PARALLEL_LOADING_WORKERS="${MAX_PARALLEL_LOADING_WORKERS:-4}"
API_SERVER_COUNT="${API_SERVER_COUNT:-1}"
SKIP_MM_PROFILING="${SKIP_MM_PROFILING:-1}"
ENFORCE_EAGER="${ENFORCE_EAGER:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
ALLOWED_LOCAL_MEDIA_PATH="${ALLOWED_LOCAL_MEDIA_PATH:-/path/to/images_or_dataset_root}"
MM_PROCESSOR_KWARGS="${MM_PROCESSOR_KWARGS:-{\"do_resize\":true}}"
MEDIA_IO_KWARGS="${MEDIA_IO_KWARGS:-{\"image\":{\"rgba_background_color\":[255,255,255]}}}"

API_KEY="${API_KEY:-}"
COMPAT_FORCE="${COMPAT_FORCE:-0}"
DAEMON="${DAEMON:-0}"
LOG_DIR="${LOG_DIR:-./vllm_logs}"

if [[ "${1:-}" == "--daemon" ]]; then
  DAEMON="1"
  shift
fi

if [[ ! -d "${SFT_MODEL_PATH}" ]]; then
  echo "[ERROR] SFT model path not found: ${SFT_MODEL_PATH}" >&2
  echo "        Set SFT_MODEL_PATH=/path/to/your/model before running." >&2
  exit 1
fi
if [[ ! -d "${BASE_MODEL_PATH}" ]]; then
  echo "[ERROR] Base model path not found: ${BASE_MODEL_PATH}" >&2
  echo "        Set BASE_MODEL_PATH=/path/to/your/base_model before running." >&2
  exit 1
fi

SKIP_PREPARE="${SKIP_PREPARE:-1}"

if [[ "${SKIP_PREPARE}" == "1" ]]; then
  echo "[INFO] SKIP_PREPARE=1, using model path directly: ${SFT_MODEL_PATH}"
  COMPAT_MODEL="${SFT_MODEL_PATH}"
else
  prepare_cmd=(
    "${PYTHON_BIN}" "${PREPARE_SCRIPT}"
    --model-path "${SFT_MODEL_PATH}"
    --base-model-path "${BASE_MODEL_PATH}"
  )
  if [[ "${COMPAT_FORCE}" == "1" ]]; then
    prepare_cmd+=(--force)
  fi
  COMPAT_MODEL="$("${prepare_cmd[@]}")"
fi

mkdir -p "${LOG_DIR}"
safe_name="$(echo "${SERVED_MODEL_NAME}" | tr '/ :"' '____')"
ts="$(date +%Y%m%d_%H%M%S)"
log_file="${LOG_DIR}/vllm_qwen3_${safe_name}_p${PORT}_${ts}.log"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}"
export PYTORCH_CUDA_ALLOC_CONF

cmd=(
  "${PYTHON_BIN}" -m vllm.entrypoints.openai.api_server
  --model "${COMPAT_MODEL}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --api-server-count "${API_SERVER_COUNT}"
  --tensor-parallel-size "${TP_SIZE}"
  --data-parallel-size "${GLOBAL_DP_SIZE}"
  --data-parallel-size-local "${DP_SIZE_LOCAL}"
  --pipeline-parallel-size "${PP_SIZE}"
  --distributed-executor-backend mp
  --data-parallel-backend mp
  --dtype "${DTYPE}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --max-parallel-loading-workers "${MAX_PARALLEL_LOADING_WORKERS}"
  --chat-template-content-format openai
  --limit-mm-per-prompt '{"image":1}'
  --allowed-local-media-path "${ALLOWED_LOCAL_MEDIA_PATH}"
  --mm-processor-kwargs "${MM_PROCESSOR_KWARGS}"
  --media-io-kwargs "${MEDIA_IO_KWARGS}"
  --enable-chunked-prefill
  --enable-prefix-caching
  --trust-remote-code
  --disable-log-stats
)

if [[ "${SKIP_MM_PROFILING}" == "1" ]]; then
  cmd+=(--skip-mm-profiling)
fi
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  cmd+=(--enforce-eager)
fi

if [[ "${NNODES}" -gt 1 ]]; then
  dp_start_rank=$((NODE_RANK * DP_SIZE_LOCAL))
  cmd+=(
    --data-parallel-start-rank "${dp_start_rank}"
    --data-parallel-address "${MASTER_ADDR}"
    --data-parallel-rpc-port "${MASTER_PORT}"
  )
fi

if [[ -n "${API_KEY}" ]]; then
  cmd+=(--api-key "${API_KEY}")
fi

if [[ $# -gt 0 ]]; then
  cmd+=("$@")
fi

echo "[INFO] compat_model=${COMPAT_MODEL}"
echo "[INFO] served_model_name=${SERVED_MODEL_NAME}"
echo "[INFO] host=${HOST} port=${PORT}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"
echo "[INFO] tp=${TP_SIZE} dp_local=${DP_SIZE_LOCAL} dp_global=${GLOBAL_DP_SIZE} pp=${PP_SIZE}"
echo "[INFO] nnodes=${NNODES} node_rank=${NODE_RANK} master=${MASTER_ADDR}:${MASTER_PORT}"
echo "[INFO] log_file=${log_file}"
echo "[INFO] command=${cmd[*]}"

if [[ "${DAEMON}" == "1" ]]; then
  nohup "${cmd[@]}" > "${log_file}" 2>&1 &
  pid=$!
  echo "[INFO] vLLM started in background, pid=${pid}"
  echo "[INFO] health check: curl -s http://${HOST}:${PORT}/v1/models"
else
  "${cmd[@]}" 2>&1 | tee -a "${log_file}"
fi
