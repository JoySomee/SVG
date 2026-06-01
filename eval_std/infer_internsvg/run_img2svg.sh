#!/bin/bash
# ============================================================
# InternSVG img2svg 一键推理脚本
# 先确保已启动 deploy_internsvg.sh，再运行此脚本
# ============================================================
# -------------------- 可配置参数 --------------------
BASE_URL="${BASE_URL:-http://127.0.0.1:10010/v1}"
API_KEY="${API_KEY:-EMPTY}"
MODEL_NAME="${MODEL_NAME:-InternSVG}"
MODEL_PATH="${MODEL_PATH:-/path/to/InternSVG-8B}"
SERIES="${SERIES:-InternSVG}"

INPUT_DIR="${INPUT_DIR:-/path/to/input_dir}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/output_dir}"

PROMPT="${PROMPT:-You are an expert SVG Vector Graphics Designer and Engineer.After receiving an image, generate the corresponding SVG code for this image.}"

MAX_TOKENS="${MAX_TOKENS:-24576}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.9}"
CONCURRENCY="${CONCURRENCY:-64}"
RETRY="${RETRY:-3}"
TIMEOUT="${TIMEOUT:-3600}"
RENDER_WIDTH="${RENDER_WIDTH:-256}"
RENDER_HEIGHT="${RENDER_HEIGHT:-256}"
# ----------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================"
echo " InternSVG img2svg Inference"
echo "========================================"
echo " API       : ${BASE_URL}"
echo " Model     : ${MODEL_NAME}"
echo " Input     : ${INPUT_DIR}"
echo " Output    : ${OUTPUT_DIR}"
echo " Concurrency: ${CONCURRENCY}"
echo "========================================"

python "${SCRIPT_DIR}/inference_img2svg.py" \
    --base_url "${BASE_URL}" \
    --api_key "${API_KEY}" \
    --model_name "${MODEL_NAME}" \
    --model_path "${MODEL_PATH}" \
    --series "${SERIES}" \
    --input_dir "${INPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --prompt "${PROMPT}" \
    --max_tokens "${MAX_TOKENS}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --concurrency "${CONCURRENCY}" \
    --retry "${RETRY}" \
    --timeout "${TIMEOUT}" \
    --render_width "${RENDER_WIDTH}" \
    --render_height "${RENDER_HEIGHT}" \
    --resume