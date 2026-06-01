#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

python3 "${SCRIPT_DIR}/batch_infer_qwen25_vl.py" \
    --model-path /path/to/Qwen2.5-VL-7B-Instruct \
    --base-model-path /path/to/Qwen2.5-VL-7B-Instruct \
    --served-model-name Qwen2.5-VL-7B-Instruct \
    --base-url http://127.0.0.1:8101/v1 \
    --input-dir /path/to/images \
    --output-root /path/to/output \
    --concurrency 32 \
    --overwrite
