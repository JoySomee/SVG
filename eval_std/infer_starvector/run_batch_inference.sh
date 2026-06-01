#!/bin/bash
# ============================================================================
# StarVector 批量推理启动脚本 (DeepSpeed 8卡数据并行，无 NCCL 阻塞)
# ============================================================================

set -euo pipefail

# 模型配置
MODEL_NAME="/path/to/starvector-8b-im2svg"
DTYPE="bfloat16"

# 输入 / 输出
IMAGE_DIR="/path/to/input_dir"
OUTPUT_DIR="/path/to/output_dir"

# 采样解码参数
TEMPERATURE=0.6
TOP_P=0.9
NUM_BEAMS=1

# 生成长度
MAX_LENGTH=16384

# 渲染配置
RENDER_RESOLUTION=256
RENDER_DPI=128
RENDER_SCALE=2

# 分布式推理配置
NUM_GPUS=4
BATCH_SIZE_PER_GPU=16
NUM_WORKERS=4
export CUDA_VISIBLE_DEVICES=0,1,2,3

# ────────────────── 启动推理 ──────────────────

TOTAL_BATCH=$((NUM_GPUS * BATCH_SIZE_PER_GPU))

echo "=============================================="
echo " StarVector Batch Inference (DeepSpeed x${NUM_GPUS})"
echo "=============================================="
echo " Model      : ${MODEL_NAME}"
echo " Dtype      : ${DTYPE}"
echo " Input      : ${IMAGE_DIR}"
echo " Output     : ${OUTPUT_DIR}"
echo " Sampling   : temperature=${TEMPERATURE}, top_p=${TOP_P}"
echo " Render     : ${RENDER_RESOLUTION}x${RENDER_RESOLUTION} px"
echo " GPUs       : ${NUM_GPUS}"
echo " Batch/GPU  : ${BATCH_SIZE_PER_GPU}  (total=${TOTAL_BATCH})"
echo " Max Length  : ${MAX_LENGTH}"
echo "=============================================="

deepspeed \
    --num_gpus="${NUM_GPUS}" \
    --master_port=29500 \
    batch_inference.py \
    --model_name "${MODEL_NAME}" \
    --dtype "${DTYPE}" \
    --image_dir "${IMAGE_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --temperature "${TEMPERATURE}" \
    --top_p "${TOP_P}" \
    --num_beams "${NUM_BEAMS}" \
    --max_length "${MAX_LENGTH}" \
    --render_resolution "${RENDER_RESOLUTION}" \
    --render_dpi "${RENDER_DPI}" \
    --render_scale "${RENDER_SCALE}" \
    --batch_size "${BATCH_SIZE_PER_GPU}" \
    --num_workers "${NUM_WORKERS}"

echo ""
echo "Done! Results saved to: ${OUTPUT_DIR}/"
echo "  - SVG files : ${OUTPUT_DIR}/svg/"
echo "  - PNG files : ${OUTPUT_DIR}/png/"
echo "  - Statistics: ${OUTPUT_DIR}/stats.json"