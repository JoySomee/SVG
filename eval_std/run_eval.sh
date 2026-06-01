#!/bin/bash
# ===========================================================================
#  run_eval.sh — Launch image evaluation
#
#  Fill in the 4 directory paths below, then run:
#      bash run_eval.sh
# ===========================================================================
# -------------------- Paths (EDIT THESE) --------------------
GT_DIR="/path/to/gt_image"
PRED_DIR_1="/path/to/pred_image1"
PRED_DIR_2="/path/to/pred_image2"
PRED_DIR_3="/path/to/pred_image3"
OUTPUT_JSON="path/to/eval_results.json"

# -------------------- Hyperparams --------------------------
CANVAS_SIZE=256
ALPHA_T=3.0

# -------------------- API URLs (leave empty to skip) -------
CLIP_API_URL="http://29.163.224.107:18080"
DINO_API_URL="http://29.163.224.107:18096"
LPIPS_API_URL="http://29.163.224.107:18106"

# -------------------- Build command ------------------------
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

CMD="python ${SCRIPT_DIR}/evaluate_images.py \
    --gt_dir ${GT_DIR} \
    --pred_dirs ${PRED_DIR_1} ${PRED_DIR_2} ${PRED_DIR_3} \
    --output_json ${OUTPUT_JSON} \
    --canvas_size ${CANVAS_SIZE} \
    --alpha_t ${ALPHA_T}"

[ -n "${CLIP_API_URL}" ]  && CMD="${CMD} --clip_api_url ${CLIP_API_URL}"
[ -n "${DINO_API_URL}" ]  && CMD="${CMD} --dino_api_url ${DINO_API_URL}"
[ -n "${LPIPS_API_URL}" ] && CMD="${CMD} --lpips_api_url ${LPIPS_API_URL}"

echo "Running: ${CMD}"
eval ${CMD}
