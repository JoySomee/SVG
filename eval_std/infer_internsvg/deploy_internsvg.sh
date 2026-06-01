#!/bin/bash
# ============================================================
# InternSVG-8B 部署脚本 (LMDeploy)
# 启动 1 个 proxy + N 个 worker（每张 GPU 一个）
# ============================================================
# -------------------- 可配置参数 --------------------
MODEL_PATH="${MODEL_PATH:-/path/to/InternSVG-8B}"
MODEL_NAME="${MODEL_NAME:-InternSVG}"
WORKER_NUM="${WORKER_NUM:-4}"          # GPU / worker 数量
PROXY_PORT="${PROXY_PORT:-10010}"      # proxy 监听端口
WORKER_PORT_BASE="${WORKER_PORT_BASE:-10000}"  # worker 起始端口
SESSION_LEN="${SESSION_LEN:-24576}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-512}"
BACKEND="${BACKEND:-pytorch}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-internvl2_5}"
LOG_DIR="${LOG_DIR:-./logs}"
# ----------------------------------------------------

set -e

mkdir -p "${LOG_DIR}"

echo "========================================"
echo " InternSVG-8B Deployment"
echo "========================================"
echo " Model     : ${MODEL_PATH}"
echo " Workers   : ${WORKER_NUM}"
echo " Proxy port: ${PROXY_PORT}"
echo " Worker ports: ${WORKER_PORT_BASE} ~ $((WORKER_PORT_BASE + WORKER_NUM - 1))"
echo " Session len : ${SESSION_LEN}"
echo " Log dir   : ${LOG_DIR}"
echo "========================================"

# 1. 启动 proxy（负载均衡）
echo "[1/2] Starting proxy on port ${PROXY_PORT} ..."
lmdeploy serve proxy \
    --server-name 0.0.0.0 \
    --server-port "${PROXY_PORT}" \
    --routing-strategy "min_expected_latency" &
PROXY_PID=$!
echo "  Proxy PID: ${PROXY_PID}"

# 等待 proxy 启动
sleep 5

# 2. 逐个启动 worker
echo "[2/2] Starting ${WORKER_NUM} workers ..."
for ((i = 0; i < WORKER_NUM; i++)); do
    port=$((WORKER_PORT_BASE + i))
    timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
    log_file="${LOG_DIR}/api_${MODEL_NAME}_${timestamp}_gpu${i}.log"

    echo "  Worker ${i}: GPU=${i}, port=${port}, log=${log_file}"

    CUDA_VISIBLE_DEVICES="${i}" lmdeploy serve api_server "${MODEL_PATH}" \
        --proxy-url "http://0.0.0.0:${PROXY_PORT}" \
        --model-name "${MODEL_NAME}" \
        --tp 1 \
        --max-batch-size "${MAX_BATCH_SIZE}" \
        --backend "${BACKEND}" \
        --server-port "${port}" \
        --session-len "${SESSION_LEN}" \
        --chat-template "${CHAT_TEMPLATE}" \
        --log-level WARNING &>> "${log_file}" &

    # 等待 worker 注册到 proxy
    sleep 10
done

echo ""
echo "========================================"
echo " Deployment complete!"
echo " API endpoint: http://0.0.0.0:${PROXY_PORT}/v1"
echo " Model name  : ${MODEL_NAME}"
echo ""
echo " Test with:"
echo "   curl http://0.0.0.0:${PROXY_PORT}/v1/models"
echo ""
echo " Stop all:"
echo "   kill ${PROXY_PID} && pkill -f 'lmdeploy serve api_server'"
echo "========================================"

# 保持前台运行
wait
