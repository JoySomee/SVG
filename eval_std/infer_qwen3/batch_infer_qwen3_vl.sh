python3 /path/to/batch_infer_qwen3_vl.py \
    --model-path /path/to/qwen3_model \
    --base-model-path /path/to/qwen3_model \
    --served-model-name your_model_name \
    --base-url your_url \
    --input-dir /path/to/input \
    --output-root /path/to/output \
    --concurrency 32 \
    --resume