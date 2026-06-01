# infer_qwen25 — Qwen2.5-VL 批量推理

基于 [vLLM](https://github.com/vllm-project/vllm) OpenAI 兼容接口的 **Qwen2.5-VL** 批量 Image-to-SVG 推理。支持 SFT 微调权重加载，采用数据并行（Data Parallelism）提升多卡吞吐。

---

## 文件列表

```
infer_qwen25/
├── batch_infer_qwen25_vl.py     # 批量推理启动器（薄包装，转发给 batch_svg_vllm_infer.py）
├── batch_svg_vllm_infer.py      # 通用 vLLM 推理引擎（InternSVG/Qwen 系列共用）
└── start_qwen25_vl_server.sh    # vLLM 服务端启动脚本
```

---

## 快速开始

### 步骤 1：启动 vLLM 服务端

```bash
bash start_qwen25_vl_server.sh
# 或后台运行
bash start_qwen25_vl_server.sh --daemon
```

### 步骤 2：运行批量推理

```bash
python batch_infer_qwen25_vl.py \
    --input-dir /path/to/images \
    --output-root /path/to/output
```

---

## `batch_infer_qwen25_vl.py` 参数说明

该脚本是 `batch_svg_vllm_infer.py` 的薄包装，固定了 `--series qwen2.5-VL` 并设置了 Qwen2.5-VL 专用默认值。

### 模型与服务

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model-path` | （SFT 权重路径） | SFT 微调模型目录 |
| `--base-model-path` | （基础模型路径） | 基础预训练模型目录，供 `prepare_vllm_compat_model.py` 合并权重时使用 |
| `--served-model-name` | `qwen2.5-VL-3B-sft-canvas336` | vLLM 对外暴露的模型名，需与服务端 `SERVED_MODEL_NAME` 一致 |

### 输入 / 输出

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input-dir` | （示例路径） | 包含待推理图像的目录 |
| `--output-root` | （示例路径） | 输出根目录，实际结果在 `<output-root>/<series>/<model_name>/` 下 |
| `--canvas-name` | `""` | 画布名称标签，用于区分不同分辨率/数据集的评测 |

### API 连接

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--base-url` | `http://127.0.0.1:8101/v1` | vLLM OpenAI 兼容接口地址 |
| `--api-key` | `EMPTY` | API 鉴权密钥 |

### 生成参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prompt` | 见下方 | 发送给模型的提示词 |
| `--max-tokens` | `16384` | 最大输出 token 数 |
| `--temperature` | `0.6` | 采样温度，`0.6` 引入适度随机性（高于 InternSVG 的 0.0） |
| `--top-p` | `0.9` | nucleus sampling 阈值，与 temperature 配合控制多样性 |
| `--timeout` | `3600.0` | 单个请求超时时间（秒） |

> 默认 prompt：`"You are an expert SVG Vector Graphics Designer and Engineer. After receiving an image, generate the corresponding SVG code for this image."`

### 并发与进度

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--concurrency` | `512` | 并发请求数（高于 InternSVG 的 32，配合 Qwen2.5 更大吞吐） |
| `--limit` | `0` | 限制处理图像数，`0` 表示全部 |
| `--print-every` | `500` | 每完成 N 张打印一次进度 |

### 图像预处理

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image-source` | `data_uri` | 图像传输方式：`data_uri`（base64 内嵌）或 `file_uri`（服务端本地访问） |
| `--rgba-handling` | `white` | RGBA 转 RGB 方式：`white`（白色背景合成）/ `black`（黑色背景）/ `drop_alpha`（丢弃透明通道）/ `as_is` |

### 流程控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--resume` | `False` | 断点续传，跳过已完成图像 |
| `--overwrite` | `False` | 覆盖已有输出 |
| `--recursive` | `False` | 递归遍历子目录 |
| `--allow-canvas-mismatch` | `False` | 允许分辨率不匹配 |
| `--dry-run` | `False` | 仅打印配置不实际运行 |

---

## `start_qwen25_vl_server.sh` 参数说明

通过环境变量配置：

```bash
SFT_MODEL_PATH=... DP_SIZE_LOCAL=4 PORT=8101 bash start_qwen25_vl_server.sh
```

### 模型路径

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SFT_MODEL_PATH` | `/path/to/Qwen2.5-VL-7B-Instruct` | SFT 微调模型路径（或原始模型路径） |
| `BASE_MODEL_PATH` | `/path/to/Qwen2.5-VL-7B-Instruct` | 基础模型路径，用于权重兼容性处理 |
| `SERVED_MODEL_NAME` | `Qwen2.5-VL-7B-Instruct` | vLLM 对外暴露的模型名 |
| `SKIP_PREPARE` | `1` | `1` 直接使用 SFT_MODEL_PATH，`0` 先运行 prepare_vllm_compat_model.py 合并权重 |
| `COMPAT_FORCE` | `0` | `1` 强制重新合并权重（即使已有缓存） |

### 网络

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | `0.0.0.0` | 服务监听地址 |
| `PORT` | `8101` | 服务端口（Qwen2.5 默认 8101，与 InternSVG 的 8102 区分） |
| `CUDA_DEVICE_LIST` | `0,1,2,3,4,5,6,7` | 使用的 GPU 列表 |

### 并行策略

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `TP_SIZE` | `1` | 张量并行大小，Qwen2.5-VL-7B 单卡可放下故设为 1 |
| `DP_SIZE_LOCAL` | `8` | 本节点数据并行实例数 |
| `PP_SIZE` | `1` | 流水线并行大小 |
| `GLOBAL_DP_SIZE` | `DP_SIZE_LOCAL × NNODES` | 全局 DP 大小 |

### 多节点

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `NNODES` | `1` | 总节点数 |
| `NODE_RANK` | `0` | 当前节点序号 |
| `MASTER_ADDR` | `127.0.0.1` | rank-0 节点 IP |
| `MASTER_PORT` | `29570` | 节点间 RPC 端口 |

### 内存与性能

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DTYPE` | `bfloat16` | 推理精度 |
| `GPU_MEMORY_UTILIZATION` | `0.75` | KV Cache 显存占用比例 |
| `MAX_MODEL_LEN` | `24576` | 最大序列长度（比 InternSVG 的 16384 更长） |
| `MAX_NUM_SEQS` | `512` | 最大并发序列数 |
| `MAX_NUM_BATCHED_TOKENS` | `393216` | 每批最大 token 数（=512×768） |
| `MAX_PARALLEL_LOADING_WORKERS` | `4` | 权重并行加载线程数 |
| `SKIP_MM_PROFILING` | `1` | 跳过多模态 profiling |

### Qwen2.5-VL 特有配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MM_PROCESSOR_KWARGS` | `{"do_resize":true}` | 传给多模态处理器的额外参数，`do_resize:true` 允许动态分辨率 |
| `MEDIA_IO_KWARGS` | `{"image":{"rgba_background_color":[255,255,255]}}` | 图像 IO 参数，在服务端将 RGBA 合成到白色背景（与客户端的 `--rgba-handling white` 配合） |

### 其他

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `ALLOWED_LOCAL_MEDIA_PATH` | `/path/to/images_or_dataset_root` | `file_uri` 允许访问的本地路径 |
| `API_KEY` | `""` | 鉴权密钥 |
| `DAEMON` | `0` | `1` 后台运行，`0` 前台运行 |
| `LOG_DIR` | `./vllm_logs` | 日志目录 |

---

## 输出结构

```
output_root/
└── qwen2.5-VL/
    └── <model_name>/
        ├── results.jsonl      # 每张图像的推理记录
        ├── failed.jsonl       # 失败记录
        ├── svgs/              # 提取的 SVG 文件
        ├── run_meta.json      # 运行配置
        └── run_summary.json   # 汇总统计
```
