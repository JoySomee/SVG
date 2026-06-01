# infer_qwen3 — Qwen3-VL 批量推理

基于 [vLLM](https://github.com/vllm-project/vllm) OpenAI 兼容接口的 **Qwen3-VL** 批量 Image-to-SVG 推理。支持从小型 4B 到超大规模 235B（MoE）模型。与 Qwen2.5 系列相比，额外增加了重复惩罚、频率惩罚、存在惩罚三个解码参数。

---

## 文件列表

```
infer_qwen3/
├── batch_infer_qwen3_vl.py      # 批量推理启动器（薄包装，转发给 batch_svg_vllm_infer.py）
├── batch_svg_vllm_infer.py      # 通用 vLLM 推理引擎（InternSVG/Qwen 系列共用）
└── start_qwen3_vl_server.sh     # vLLM 服务端启动脚本（默认针对 Qwen3-VL-235B）
```

---

## 快速开始

### 步骤 1：启动 vLLM 服务端

```bash
bash start_qwen3_vl_server.sh
# 或后台运行
bash start_qwen3_vl_server.sh --daemon
```

### 步骤 2：运行批量推理

```bash
python batch_infer_qwen3_vl.py \
    --input-dir /path/to/images \
    --output-root /path/to/output
```

---

## `batch_infer_qwen3_vl.py` 参数说明

该脚本是 `batch_svg_vllm_infer.py` 的薄包装，固定了 `--series qwen3-VL` 并设置了 Qwen3-VL 专用默认值。相比 Qwen2.5 版本，新增了三个惩罚参数。

### 模型与服务

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model-path` | （SFT 权重路径） | SFT 微调模型目录 |
| `--base-model-path` | （基础模型路径） | 基础预训练模型目录 |
| `--served-model-name` | `qwen3-VL-4B-sft-canvas256` | vLLM 对外暴露的模型名 |

### 输入 / 输出

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input-dir` | （示例路径） | 包含待推理图像的目录 |
| `--output-root` | （示例路径） | 输出根目录 |
| `--canvas-name` | `""` | 画布名称标签 |

### API 连接

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--base-url` | `http://127.0.0.1:8102/v1` | vLLM OpenAI 接口地址 |
| `--api-key` | `EMPTY` | 鉴权密钥 |

### 生成参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prompt` | 见下方 | 提示词 |
| `--max-tokens` | `16384` | 最大输出 token 数 |
| `--temperature` | `0.8` | 采样温度（高于 Qwen2.5 的 0.6，Qwen3 模型输出更具多样性） |
| `--top-p` | `0.9` | nucleus sampling 阈值 |
| `--repetition-penalty` | `1.0` | **重复惩罚**：对已出现的 token 乘以 1/penalty 的概率，`>1.0` 抑制重复，`1.0` 不惩罚。适用于 SVG 中路径命令大量重复的场景 |
| `--frequency-penalty` | `0.0` | **频率惩罚**：对每个 token 按其在已生成序列中出现的**次数**施加线性惩罚（范围 0–2），缓解高频词重复 |
| `--presence-penalty` | `0.0` | **存在惩罚**：对在已生成序列中**出现过**（无论次数）的 token 统一施加固定惩罚（范围 0–2），鼓励引入新词 |
| `--timeout` | `3600.0` | 单请求超时（秒） |

> 默认 prompt：`"You are an expert SVG Vector Graphics Designer and Engineer. After receiving an image, generate the corresponding SVG code for this image."`

> **三种惩罚的区别**：`repetition-penalty` 是乘法惩罚作用于所有已见 token；`frequency-penalty` 是加法惩罚与出现次数成正比；`presence-penalty` 是加法惩罚只要出现过就施加。三者可组合使用。

### 并发与进度

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--concurrency` | `512` | 并发请求数 |
| `--limit` | `0` | 限制处理图像数，`0` 为全部 |
| `--print-every` | `50` | 每 N 张打印进度 |

### 图像预处理

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image-source` | `data_uri` | 图像传输方式 |
| `--rgba-handling` | `white` | RGBA 转 RGB 方式：`white`/`black`/`drop_alpha`/`as_is` |

### 流程控制

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--resume` | `False` | 断点续传 |
| `--overwrite` | `False` | 覆盖输出 |
| `--recursive` | `False` | 递归子目录 |
| `--allow-canvas-mismatch` | `False` | 允许分辨率不匹配 |
| `--dry-run` | `False` | 仅打印配置 |

---

## `start_qwen3_vl_server.sh` 参数说明

默认配置针对 **Qwen3-VL-235B-A22B**（MoE 超大模型），需要张量并行切分到 8 卡。

```bash
SFT_MODEL_PATH=... bash start_qwen3_vl_server.sh
```

### 模型路径

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SFT_MODEL_PATH` | `/path/to/Qwen3-VL-235B-A22B-Instruct` | SFT 或原始模型路径 |
| `BASE_MODEL_PATH` | 同上 | 基础模型路径 |
| `SERVED_MODEL_NAME` | `Qwen3-VL-235B-A22B-Instruct` | 对外暴露的模型名 |
| `SKIP_PREPARE` | `1` | `1` 直接使用路径，`0` 先合并 SFT 权重 |
| `COMPAT_FORCE` | `0` | 强制重新合并 |

### 网络

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `HOST` | `0.0.0.0` | 监听地址 |
| `PORT` | `8102` | 服务端口 |
| `CUDA_DEVICE_LIST` | `0,1,2,3,4,5,6,7` | GPU 列表 |

### 并行策略（与 Qwen2.5 的关键区别）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `TP_SIZE` | **`8`** | 张量并行大小。235B 模型无法放入单卡，需跨 8 卡分割 |
| `DP_SIZE_LOCAL` | **`1`** | 本节点数据并行实例数（8 卡都用于 TP，故 DP=1） |
| `PP_SIZE` | `1` | 流水线并行大小 |
| `GLOBAL_DP_SIZE` | `DP_SIZE_LOCAL × NNODES` | 全局 DP 大小，多节点时通过增加节点扩展 DP |

### 多节点

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `NNODES` | `1` | 总节点数 |
| `NODE_RANK` | `0` | 当前节点序号 |
| `MASTER_ADDR` | `127.0.0.1` | rank-0 节点 IP |
| `MASTER_PORT` | `29570` | RPC 端口 |

### 内存与性能

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `DTYPE` | `bfloat16` | 推理精度 |
| `GPU_MEMORY_UTILIZATION` | `0.8` | KV Cache 显存占用（略高于 Qwen2.5 的 0.75） |
| `MAX_MODEL_LEN` | `24576` | 最大序列长度 |
| `MAX_NUM_SEQS` | `512` | 最大并发序列数 |
| `MAX_NUM_BATCHED_TOKENS` | `100000` | 每批最大 token 数（比 Qwen2.5 小，适配 235B 的内存压力） |
| `MAX_PARALLEL_LOADING_WORKERS` | `4` | 权重加载线程数 |
| `SKIP_MM_PROFILING` | `1` | 跳过多模态 profiling |

### Qwen3-VL 特有配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `ENFORCE_EAGER` | **`1`** | 强制 PyTorch eager 模式，禁用 CUDA graph（解决 235B MoE 模型图捕获 OOM 问题） |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | PyTorch 内存分配器采用可扩展段策略，减少大模型的显存碎片化 |
| `MM_PROCESSOR_KWARGS` | `{"do_resize":true}` | 多模态处理器参数 |
| `MEDIA_IO_KWARGS` | `{"image":{"rgba_background_color":[255,255,255]}}` | 图像 IO 参数，白色背景 RGBA 合成 |

### 其他

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `ALLOWED_LOCAL_MEDIA_PATH` | `/path/to/images_or_dataset_root` | `file_uri` 允许的本地路径 |
| `API_KEY` | `""` | 鉴权密钥 |
| `DAEMON` | `0` | `1` 后台，`0` 前台 |
| `LOG_DIR` | `./vllm_logs` | 日志目录 |

---

## 输出结构

```
output_root/
└── qwen3-VL/
    └── <model_name>/
        ├── results.jsonl      # 每张图像的推理记录
        ├── failed.jsonl       # 失败记录
        ├── svgs/              # 提取的 SVG 文件
        ├── run_meta.json      # 运行配置
        └── run_summary.json   # 汇总统计
```
