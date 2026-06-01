# InternSVG img2svg 推理工具

本目录包含三个文件，用于将输入图像批量转换为 SVG 代码：

| 文件 | 作用 |
|------|------|
| `deploy_internsvg.sh` | 启动 LMDeploy 推理服务（1 个 proxy + N 个 worker） |
| `run_img2svg.sh` | 一键调用推理脚本的 Shell 封装 |
| `inference_img2svg.py` | 核心推理脚本，读取图像目录 → 调用 API → 输出 SVG/PNG/统计 |

## 快速开始

```bash
# Step 1: 启动推理服务
MODEL_PATH=/path/to/InternSVG-8B WORKER_NUM=4 bash deploy_internsvg.sh

# Step 2: 运行推理（新开终端）
INPUT_DIR=/path/to/images OUTPUT_DIR=/path/to/output bash run_img2svg.sh
```

---

## deploy_internsvg.sh — 模型部署参数

启动 LMDeploy proxy + 多 GPU worker，提供 OpenAI 兼容的 API 服务。

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| 模型权重路径 | `MODEL_PATH` | `/path/to/InternSVG-8B` | InternSVG 模型权重的本地路径 |
| 模型名称 | `MODEL_NAME` | `InternSVG` | API 中注册的模型名称，推理时 `--model_name` 须与此一致 |
| Worker 数量 | `WORKER_NUM` | `4` | 启动的 worker 进程数，通常等于可用 GPU 数量，每个 worker 占用一张 GPU |
| Proxy 端口 | `PROXY_PORT` | `10010` | proxy 负载均衡器的监听端口，推理脚本的 `--base_url` 中端口须与此一致 |
| Worker 起始端口 | `WORKER_PORT_BASE` | `10000` | 第一个 worker 的端口，后续 worker 依次递增（10000, 10001, …） |
| 会话最大长度 | `SESSION_LEN` | `24576` | 单次请求支持的最大 token 数（输入 + 输出），须 ≥ 推理时的 `max_tokens` |
| 最大批处理大小 | `MAX_BATCH_SIZE` | `512` | 单个 worker 同时处理的最大请求数，影响显存占用和吞吐量 |
| 推理后端 | `BACKEND` | `pytorch` | LMDeploy 使用的推理后端，可选 `pytorch` / `turbomind` |
| 对话模板 | `CHAT_TEMPLATE` | `internvl2_5` | 模型对应的对话格式模板，InternSVG 基于 InternVL2.5 架构，保持默认即可 |
| 日志目录 | `LOG_DIR` | `./logs` | 各 worker 运行日志的保存目录 |

---

## run_img2svg.sh — 推理调用参数

对 `inference_img2svg.py` 的 Shell 封装，支持通过环境变量覆盖所有参数。

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| API 地址 | `BASE_URL` | `http://127.0.0.1:10010/v1` | 推理服务地址，须与 `deploy_internsvg.sh` 的 `PROXY_PORT` 一致 |
| API 密钥 | `API_KEY` | `EMPTY` | API 鉴权密钥，LMDeploy 本地部署时留 `EMPTY` 即可 |
| 模型名称 | `MODEL_NAME` | `InternSVG` | 调用 API 时指定的模型名称，须与部署时的 `MODEL_NAME` 一致 |
| 模型权重路径 | `MODEL_PATH` | `/path/to/InternSVG-8B` | 仅用于写入结果元数据，不影响实际推理 |
| 模型系列 | `SERIES` | `InternSVG` | 模型系列标识，写入结果元数据，便于多组实验对比 |
| 输入目录 | `INPUT_DIR` | `/path/to/input_dir` | 待推理图像所在目录，支持 `.png/.jpg/.jpeg/.bmp/.webp/.tiff` |
| 输出目录 | `OUTPUT_DIR` | `/path/to/output_dir` | 推理结果保存目录，自动创建子目录 `svgs/` 和 `rendered_pngs/` |
| 系统提示词 | `PROMPT` | （SVG 生成指令） | 发送给模型的文字提示，指导模型生成 SVG 代码 |
| 最大输出 token | `MAX_TOKENS` | `24576` | 单次推理最多生成的 token 数，SVG 代码较长建议保持较大值 |
| 采样温度 | `TEMPERATURE` | `0.6` | 控制输出随机性，范围 0~2，越小越确定，越大越多样 |
| Top-P 采样 | `TOP_P` | `0.9` | nucleus sampling 阈值，与 `temperature` 共同控制采样多样性 |
| 并发请求数 | `CONCURRENCY` | `64` | 同时发送给 API 的并发请求数，适当调大可提升吞吐量 |
| 失败重试次数 | `RETRY` | `3` | 单张图像请求失败后的最大重试次数 |
| 请求超时 | `TIMEOUT` | `3600` | 单次 API 请求的超时时间（秒），SVG 生成耗时较长建议设置大值 |
| 渲染宽度 | `RENDER_WIDTH` | `256` | SVG 渲染为 PNG 时的输出宽度（像素） |
| 渲染高度 | `RENDER_HEIGHT` | `256` | SVG 渲染为 PNG 时的输出高度（像素） |

---

## inference_img2svg.py — 完整参数列表

Python 推理脚本，可直接通过命令行参数调用，也可由 `run_img2svg.sh` 驱动。

### API 连接参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--base_url` | str | `http://0.0.0.0:10010/v1` | OpenAI 兼容 API 的 base URL |
| `--api_key` | str | `EMPTY` | API 鉴权密钥 |
| `--model_name` | str | `InternSVG` | API 请求中使用的模型名称 |

### 模型元数据参数（仅写入结果，不影响推理）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model_path` | str | — | 模型权重路径，记录在 `run_meta.json` 和 `results.jsonl` 中 |
| `--base_model_path` | str | `""` | 基座模型路径，若为空则自动使用 `model_path` 的值 |
| `--series` | str | `InternSVG` | 模型系列名称，用于多组实验结果的区分 |

### 数据路径参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--input_dir` | str | — | 输入图像目录，脚本会自动扫描其中所有支持格式的图像文件 |
| `--output_dir` | str | — | 输出根目录，自动创建以下子目录/文件：`svgs/`、`rendered_pngs/`、`results.jsonl`、`run_meta.json`、`run_summary.json`、`failed_svg.json` |

### 推理生成参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--prompt` | str | SVG 生成指令 | 输入给模型的文字提示词 |
| `--max_tokens` | int | `16384` | 最大生成 token 数 |
| `--temperature` | float | `0.6` | 采样温度，控制输出随机性 |
| `--top_p` | float | `0.9` | Top-P nucleus sampling 阈值 |
| `--repetition_penalty` | float | `1.0` | 重复惩罚系数，>1 抑制重复内容，防止模型生成冗余 SVG 路径 |
| `--frequency_penalty` | float | `0.0` | 频率惩罚，按 token 出现频次降低其概率（仅非 0 时生效） |
| `--presence_penalty` | float | `0.0` | 存在惩罚，对已出现过的 token 施加固定惩罚（仅非 0 时生效） |

### 并发与容错参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--concurrency` | int | `128` | 线程池大小，即同时发出的并发 API 请求数 |
| `--retry` | int | `3` | 单张图像请求失败时的最大重试次数，重试间隔 2 秒 |
| `--timeout` | int | `600` | API 请求超时时间（秒） |

### 渲染参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--render_width` | int | `448` | SVG 渲染为 PNG 的目标宽度（像素），需安装 `cairosvg` |
| `--render_height` | int | `448` | SVG 渲染为 PNG 的目标高度（像素），需安装 `cairosvg` |

### 断点续推参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--resume` | flag | `False` | 开启后跳过 `svgs/` 目录中已存在对应 `.svg` 文件的图像，支持中断后继续推理 |

---

## 输出目录结构

```
output_dir/
├── run_meta.json        # 本次运行的完整参数记录
├── run_summary.json     # 推理完成后的统计汇总（成功/失败数、耗时等）
├── results.jsonl        # 每张图像的详细推理记录（逐行 JSON）
├── failed_svg.json      # SVG 渲染失败的图像列表及错误信息
├── svgs/                # 模型生成的 SVG 文件（文件名与输入图像 stem 一致）
└── rendered_pngs/       # SVG 渲染后的 PNG 文件
```

## 依赖

```bash
pip install openai cairosvg Pillow
# 部署服务需要安装 lmdeploy
pip install lmdeploy
```
