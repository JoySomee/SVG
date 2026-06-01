# StarVector 批量推理

使用 DeepSpeed 数据并行在多张 GPU 上批量运行 StarVector im2svg 推理，将输入图片转换为 SVG，并同步渲染为 PNG。各卡独立推理，无 NCCL 集合通信，不会出现分布式超时问题。

---

## 快速启动

**单卡**
```bash
python batch_inference.py --image_dir /path/to/images --output_dir /path/to/output
```

**多卡（推荐通过 Shell 脚本）**
```bash
# 先修改 run_batch_inference.sh 中的路径和参数，再执行：
bash run_batch_inference.sh
```

**多卡（手动 deepspeed 命令）**
```bash
deepspeed --num_gpus=8 batch_inference.py \
    --image_dir /path/to/images \
    --output_dir /path/to/output
```

---

## 输出目录结构

```
output_dir/
├── svg/          # 生成的 SVG 文件（每张输入图片对应一个 .svg）
├── png/          # SVG 渲染后的 PNG 文件（渲染失败则跳过）
└── stats.json    # 汇总统计：配置、成功率、吞吐量、每张图片的详细记录
```

---

## 参数说明

### `batch_inference.py` 参数

#### 模型配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--model_name` | str | `starvector/starvector-8b-im2svg` | 模型名称或本地路径，传给 `AutoModelForCausalLM.from_pretrained()` |
| `--dtype` | str | `bfloat16` | 模型权重与推理精度，可选 `float16` / `bfloat16` / `float32`。`bfloat16` 在 A100/H100 上推荐使用 |

#### 输入

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--image_dir` | str | `None` | 输入图片目录，自动扫描 `*.png / *.jpg / *.jpeg / *.bmp / *.webp`，与 `--images` 可同时使用 |
| `--images` | str（多值） | `None` | 逐个指定图片路径，例如 `--images a.png b.jpg`，与 `--image_dir` 可同时使用 |

> `--image_dir` 和 `--images` 至少提供一个，否则报错退出。

#### 输出

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--output_dir` | str | `output_svgs` | 结果根目录，脚本会在其中自动创建 `svg/`、`png/` 子目录，并写入 `stats.json` |

#### 文本生成（解码）参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--max_length` | int | `4000` | 生成 token 的最大长度（含输入 prompt），SVG 越复杂所需长度越大，建议设为 `8192`~`16384` |
| `--temperature` | float | `0.6` | 采样温度，值越高输出越随机，值越低越保守确定；设为 `1.0` 时为原始分布 |
| `--top_p` | float | `0.9` | Nucleus Sampling 概率阈值，仅从累积概率前 `top_p` 的 token 中采样，降低离群输出 |
| `--num_beams` | int | `1` | Beam Search 束宽，`1` 表示纯采样（与 `do_sample=True` 配合），大于 `1` 时为束搜索（会关闭采样） |

#### SVG 渲染参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--render_resolution` | int | `256` | 渲染 PNG 的宽高（像素），输出为正方形 |
| `--render_dpi` | int | `128` | 渲染 DPI，影响矢量元素的细节密度，`render_scale` 较大时可适当降低 |
| `--render_scale` | int | `2` | cairosvg 渲染缩放倍数，`2` 表示先以 2× 分辨率渲染再输出，减少锯齿 |

#### 分布式 / 数据加载参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--batch_size` | int | `4` | **单张 GPU** 的 batch size，实际总 batch = `batch_size × NUM_GPUS` |
| `--num_workers` | int | `4` | DataLoader 的并行预取工作进程数，受限于 CPU 核数，通常 `4`~`8` 即可 |
| `--local_rank` | int | `-1` | DeepSpeed 启动时自动注入，**无需手动设置** |

---

### `run_batch_inference.sh` 变量

Shell 脚本对 Python 参数做了二次封装，同时管理 GPU 可见性和 DeepSpeed 启动选项。

#### 路径配置

| 变量 | 说明 |
|------|------|
| `MODEL_NAME` | 模型本地路径，例如 `/path/to/starvector-8b-im2svg` |
| `IMAGE_DIR` | 输入图片目录路径 |
| `OUTPUT_DIR` | 结果输出根目录路径 |

#### 精度

| 变量 | 说明 |
|------|------|
| `DTYPE` | 模型精度，默认 `bfloat16`，对应 `--dtype` |

#### 采样解码参数

| 变量 | 说明 |
|------|------|
| `TEMPERATURE` | 采样温度，对应 `--temperature` |
| `TOP_P` | Nucleus Sampling 阈值，对应 `--top_p` |
| `NUM_BEAMS` | Beam Search 束宽，对应 `--num_beams` |
| `MAX_LENGTH` | 最大生成 token 数，对应 `--max_length` |

#### 渲染配置

| 变量 | 说明 |
|------|------|
| `RENDER_RESOLUTION` | 输出 PNG 分辨率（宽=高），对应 `--render_resolution` |
| `RENDER_DPI` | 渲染 DPI，对应 `--render_dpi` |
| `RENDER_SCALE` | cairosvg 缩放倍数，对应 `--render_scale` |

#### 分布式配置

| 变量 | 说明 |
|------|------|
| `NUM_GPUS` | 参与推理的 GPU 数量，传给 `deepspeed --num_gpus` |
| `BATCH_SIZE_PER_GPU` | 单卡 batch size，对应 `--batch_size` |
| `NUM_WORKERS` | DataLoader 预取工作进程数，对应 `--num_workers` |
| `CUDA_VISIBLE_DEVICES` | 指定可见 GPU 编号，例如 `0,1,2,3`，需与 `NUM_GPUS` 数量一致 |

> `run_batch_inference.sh` 固定使用端口 `29500`（`--master_port=29500`）作为 DeepSpeed 进程通信端口，若该端口被占用请手动修改脚本中的值。

---

## 常见调参建议

| 场景 | 建议 |
|------|------|
| SVG 被截断 | 增大 `MAX_LENGTH`，如设为 `16384` |
| 显存不足 (OOM) | 减小 `BATCH_SIZE_PER_GPU`，或将 `DTYPE` 从 `float32` 改为 `bfloat16` |
| PNG 渲染失败率高 | 脚本会自动调用 `clean_svg` 二次尝试；若仍失败，可检查 cairosvg 版本 |
| 推理结果过于随机 | 降低 `TEMPERATURE`（如 `0.3`~`0.5`），或降低 `TOP_P`（如 `0.8`） |
| 追求确定性输出 | 设 `TEMPERATURE=1.0`，`NUM_BEAMS=4`（束搜索），同时 `do_sample` 会被关闭 |
