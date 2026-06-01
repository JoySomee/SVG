# infer_diffvg — DiffVG 可微分向量图形批量渲染

基于 [DiffVG](https://github.com/BachiLi/diffvg) 的**梯度优化**方法，将光栅图像转换为 SVG 向量图形。与 LLM 推理不同，该方法通过反向传播最小化渲染图像与目标图像之间的 MSE 损失，逐步优化贝塞尔曲线的形状、颜色、宽度等参数。

---

## 文件列表

```
infer_diffvg/
└── batch_rendering.py    # 批量渲染主脚本（含多 GPU 调度、断点续传、自动重启）
```

---

## 工作原理

1. **初始化**：随机生成 `num_paths` 条贝塞尔曲线（blob 模式为闭合路径，stroke 模式为开放笔触）
2. **优化循环**：用 Adam 优化器对曲线的控制点坐标、描边宽度、填充/描边颜色进行梯度下降，最小化与目标图像的像素级 MSE 损失
3. **早停**：若连续 `patience` 步没有损失改善，提前停止
4. **保存**：将最优状态输出为 SVG 和 PNG，同时保存每 `save_every` 步的中间结果

---

## 快速开始

```bash
# 单卡/多卡（自动检测）
python batch_rendering.py /path/to/images -o /path/to/output

# 指定 GPU
python batch_rendering.py /path/to/images -o /path/to/output --gpus 0,1,2,3

# 使用 blob（闭合路径）模式
python batch_rendering.py /path/to/images -o /path/to/output --use_blob

# 强制 CPU 模式
python batch_rendering.py /path/to/images -o /path/to/output --cpu -j 8
```

---

## 参数说明

### 必选参数

| 参数 | 说明 |
|------|------|
| `input_dir` | （位置参数）输入图像目录，支持 `.png` / `.jpg` / `.jpeg` / `.bmp` |

### 可选参数

#### 输出

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-o` / `--output_dir` | `results/batch_rendering` | 输出根目录。子目录结构见下方"输出文件"部分 |
| `--output_size` | `256` | 最终输出 PNG 的边长（像素，正方形）。目标图像也会在渲染前缩放到此尺寸 |

#### 路径与形状

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_paths` | `512` | SVG 中贝塞尔路径的总数量。值越大细节越丰富，但内存占用和渲染时间线性增长 |
| `--use_blob` | `False`（flag） | 启用后使用**闭合路径**（blob 模式，类似色块），每条路径有 fill_color；默认使用**开放笔触**（stroke 模式），每条路径有 stroke_width 和 stroke_color |
| `--max_width` | `1.0` | stroke 模式下笔触宽度的**上限**（像素）。blob 模式忽略此参数 |

#### 优化超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_iter` | `500` | 最大梯度下降迭代次数（每张图） |
| `--patience` | `50` | 早停耐心值：若连续 N 步无损失改善则提前终止，防止无效迭代 |
| `--save_every` | `20` | 每隔 N 步保存一次中间结果到 `intermediate/<stem>/iter_N.{svg,png}` |

#### 并行与硬件

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--gpus` | （全部可用 GPU） | 指定使用的 GPU 编号，逗号分隔，例如 `0,1,2,3`。若不指定则使用 `torch.cuda.device_count()` 检测到的全部 GPU |
| `--cpu` | `False`（flag） | 强制使用 CPU 模式，此时改用 `multiprocessing.Pool` 并行 |
| `-j` / `--workers` | CPU 核数 / 2 | CPU 模式下的并行进程数。仅在 `--cpu` 时生效 |

---

## 输出文件

```
output_dir/
├── final_svg/
│   └── <stem>.svg          # 最优状态的 SVG 文件
├── final_png/
│   └── <stem>.png          # 由 final_svg 用 cairosvg 渲染的 PNG（output_size × output_size）
├── intermediate/
│   └── <stem>/
│       ├── iter_0.svg       # 第 0 步的中间状态
│       ├── iter_0.png
│       ├── iter_20.svg      # 每 save_every 步保存一次
│       └── ...
├── sample_stats.jsonl       # 每张成功图像的统计（infer_seconds、total_steps、loss）
├── report.json              # 汇总报告（成功数、失败数、耗时分布）
└── gpu<N>.log               # 各 GPU 工作进程的详细日志（多 GPU 模式）
```

---

## 断点续传

脚本启动时自动检查 `final_png/` 目录，跳过已有输出的图像，无需手动标记。

---

## 多 GPU 调度机制

- **原理**：主进程通过 `subprocess.Popen` 为每张 GPU 启动一个独立子进程，并在启动前设置 `CUDA_VISIBLE_DEVICES`，避免 CUDA 上下文污染
- **任务分片**：将待处理图像轮询分配到各 GPU
- **自动重启**：子进程异常退出（包括 exit code 42 的 CUDA 错误）后，主进程自动重启并仅处理未完成的图像；每个 GPU 最多重启 50 次
- **超时检测**：若某 GPU 子进程超过 360 秒无进展（如 CUDA 卡死），主进程发送 `SIGKILL` 强制终止并重启
- **Exit code 42**：子进程捕获到 CUDA 不可恢复错误时，调用 `os._exit(42)` 立即退出（跳过所有 Python 清理，避免 CUDA 操作挂起），主进程据此识别 CUDA 故障

---

## 依赖

```bash
pip install torch pydiffvg scikit-image cairosvg tqdm
```

> `pydiffvg` 需从源码编译：https://github.com/BachiLi/diffvg
