# infer_live — LIVE 分层图像向量化

基于 [LIVE (Layerwise Image Vectorization and Editing)](https://github.com/Picsart-AI-Research/LIVE-Layerwise-Image-Vectorization) 方法，通过分层优化将光栅图像转换为 SVG 向量图形。

---

## 目录结构

```
infer_live/
└── LIVE-Layerwise-Image-Vectorization/    # LIVE 代码库（完整克隆）
    ├── LIVE/                               # 核心算法模块（实际推理在此）
    │   ├── run_multi_gpu.sh               # 批量多卡推理启动脚本（主入口）
    │   ├── launch_multi_gpu.py            # 多 GPU 调度器（图像分片 + 子进程）
    │   ├── batch_main.py                  # 单 GPU 批量推理主程序
    │   ├── main.py                        # 原始单图推理脚本
    │   ├── config/base.yaml               # 路径调度与优化超参配置
    │   └── utils.py / xing_loss.py        # 工具函数与交叉损失
    ├── DiffVG/                             # DiffVG 可微分渲染器（依赖）
    ├── README.md                           # LIVE 原始文档
    └── venv/                               # Python 虚拟环境
```

---

## LIVE 方法简介

LIVE 与普通 DiffVG 渲染的区别在于其**分层（Layerwise）**策略：

1. **逐层增加路径**：从少量路径开始，每轮优化后按调度新增路径，将新路径聚焦于当前重建误差最大的区域
2. **路径调度（Path Schedule）**：支持 `exp`（指数增长）、`repeat`（等间隔）、`list`（手动指定）三种模式
3. **全局精炼**：每阶段添加路径后对所有路径进行联合优化

相比简单的随机初始化 + 固定路径数优化，LIVE 能以更少路径达到更高重建质量。

---

## 快速开始

```bash
cd LIVE-Layerwise-Image-Vectorization/LIVE

# 修改 run_multi_gpu.sh 中的路径和参数，然后运行：
bash run_multi_gpu.sh
```

---

## `run_multi_gpu.sh` 参数说明

Shell 启动脚本，通过顶部变量配置推理行为，最终调用 `launch_multi_gpu.py`。

### 路径配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `CONFIG` | `config/base.yaml` | YAML 配置文件路径，包含优化超参和路径调度策略 |
| `EXPERIMENT` | `experiment_exp2_128` | 在 YAML 中选择的实验配置名，决定路径调度方式和最大路径数 |
| `INPUT_DIR` | （示例路径） | 输入图像目录，支持 PNG/JPG/JPEG/BMP/TIFF/WebP |
| `OUTPUT_DIR` | （示例路径） | 输出目录，直接写入最终结果，无中间暂存 |

### GPU 配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `GPUS` | `"0"` | 逗号分隔的 GPU 编号，如 `"0,1,2,3"`；**留空则自动检测所有可用 GPU** |
| `WORKERS_PER_GPU` | `1` | 每张 GPU 上并行的 worker 进程数，提升单 GPU 吞吐（适合图像尺寸小、显存充足时） |

### 优化参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SAVE_INTERVAL` | `100` | 每隔 N 次优化迭代保存一次中间结果（SVG + PNG），设为 0 则只保存最终结果 |
| `PATIENCE` | `50` | 早停阈值：连续 N 次迭代 loss 无改善时提前停止，`0` 为禁用早停 |
| `SEED` | `0` | 随机种子，控制路径初始化的可重现性 |
| `NUM_SEGMENTS` | `4` | 每条贝塞尔路径的分段数（控制点数 = NUM_SEGMENTS × 3），更大值表示路径形状更复杂 |

### 可选参数

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SEGINIT` | `""` | 路径初始化方式，空格分隔，如 `"random"` 或 `"circle"`；留空使用 YAML 中 `seginit.type` 的配置（默认 `circle`，半径 5） |

---

## `config/base.yaml` 关键配置说明

YAML 文件分为 `default` 全局默认值和多个具名 `experiment_*` 配置段，`--experiment` 参数选择对应配置段并**覆盖** default。

### default 全局参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_iter` | `500` | 每阶段优化迭代次数 |
| `use_ycrcb` | `false` | 是否在 YCrCb 颜色空间下计算损失（比 RGB 对亮度更敏感） |
| `seginit.type` | `circle` | 新路径初始形状：`circle`（圆形）或 `random`（随机多边形） |
| `seginit.radius` | `5` | 圆形初始化时的半径（像素） |
| `trainable.bg` | `false` | 是否优化背景颜色 |
| `trainable.stroke` | `false` | 是否优化描边宽度/颜色（`false` 时只优化填充路径） |
| `lr_base.point` | `1` | 贝塞尔控制点坐标的学习率 |
| `lr_base.color` | `0.01` | 填充颜色的学习率 |
| `loss.use_distance_weighted_loss` | `true` | 是否使用距离加权损失（对远离路径的像素给予更大权重） |
| `loss.xing_loss_weight` | `0.01` | 路径交叉惩罚权重，抑制路径自相交 |

### experiment 路径调度策略

| 实验名 | 调度类型 | 最大路径数 | 说明 |
|--------|---------|-----------|------|
| `experiment_exp2_32` | `exp`（指数） | 32 | 路径数按 2 的幂次增长（1→2→4→...→32），每阶段最多新增 16 条 |
| `experiment_exp2_64` | `exp`（指数） | 64 | 同上，最大路径 64，每阶段最多新增 16 条 |
| `experiment_exp2_128` | `exp`（指数） | 128 | **默认使用**，最大路径 128，每阶段最多新增 32 条 |
| `experiment_32x1` | `repeat`（均匀） | 32 | 每轮新增 1 条路径，总计 32 轮 |
| `experiment_16x1` | `repeat`（均匀） | 16 | 每轮新增 1 条路径，总计 16 轮 |
| `experiment_1357` | `list`（手动） | 7 | 依次按 [1, 3, 5, 7] 条路径逐步增加 |

> **建议**：`experiment_exp2_128` 在质量与速度之间取得较好平衡，适合大多数图像重建场景。路径数更少的配置（如 `_32x1`）更适合符号化/图标类图像。

---

## 多 GPU 并行机制

`launch_multi_gpu.py` 的调度策略：

1. **图像发现**：扫描 `INPUT_DIR`，收集所有支持格式的图像文件名（已排序）
2. **分片**：将图像列表均等切分为 `num_gpus × workers_per_gpu` 份
3. **软链接**：在 `/tmp/live_inputs_XXXX/` 下为每个 worker 创建仅含其分片图像的软链接目录，**不复制文件**
4. **子进程启动**：为每个 worker 设置 `CUDA_VISIBLE_DEVICES=<gpu_id>` 并启动 `batch_main.py`，日志写入 `OUTPUT_DIR/wN_gpuM.log`
5. **进度监控**：主进程轮询 `final_png/` 目录的文件数量，实时更新 tqdm 进度条，并读取各 worker 的临时统计文件 `.stats_wN.json` 显示每卡进度
6. **统计合并**：所有 worker 完成后，合并各 `.stats_wN.json` 为 `statistics.json`，包含成功/失败数、平均 loss、平均耗时
7. **清理**：自动删除 `/tmp/` 下的临时软链接目录，`OUTPUT_DIR` 完整保留

**注意**：每个 worker 的输出**直接写入最终 `OUTPUT_DIR`**，无中间暂存，崩溃不会丢失已完成的结果。

---

## 输出结构

```
OUTPUT_DIR/
├── final_svg/           # 最终 SVG 文件（每张图像一个）
├── final_png/           # 最终渲染 PNG（用于进度计数和质量检查）
├── intermediate/        # 中间过程快照（每 SAVE_INTERVAL 次迭代保存一次）
├── statistics.json      # 汇总统计（总图像数、成功/失败数、平均 loss、平均耗时）
└── wN_gpuM.log          # 各 worker 的详细运行日志
```

---

## 环境配置

LIVE 依赖 DiffVG 可微分渲染器，需在专用 conda 环境中运行：

```bash
cd LIVE-Layerwise-Image-Vectorization
# 激活内置 conda 环境（diffvg）
source /path/to/miniconda3/bin/activate diffvg

# 验证 DiffVG 安装
python -c "import pydiffvg; print('DiffVG OK')"
```

> `run_multi_gpu.sh` 若内置了 conda 激活命令，请修改为你本地的环境路径，例如 `source /path/to/miniconda3/bin/activate diffvg`。

---

## 注意事项

- LIVE 的计算量**显著高于**普通 DiffVG：`experiment_exp2_128` 配置下路径数最多 128，每阶段迭代 500 次，单张图像可能需要数分钟
- 多次独立采样时（用于 `evaluate_images.py` 的方差统计），每次运行请指定不同的 `OUTPUT_DIR`，如 `run1/`、`run2/`、`run3/`
- `statistics.json` 中的 `average_loss` 是像素重建 MSE loss 的均值，可作为质量参考指标（越低越好）
