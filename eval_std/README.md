# eval_std — 多次推理结果的图像评估框架

对同一模型的**多次独立推理结果**（默认 3 次）与 Ground Truth 进行逐图像比较，并汇总各指标的统计值（均值、方差、标准差）。

---

## 目录结构

```
eval_std/
├── evaluate_images.py      # 核心评估脚本
├── run_eval.sh             # 启动脚本（填写路径后直接运行）
├── infer_live/             # LIVE 模型推理脚本
├── infer_internsvg/        # InternSVG 模型推理脚本
├── infer_omnisvg/          # OmniSVG 模型推理脚本
├── infer_starvector/       # StarVector 模型推理脚本
├── infer_diffvg/           # DiffVG 模型推理脚本
├── infer_qwen25/           # Qwen2.5-VL 模型推理脚本
└── infer_qwen3/            # Qwen3 模型推理脚本
```

---

## 评估指标

| 指标 | 说明 | 是否需要 API |
|------|------|-------------|
| **MSE** | 均方误差，越低越好 | 否 |
| **PSNR** | 峰值信噪比（dB），越高越好 | 否 |
| **SSIM** | 结构相似性，范围 [0, 1]，越高越好 | 否 |
| **L2 Score** | `exp(-α·MSE)`，范围 (0, 1]，越高越好 | 否 |
| **CLIP Score** | CLIP 语义相似度（归一化到 [0,1]），越高越好 | 是（CLIP API）|
| **DINO Score** | DINOv2 特征相似度（归一化到 [0,1]），越高越好 | 是（DINO API）|
| **LPIPS Score** | 感知相似度得分（归一化到 [0,1]），越高越好 | 是（LPIPS API）|
| **LPIPS Distance** | 感知距离，越低越好 | 是（LPIPS API）|

> **缺失预测图像的处理**：若某次推理中某张图像缺失，自动以纯黑图替代参与计算，并在结果中标记 `is_missing: true`。

---

## 快速开始

### 1. 配置路径

编辑 `run_eval.sh`，填写以下 4 个目录路径：

```bash
GT_DIR="/path/to/ground_truth_images"   # GT 图像目录
PRED_DIR_1="/path/to/run1/images"       # 第 1 次推理结果目录
PRED_DIR_2="/path/to/run2/images"       # 第 2 次推理结果目录
PRED_DIR_3="/path/to/run3/images"       # 第 3 次推理结果目录
OUTPUT_JSON="exp_result/eval_results.json"  # 输出文件路径
```

### 2. 配置超参数（可选）

```bash
CANVAS_SIZE=256    # 图像统一缩放尺寸（像素）
ALPHA_T=3.0        # L2 Score 的衰减系数 α
```

### 3. 配置 API 地址（可选，跳过则不计算对应指标）

```bash
CLIP_API_URL="http://<host>:<port>"
DINO_API_URL="http://<host>:<port>"
LPIPS_API_URL="http://<host>:<port>"
```

### 4. 运行

```bash
bash run_eval.sh
```

---

## 直接调用 Python 脚本

```bash
python evaluate_images.py \
    --gt_dir      /path/to/gt \
    --pred_dirs   /path/to/run1 /path/to/run2 /path/to/run3 \
    --output_json results.json \
    --canvas_size 256 \
    --alpha_t     3.0 \
    --clip_api_url  http://<host>:<clip_port> \
    --dino_api_url  http://<host>:<dino_port> \
    --lpips_api_url http://<host>:<lpips_port>
```

所有 `--*_api_url` 参数均为可选，省略则跳过对应指标。

---

## 输出格式

结果以 JSON 文件保存，结构如下：

```json
{
  "config": {
    "gt_dir": "...",
    "pred_dirs": ["run1/", "run2/", "run3/"],
    "canvas_size": 256,
    "alpha_t": 3.0,
    "num_samples": 3,
    "num_gt_images": 500
  },
  "summary": {
    "num_matched_all_samples": 498,
    "num_with_missing": 2,
    "global_average": {
      "mse": 0.012,  "mse_var": 0.0001,
      "psnr": 32.5,  "psnr_var": 0.5,
      "ssim": 0.91,  "ssim_var": 0.002,
      "l2_score": 0.964, ...
    },
    "per_sample_average": [
      { "sample_index": 0, "pred_dir": "run1/", "metrics": { ... } },
      { "sample_index": 1, "pred_dir": "run2/", "metrics": { ... } },
      { "sample_index": 2, "pred_dir": "run3/", "metrics": { ... } }
    ],
    "cross_sample_variance": {
      "mse_var": 0.00001, "mse_std": 0.003,
      "psnr_var": 0.12,   "psnr_std": 0.35,
      ...
    }
  },
  "matched_names": ["img_001", "img_002", ...],
  "missing_info": { "img_003": [1] },
  "per_image_details": [
    {
      "name": "img_001",
      "gt_path": "...",
      "missing_in_samples": [],
      "average_metrics": { "mse": ..., "psnr": ..., ... },
      "per_sample": [
        { "sample_index": 0, "pred_path": "...", "mse": ..., ... },
        { "sample_index": 1, ... },
        { "sample_index": 2, ... }
      ]
    }
  ]
}
```

### 关键统计字段说明

| 字段 | 说明 |
|------|------|
| `summary.global_average` | 所有图像、所有推理次数的综合均值及图像内方差均值 |
| `summary.per_sample_average` | 每次推理在所有图像上的平均指标 |
| `summary.cross_sample_variance` | **3 次推理的组间均值**的方差与标准差，衡量推理稳定性 |
| `per_image_details[*].average_metrics` | 单张图像在 3 次推理间的均值和方差 |

---

## 依赖

```bash
pip install numpy pillow scipy requests
```

---

## API 服务接口规范

三个外部评估服务均遵循统一接口，路径为 `POST /v1/similarity`：

**请求体：**
```json
{
  "pairs": [
    { "image_a_b64": "<base64 PNG>", "image_b_b64": "<base64 PNG>" }
  ],
  "normalize_to_01": true
}
```

**响应体：**
```json
{
  "results": [
    { "similarity": 0.87 }        // CLIP
    // 或 { "score": 0.92 }       // DINO / LPIPS
    // 或 { "score": 0.75, "lpips_distance": 0.12 }  // LPIPS
  ]
}
```
