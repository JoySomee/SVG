"""
StarVector Batch Inference Script (DeepSpeed launcher, 无 NCCL 通信)

单卡：  python batch_inference.py --image_dir ...
多卡：  deepspeed --num_gpus=8 batch_inference.py --image_dir ...

每张 GPU 加载完整模型，按 LOCAL_RANK 分片数据，各卡完全独立推理，
无 NCCL 集合通信，不会出现超时。Rank 0 通过文件轮询汇总结果。
"""

import argparse
import json
import os
import glob
import time
from datetime import datetime
from pathlib import Path

import torch
import deepspeed
import cairosvg
from PIL import Image
from io import BytesIO
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoModelForCausalLM
from starvector.data.util import clean_svg


# ─────────────────────── Rank helpers (env vars only) ──────────────────

def get_rank():
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))

def get_local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))

def get_world_size():
    return int(os.environ.get("WORLD_SIZE", 1))

def is_main():
    return get_rank() == 0

def log(msg):
    if is_main():
        print(msg, flush=True)

def log_all(msg):
    print(f"[Rank {get_rank()}] {msg}", flush=True)


# ──────────────────────────── Dataset & Collate ────────────────────────

class ImageDataset(Dataset):
    def __init__(self, image_paths, processor):
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image_pil = Image.open(path).convert("RGB")
        pixel_values = self.processor(image_pil, return_tensors="pt")["pixel_values"].squeeze(0)
        return {"image": pixel_values, "path": path}


def collate_fn(batch):
    images = torch.stack([item["image"] for item in batch])
    paths = [item["path"] for item in batch]
    return {"image": images, "paths": paths}


def shard_dataset(dataset, rank, world_size):
    """按 rank 交错分片，不重复不遗漏。"""
    indices = list(range(rank, len(dataset), world_size))
    return Subset(dataset, indices)


# ──────────────────────── 渲染：固定尺寸，严格成功/失败 ──────────────────

def render_svg_to_png(svg_string, resolution, dpi=128, scale=2):
    try:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_string.encode("utf-8"),
            background_color="white",
            output_width=resolution,
            output_height=resolution,
            dpi=dpi,
            scale=scale,
        )
        return Image.open(BytesIO(png_bytes)).convert("RGB")
    except Exception:
        pass
    try:
        svg_cleaned = clean_svg(svg_string)
        png_bytes = cairosvg.svg2png(
            bytestring=svg_cleaned.encode("utf-8"),
            background_color="white",
            output_width=resolution,
            output_height=resolution,
            dpi=dpi,
            scale=scale,
        )
        return Image.open(BytesIO(png_bytes)).convert("RGB")
    except Exception:
        return None


# ──────────────────────────── 收集图片路径 ──────────────────────────────

def collect_image_paths(image_dir=None, images=None):
    paths = []
    if image_dir:
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.webp"):
            paths.extend(glob.glob(os.path.join(image_dir, ext)))
        paths.sort()
    if images:
        paths.extend(images)
    if not paths:
        raise FileNotFoundError(f"未找到任何图片。image_dir={image_dir}, images={images}")
    return paths


# ──────────────────────────────── Main ─────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="StarVector 批量推理（DeepSpeed 多卡）")
    parser.add_argument("--model_name", type=str, default="starvector/starvector-8b-im2svg")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--image_dir", type=str, default=None)
    parser.add_argument("--images", nargs="+", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="output_svgs")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="每张 GPU 的 batch size")
    parser.add_argument("--max_length", type=int, default=4000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--render_resolution", type=int, default=256)
    parser.add_argument("--render_dpi", type=int, default=128)
    parser.add_argument("--render_scale", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    # DeepSpeed 会注入 --local_rank，需要接收
    parser.add_argument("--local_rank", type=int, default=-1, help="DeepSpeed auto-injected")
    args = parser.parse_args()

    # ── Rank 信息（纯环境变量，无 NCCL） ──
    rank = get_rank()
    local_rank = get_local_rank()
    world_size = get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # ── 准备路径 ──
    image_paths = collect_image_paths(args.image_dir, args.images)
    log(f"共找到 {len(image_paths)} 张图片，使用 {world_size} 张 GPU")

    svg_dir = os.path.join(args.output_dir, "svg")
    png_dir = os.path.join(args.output_dir, "png")
    os.makedirs(svg_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    # ── 加载模型 ──
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    log_all(f"加载模型: {args.model_name} (dtype={args.dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch_dtype, trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    # ── DeepSpeed Inference 初始化 ──
    ds_engine = deepspeed.init_inference(
        model,
        mp_size=1,                          # 每卡完整模型（数据并行）
        dtype=torch_dtype,
        replace_with_kernel_inject=False,   # 保持原始架构，不替换 kernel
    )
    model = ds_engine.module

    processor = model.model.processor

    # ── 数据分片：按 rank 交错切分，各卡互不重叠 ──
    full_dataset = ImageDataset(image_paths, processor)
    shard = shard_dataset(full_dataset, rank, world_size)
    log_all(f"本卡分配 {len(shard)} 张图片 (总共 {len(full_dataset)})")

    dataloader = DataLoader(
        shard,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # ── 采样生成参数 ──
    generate_config = {
        "max_length": args.max_length,
        "do_sample": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
    }

    # ── 本卡推理 ──
    local_results = []
    local_success = 0
    local_fail = 0

    t_start = time.time()
    log(f"开始推理 (per-GPU batch_size={args.batch_size}, max_length={args.max_length}, "
        f"temperature={args.temperature}, top_p={args.top_p})")
    log("-" * 70)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            paths = batch["paths"]
            images = batch["image"].to(device).to(torch_dtype)

            model_batch = {"image": images}
            raw_svgs = model.model.generate_im2svg(model_batch, **generate_config)

            for raw_svg, img_path in zip(raw_svgs, paths):
                stem = Path(img_path).stem
                t_item = time.time()

                # 保存 SVG
                svg_path = os.path.join(svg_dir, f"{stem}.svg")
                with open(svg_path, "w", encoding="utf-8") as f:
                    f.write(raw_svg)

                # 渲染 PNG
                raster = render_svg_to_png(
                    raw_svg,
                    resolution=args.render_resolution,
                    dpi=args.render_dpi,
                    scale=args.render_scale,
                )

                record = {
                    "filename": stem,
                    "source_path": img_path,
                    "svg_path": svg_path,
                    "svg_length": len(raw_svg),
                    "rank": rank,
                }

                if raster is not None:
                    png_path = os.path.join(png_dir, f"{stem}.png")
                    raster.save(png_path)
                    record["render_status"] = "success"
                    record["png_path"] = png_path
                    record["png_resolution"] = args.render_resolution
                    local_success += 1
                else:
                    record["render_status"] = "fail"
                    record["png_path"] = None
                    local_fail += 1
                    log_all(f"[FAIL] {stem}: SVG 渲染失败，已跳过 PNG")

                record["time_s"] = round(time.time() - t_item, 3)
                local_results.append(record)

            elapsed = time.time() - t_start
            local_done = local_success + local_fail
            log_all(f"Batch {batch_idx + 1}/{len(dataloader)} | "
                    f"本卡已处理 {local_done}/{len(shard)} | "
                    f"成功 {local_success} 失败 {local_fail} | "
                    f"耗时 {elapsed:.1f}s")

    local_time = round(time.time() - t_start, 2)

    # ── 每张卡写自己的结果文件（无 NCCL 通信） ──
    rank_file = os.path.join(args.output_dir, f".results_rank{rank}.json")
    with open(rank_file, "w", encoding="utf-8") as f:
        json.dump({
            "rank": rank,
            "results": local_results,
            "success": local_success,
            "fail": local_fail,
            "time_s": local_time,
        }, f, ensure_ascii=False)

    log_all(f"推理完成: {local_success + local_fail} 张, "
            f"成功 {local_success}, 失败 {local_fail}, 耗时 {local_time}s")

    # ── Rank 0：轮询等待所有卡完成，汇总结果 ──
    if is_main():
        expected_files = [os.path.join(args.output_dir, f".results_rank{r}.json")
                          for r in range(world_size)]

        print("Rank 0: 等待所有 GPU 完成...", flush=True)
        while not all(os.path.exists(f) for f in expected_files):
            time.sleep(3)

        # 多等几秒确保文件写完
        time.sleep(2)

        all_results = []
        total_success = 0
        total_fail = 0
        max_time = 0.0

        for rp in expected_files:
            with open(rp, "r", encoding="utf-8") as f:
                data = json.load(f)
            all_results.extend(data["results"])
            total_success += data["success"]
            total_fail += data["fail"]
            max_time = max(max_time, data["time_s"])
            os.remove(rp)

        all_results.sort(key=lambda x: x["filename"])
        total_count = total_success + total_fail

        stats = {
            "model_name": args.model_name,
            "dtype": args.dtype,
            "num_gpus": world_size,
            "timestamp": datetime.now().isoformat(),
            "generate_config": {
                "do_sample": True,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "num_beams": args.num_beams,
                "max_length": args.max_length,
            },
            "render_config": {
                "resolution": args.render_resolution,
                "dpi": args.render_dpi,
                "scale": args.render_scale,
            },
            "summary": {
                "total": total_count,
                "render_success": total_success,
                "render_fail": total_fail,
                "success_rate": round(total_success / max(total_count, 1) * 100, 2),
                "total_time_s": max_time,
                "avg_time_per_image_s": round(max_time / max(total_count, 1), 2),
                "throughput_img_per_s": round(total_count / max(max_time, 0.01), 2),
            },
            "results": all_results,
        }

        stats_path = os.path.join(args.output_dir, "stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print("=" * 70)
        print(f"推理完成！({world_size} GPUs)")
        print(f"  总数: {total_count}  成功: {total_success}  失败: {total_fail}  "
              f"成功率: {stats['summary']['success_rate']}%")
        print(f"  总耗时: {max_time}s  平均: {stats['summary']['avg_time_per_image_s']}s/张  "
              f"吞吐: {stats['summary']['throughput_img_per_s']} img/s")
        print(f"  SVG 目录: {svg_dir}")
        print(f"  PNG 目录: {png_dir}")
        print(f"  统计文件: {stats_path}")


if __name__ == "__main__":
    main()
