#!/usr/bin/env python3
"""
Evaluate generated images against ground-truth images.

Metrics computed per image pair:
  - MSE, PSNR, SSIM, L2 score  (local, no API needed)
  - CLIP similarity             (requires CLIP API)
  - DINO similarity             (requires DINO API)
  - LPIPS distance/score        (requires LPIPS API)

Usage:
    python evaluate_images.py \
        --gt_dir /path/to/gt_images \
        --pred_dirs /path/to/sample1 /path/to/sample2 /path/to/sample3 \
        --output_json /path/to/results.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests
from PIL import Image
from scipy.ndimage import uniform_filter

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

# ========================== Image I/O ==========================

def load_image(path: str, size: int) -> Image.Image:
    """Load an image, drop alpha channel onto white background, resize to (size, size)."""
    img = Image.open(path)
    # Composite onto white to remove alpha
    rgba = img.convert("RGBA")
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
    return rgb


def make_black_image(size: int) -> Image.Image:
    """Create a pure-black RGB image."""
    return Image.new("RGB", (size, size), (0, 0, 0))


def pil_to_png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def collect_images(directory: str) -> dict[str, str]:
    """Return {stem: full_path} for all image files in directory."""
    result = {}
    for entry in sorted(os.listdir(directory)):
        p = Path(directory) / entry
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            result[p.stem] = str(p)
    return result


# ========================== Local Metrics ==========================

def compute_mse(target: Image.Image, pred: Image.Image) -> float:
    a = np.asarray(target, dtype=np.float32) / 255.0
    b = np.asarray(pred, dtype=np.float32) / 255.0
    return float(np.mean((a - b) ** 2))


def compute_l2_score(mse: float, alpha_t: float) -> float:
    return float(math.exp(-alpha_t * mse))


def compute_psnr(mse: float) -> float:
    if mse <= 0:
        return 100.0
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim(target: Image.Image, pred: Image.Image, win_size: int = 11) -> float:
    a = np.asarray(target, dtype=np.float64) / 255.0
    b = np.asarray(pred, dtype=np.float64) / 255.0
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    channels = []
    for c in range(a.shape[2]):
        x, y = a[:, :, c], b[:, :, c]
        mu_x = uniform_filter(x, size=win_size)
        mu_y = uniform_filter(y, size=win_size)
        sigma_x_sq = np.maximum(uniform_filter(x ** 2, size=win_size) - mu_x ** 2, 0.0)
        sigma_y_sq = np.maximum(uniform_filter(y ** 2, size=win_size) - mu_y ** 2, 0.0)
        sigma_xy = uniform_filter(x * y, size=win_size) - mu_x * mu_y
        num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
        den = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x_sq + sigma_y_sq + C2)
        channels.append(float((num / den).mean()))
    return float(np.mean(channels))


# ========================== API Metrics ==========================

_clip_session: Optional[requests.Session] = None
_dino_session: Optional[requests.Session] = None
_lpips_session: Optional[requests.Session] = None


def _get_session(name: str) -> requests.Session:
    global _clip_session, _dino_session, _lpips_session
    if name == "clip":
        if _clip_session is None:
            _clip_session = requests.Session()
        return _clip_session
    elif name == "dino":
        if _dino_session is None:
            _dino_session = requests.Session()
        return _dino_session
    else:
        if _lpips_session is None:
            _lpips_session = requests.Session()
        return _lpips_session


def _ensure_endpoint(url: str) -> str:
    url = url.strip()
    if url.endswith("/v1/similarity"):
        return url
    return url.rstrip("/") + "/v1/similarity"


def compute_clip(target: Image.Image, pred: Image.Image, api_url: str, timeout: float) -> float:
    payload = {"pairs": [{"image_a_b64": pil_to_png_b64(target), "image_b_b64": pil_to_png_b64(pred)}], "normalize_to_01": True}
    resp = _get_session("clip").post(_ensure_endpoint(api_url), json=payload, timeout=timeout)
    resp.raise_for_status()
    item = resp.json()["results"][0]
    if item.get("error"):
        raise RuntimeError(item["error"])
    return float(item["similarity"])


def compute_dino(target: Image.Image, pred: Image.Image, api_url: str, timeout: float) -> float:
    payload = {"pairs": [{"image_a_b64": pil_to_png_b64(target), "image_b_b64": pil_to_png_b64(pred)}], "normalize_to_01": True}
    resp = _get_session("dino").post(_ensure_endpoint(api_url), json=payload, timeout=timeout)
    resp.raise_for_status()
    item = resp.json()["results"][0]
    if item.get("error"):
        raise RuntimeError(item["error"])
    return float(item["score"])


def compute_lpips(target: Image.Image, pred: Image.Image, api_url: str, timeout: float) -> tuple[float, float]:
    payload = {"pairs": [{"image_a_b64": pil_to_png_b64(target), "image_b_b64": pil_to_png_b64(pred)}], "normalize_to_01": True}
    resp = _get_session("lpips").post(_ensure_endpoint(api_url), json=payload, timeout=timeout)
    resp.raise_for_status()
    item = resp.json()["results"][0]
    if item.get("error"):
        raise RuntimeError(item["error"])
    return float(item["score"]), float(item.get("lpips_distance", 0.0))


# ========================== Evaluation ==========================

def evaluate_pair(
    gt_path: str,
    pred_path: Optional[str],
    canvas_size: int = 256,
    alpha_t: float = 3.0,
    clip_api_url: Optional[str] = None,
    clip_api_timeout: float = 30.0,
    dino_api_url: Optional[str] = None,
    dino_api_timeout: float = 30.0,
    lpips_api_url: Optional[str] = None,
    lpips_api_timeout: float = 30.0,
) -> dict[str, Any]:
    """Compute all metrics for one (gt, pred) pair."""
    target_rgb = load_image(gt_path, canvas_size)

    is_missing = pred_path is None
    if is_missing:
        pred_rgb = make_black_image(canvas_size)
    else:
        pred_rgb = load_image(pred_path, canvas_size)

    mse = compute_mse(target_rgb, pred_rgb)
    l2_score = compute_l2_score(mse, alpha_t)
    psnr = compute_psnr(mse)
    ssim = compute_ssim(target_rgb, pred_rgb)

    result: dict[str, Any] = {
        "gt_path": gt_path,
        "pred_path": pred_path,
        "is_missing": is_missing,
        "mse": mse,
        "psnr": psnr,
        "ssim": ssim,
        "l2_score": l2_score,
        "clip_score": None,
        "dino_score": None,
        "lpips_score": None,
        "lpips_distance": None,
    }

    if clip_api_url:
        try:
            result["clip_score"] = compute_clip(target_rgb, pred_rgb, clip_api_url, clip_api_timeout)
        except Exception as e:
            result["clip_error"] = str(e)

    if dino_api_url:
        try:
            result["dino_score"] = compute_dino(target_rgb, pred_rgb, dino_api_url, dino_api_timeout)
        except Exception as e:
            result["dino_error"] = str(e)

    if lpips_api_url:
        try:
            score, dist = compute_lpips(target_rgb, pred_rgb, lpips_api_url, lpips_api_timeout)
            result["lpips_score"] = score
            result["lpips_distance"] = dist
        except Exception as e:
            result["lpips_error"] = str(e)

    return result


def average_metrics(results_list: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = ["mse", "psnr", "ssim", "l2_score", "clip_score", "dino_score", "lpips_score", "lpips_distance"]
    avg = {}
    for key in metric_keys:
        values = [r[key] for r in results_list if r.get(key) is not None]
        avg[key] = float(np.mean(values)) if values else None
        avg[f"{key}_var"] = float(np.var(values)) if len(values) >= 2 else None
    return avg


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated images against GT.")
    parser.add_argument("--gt_dir", type=str, required=True, help="Ground truth image directory")
    parser.add_argument("--pred_dirs", type=str, nargs="+", required=True,
                        help="Prediction image directories (one per sample)")
    parser.add_argument("--output_json", type=str, default="eval_results.json", help="Output JSON path")
    parser.add_argument("--canvas_size", type=int, default=256)
    parser.add_argument("--alpha_t", type=float, default=3.0)
    parser.add_argument("--clip_api_url", type=str, default=None)
    parser.add_argument("--clip_api_timeout", type=float, default=30.0)
    parser.add_argument("--dino_api_url", type=str, default=None)
    parser.add_argument("--dino_api_timeout", type=float, default=30.0)
    parser.add_argument("--lpips_api_url", type=str, default=None)
    parser.add_argument("--lpips_api_timeout", type=float, default=30.0)
    args = parser.parse_args()

    gt_images = collect_images(args.gt_dir)
    if not gt_images:
        print(f"ERROR: No images found in GT directory: {args.gt_dir}", file=sys.stderr)
        sys.exit(1)

    num_samples = len(args.pred_dirs)
    pred_images_list = [collect_images(d) for d in args.pred_dirs]
    gt_names = sorted(gt_images.keys())

    per_image_details: list[dict[str, Any]] = []
    all_matched: list[str] = []
    all_missing: dict[str, list[int]] = {}

    total = len(gt_names)
    for i, name in enumerate(gt_names):
        gt_path = gt_images[name]
        sample_results: list[dict[str, Any]] = []
        missing_in_samples: list[int] = []

        for s_idx, pred_images in enumerate(pred_images_list):
            pred_path = pred_images.get(name)
            if pred_path is None:
                missing_in_samples.append(s_idx)

            res = evaluate_pair(
                gt_path=gt_path,
                pred_path=pred_path,
                canvas_size=args.canvas_size,
                alpha_t=args.alpha_t,
                clip_api_url=args.clip_api_url,
                clip_api_timeout=args.clip_api_timeout,
                dino_api_url=args.dino_api_url,
                dino_api_timeout=args.dino_api_timeout,
                lpips_api_url=args.lpips_api_url,
                lpips_api_timeout=args.lpips_api_timeout,
            )
            res["sample_index"] = s_idx
            sample_results.append(res)

        avg = average_metrics(sample_results)

        if missing_in_samples:
            all_missing[name] = missing_in_samples
        else:
            all_matched.append(name)

        per_image_details.append({
            "name": name,
            "gt_path": gt_path,
            "missing_in_samples": missing_in_samples,
            "average_metrics": avg,
            "per_sample": sample_results,
        })

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] processed", file=sys.stderr)

    # Global average across all images
    all_avg_per_image = [d["average_metrics"] for d in per_image_details]
    global_avg = average_metrics(all_avg_per_image)

    # Per-sample global averages
    per_sample_global: list[dict[str, Any]] = []
    for s_idx in range(num_samples):
        sample_all = [d["per_sample"][s_idx] for d in per_image_details]
        per_sample_global.append({
            "sample_index": s_idx,
            "pred_dir": args.pred_dirs[s_idx],
            "metrics": average_metrics(sample_all),
        })

    # Cross-sample variance: variance of the 3 sample group means
    metric_keys = ["mse", "psnr", "ssim", "l2_score", "clip_score", "dino_score", "lpips_score", "lpips_distance"]
    cross_sample_var: dict[str, Any] = {}
    for key in metric_keys:
        sample_means = [sg["metrics"][key] for sg in per_sample_global if sg["metrics"].get(key) is not None]
        cross_sample_var[f"{key}_var"] = float(np.var(sample_means)) if len(sample_means) >= 2 else None
        cross_sample_var[f"{key}_std"] = float(np.std(sample_means)) if len(sample_means) >= 2 else None

    output = {
        "config": {
            "gt_dir": args.gt_dir,
            "pred_dirs": args.pred_dirs,
            "canvas_size": args.canvas_size,
            "alpha_t": args.alpha_t,
            "num_samples": num_samples,
            "num_gt_images": len(gt_names),
        },
        "summary": {
            "num_matched_all_samples": len(all_matched),
            "num_with_missing": len(all_missing),
            "global_average": global_avg,
            "per_sample_average": per_sample_global,
            "cross_sample_variance": cross_sample_var,
        },
        "matched_names": all_matched,
        "missing_info": all_missing,
        "per_image_details": per_image_details,
    }

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {args.output_json}")
    print(f"  GT images:     {len(gt_names)}")
    print(f"  Fully matched: {len(all_matched)}")
    print(f"  With missing:  {len(all_missing)}")
    print(f"  Global average metrics:")
    for k, v in global_avg.items():
        if v is not None:
            print(f"    {k}: {v:.6f}")
    print(f"  Cross-sample variance (between {num_samples} group means):")
    for k, v in cross_sample_var.items():
        if v is not None:
            print(f"    {k}: {v:.6f}")


if __name__ == "__main__":
    main()
