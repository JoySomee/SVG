#!/usr/bin/env python3
"""
InternSVG img2svg 推理脚本
读取输入图像目录 → 调用 OpenAI 兼容 API → 输出 SVG + 渲染 PNG + 统计 JSON

输出格式与参考实验保持一致:
  run_meta.json, run_summary.json, results.jsonl, failed_svg.json, svgs/, rendered_pngs/
"""

import argparse
import base64
import json
import os
import re
import sys
import time
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from openai import OpenAI

try:
    import cairosvg
except ImportError:
    cairosvg = None
    print("[WARN] cairosvg not installed — SVG rendering will be skipped", file=sys.stderr)

try:
    from PIL import Image
except ImportError:
    Image = None
    print("[WARN] Pillow not installed — image dimensions will be 0", file=sys.stderr)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}


def encode_image_b64(path: str) -> str:
    """Read image, convert RGBA to RGB with white background, return base64 PNG."""
    if Image is not None:
        with Image.open(path) as img:
            if img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")
            import io
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_info(path: str):
    """Return (width, height, size_bytes)."""
    size_bytes = os.path.getsize(path)
    if Image is not None:
        with Image.open(path) as img:
            w, h = img.size
    else:
        w, h = 0, 0
    return w, h, size_bytes


def extract_svg(text: str):
    """Extract <svg>…</svg> from model response. Returns (svg_text, svg_complete)."""
    if text is None:
        return None, False
    m = re.search(r"<svg[^>]*>.*?</svg>", text, re.DOTALL)
    if m:
        return m.group(0), True
    # 可能模型输出的 SVG 被截断
    m2 = re.search(r"<svg[^>]*>.*", text, re.DOTALL)
    if m2:
        return m2.group(0), False
    return None, False


def is_valid_svg(path: str) -> bool:
    try:
        ET.parse(path)
        return True
    except ET.ParseError:
        return False


def render_svg_to_png(svg_path: str, png_path: str, width: int = 448, height: int = 448):
    """Render SVG → PNG. Returns None on success, error string on failure."""
    if cairosvg is None:
        return "cairosvg not installed"
    try:
        if not is_valid_svg(svg_path):
            return f"Invalid SVG XML: {svg_path}"
        cairosvg.svg2png(
            url=svg_path,
            write_to=png_path,
            background_color="white",
            output_width=width,
            output_height=height,
        )
        return None
    except Exception as e:
        return f"cairosvg error: {e}"


# Thread-safe JSONL writer
_jsonl_lock = threading.Lock()


def append_jsonl(path: str, obj: dict):
    line = json.dumps(obj, ensure_ascii=False)
    with _jsonl_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# Single-image inference
# ---------------------------------------------------------------------------

def process_one_image(
    image_path: str,
    input_dir: str,
    output_dir: str,
    client: OpenAI,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    frequency_penalty: float,
    presence_penalty: float,
    retry: int,
    series: str,
    model_path: str,
    base_model_path: str,
):
    stem = Path(image_path).stem
    svg_path = os.path.join(output_dir, "svgs", f"{stem}.svg")
    results_path = os.path.join(output_dir, "results.jsonl")

    image_rel = os.path.relpath(image_path, input_dir)
    image_name = os.path.basename(image_path)
    img_w, img_h, img_bytes = get_image_info(image_path)

    b64 = encode_image_b64(image_path)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ],
        }
    ]

    raw_response = None
    raw_text = None
    finish_reason = None
    ok = False
    request_seconds = 0.0

    for attempt in range(retry):
        try:
            t0 = time.time()
            extra_kwargs = {}
            if frequency_penalty != 0.0:
                extra_kwargs["frequency_penalty"] = frequency_penalty
            if presence_penalty != 0.0:
                extra_kwargs["presence_penalty"] = presence_penalty

            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                **extra_kwargs,
            )
            request_seconds = time.time() - t0
            raw_response = resp.model_dump()
            raw_text = resp.choices[0].message.content
            finish_reason = resp.choices[0].finish_reason
            ok = True
            break
        except Exception as e:
            if attempt == retry - 1:
                print(f"[ERROR] {image_name}: {e}", flush=True)
            else:
                time.sleep(2)

    svg_text, svg_complete = extract_svg(raw_text)

    # Write SVG file
    if svg_text is not None:
        os.makedirs(os.path.dirname(svg_path), exist_ok=True)
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_text)

    # Write results.jsonl record
    record = {
        "time": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "ok": ok,
        "series": series,
        "model_path": model_path,
        "base_model_path": base_model_path,
        "served_model_name": model_name,
        "prompt": prompt,
        "image_path": image_path,
        "image_rel": image_rel,
        "image_name": image_name,
        "image_size_bytes": img_bytes,
        "image_width": img_w,
        "image_height": img_h,
        "request_seconds": round(request_seconds, 4),
        "finish_reason": finish_reason,
        "raw_text": raw_text,
        "svg_text": svg_text,
        "svg_complete": svg_complete,
        "raw_response": raw_response,
    }
    append_jsonl(results_path, record)

    return {
        "image_name": image_name,
        "image_path": image_path,
        "image_rel": image_rel,
        "ok": ok,
        "svg_text": svg_text,
        "svg_complete": svg_complete,
        "svg_path": svg_path if svg_text else None,
        "request_seconds": request_seconds,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="InternSVG img2svg inference")
    p.add_argument("--base_url", type=str, default="http://0.0.0.0:10010/v1")
    p.add_argument("--api_key", type=str, default="EMPTY")
    p.add_argument("--model_name", type=str, default="InternSVG")
    p.add_argument("--model_path", type=str, default="/path/to/InternSVG-8B",
                    help="Model weights path (for metadata)")
    p.add_argument("--base_model_path", type=str, default="",
                    help="Base model path (for metadata, defaults to model_path)")
    p.add_argument("--series", type=str, default="InternSVG",
                    help="Model series name (for metadata)")
    p.add_argument("--input_dir", type=str,
                    default="/path/to/input_dir")
    p.add_argument("--output_dir", type=str,
                    default="/path/to/output_dir")
    p.add_argument("--prompt", type=str,
                    default="You are an expert SVG Vector Graphics Designer and Engineer."
                            "After receiving an image, generate the corresponding SVG code for this image.")
    p.add_argument("--max_tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--repetition_penalty", type=float, default=1.0)
    p.add_argument("--frequency_penalty", type=float, default=0.0)
    p.add_argument("--presence_penalty", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=128,
                    help="Number of concurrent API requests")
    p.add_argument("--retry", type=int, default=3)
    p.add_argument("--timeout", type=int, default=600,
                    help="API request timeout in seconds")
    p.add_argument("--render_width", type=int, default=448)
    p.add_argument("--render_height", type=int, default=448)
    p.add_argument("--resume", action="store_true",
                    help="Skip images whose SVG already exists")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.base_model_path:
        args.base_model_path = args.model_path

    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "svgs"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "rendered_pngs"), exist_ok=True)

    # Collect input images
    all_images = sorted([
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if Path(f).suffix.lower() in IMAGE_EXTS
    ])
    total_images = len(all_images)
    print(f"Found {total_images} images in {input_dir}")

    # Resume: filter out already processed
    if args.resume:
        pending = []
        for img in all_images:
            stem = Path(img).stem
            if not os.path.exists(os.path.join(output_dir, "svgs", f"{stem}.svg")):
                pending.append(img)
        print(f"Resume mode: {total_images - len(pending)} already done, {len(pending)} pending")
    else:
        pending = all_images

    canvas_name = os.path.basename(input_dir)

    # Write run_meta.json
    run_meta = {
        "time": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "series": args.series,
        "model_path": args.model_path,
        "base_model_path": args.base_model_path,
        "served_model_name": args.model_name,
        "canvas_name": canvas_name,
        "model_canvas": "",
        "input_canvas": "",
        "input_dir": input_dir,
        "output_dir": output_dir,
        "base_url": args.base_url,
        "prompt": args.prompt,
        "image_source": "data_uri",
        "rgba_handling": "white",
        "total_images": total_images,
        "pending_images": len(pending),
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "frequency_penalty": args.frequency_penalty,
        "presence_penalty": args.presence_penalty,
        "resume": args.resume,
    }
    with open(os.path.join(output_dir, "run_meta.json"), "w") as f:
        json.dump(run_meta, f, indent=2, ensure_ascii=False)
    print("Wrote run_meta.json")

    if not pending:
        print("Nothing to do — all images already processed.")
        return

    # Build client
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)

    # ---- Phase 1: Inference ----
    print(f"\n=== Phase 1: Inference ({len(pending)} images, concurrency={args.concurrency}) ===")
    t_start = time.time()
    results = []
    success_count = 0
    fail_count = 0

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {}
        for img_path in pending:
            fut = pool.submit(
                process_one_image,
                image_path=img_path,
                input_dir=input_dir,
                output_dir=output_dir,
                client=client,
                model_name=args.model_name,
                prompt=args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                frequency_penalty=args.frequency_penalty,
                presence_penalty=args.presence_penalty,
                retry=args.retry,
                series=args.series,
                model_path=args.model_path,
                base_model_path=args.base_model_path,
            )
            futures[fut] = img_path

        done_count = 0
        for fut in as_completed(futures):
            done_count += 1
            try:
                r = fut.result()
                results.append(r)
                if r["ok"] and r["svg_text"] is not None:
                    success_count += 1
                else:
                    fail_count += 1
            except Exception as e:
                fail_count += 1
                print(f"[EXCEPTION] {futures[fut]}: {e}", flush=True)

            if done_count % 10 == 0 or done_count == len(pending):
                elapsed = time.time() - t_start
                rps = done_count / elapsed if elapsed > 0 else 0
                print(f"  Progress: {done_count}/{len(pending)}  "
                      f"success={success_count} failed={fail_count}  "
                      f"elapsed={elapsed:.1f}s  rps={rps:.2f}", flush=True)

    elapsed_inference = time.time() - t_start
    print(f"\nInference done: {success_count} success, {fail_count} failed, "
          f"{elapsed_inference:.1f}s elapsed")

    # ---- Phase 2: Render SVG → PNG ----
    print(f"\n=== Phase 2: Rendering SVGs to PNG ({args.render_width}x{args.render_height}) ===")
    svgs_dir = os.path.join(output_dir, "svgs")
    pngs_dir = os.path.join(output_dir, "rendered_pngs")
    svg_files = [f for f in os.listdir(svgs_dir) if f.endswith(".svg")]

    render_ok = 0
    render_fail = 0
    failed_svgs = []

    def render_one(svg_filename):
        stem = Path(svg_filename).stem
        svg_p = os.path.join(svgs_dir, svg_filename)
        png_p = os.path.join(pngs_dir, f"{stem}.png")
        err = render_svg_to_png(svg_p, png_p, args.render_width, args.render_height)
        return svg_filename, stem, err

    with ThreadPoolExecutor(max_workers=min(32, len(svg_files) or 1)) as pool:
        futs = [pool.submit(render_one, sf) for sf in svg_files]
        for fut in as_completed(futs):
            svg_filename, stem, err = fut.result()
            if err is None:
                render_ok += 1
            else:
                render_fail += 1
                # Find matching result for metadata
                svg_p = os.path.join(svgs_dir, svg_filename)
                svg_content = None
                svg_complete = False
                image_path_match = ""
                image_rel_match = ""
                image_name_match = ""
                for r in results:
                    if r.get("svg_path") == svg_p:
                        svg_content = r.get("svg_text")
                        svg_complete = r.get("svg_complete", False)
                        image_path_match = r.get("image_path", "")
                        image_rel_match = r.get("image_rel", "")
                        image_name_match = r.get("image_name", "")
                        break
                failed_svgs.append({
                    "image_path": image_path_match,
                    "image_rel": image_rel_match,
                    "image_name": image_name_match,
                    "svg_path": svg_p,
                    "svg_complete": svg_complete,
                    "render_error": err,
                    "svg_text": svg_content,
                })

    print(f"Render done: {render_ok} ok, {render_fail} failed")

    # Write failed_svg.json
    with open(os.path.join(output_dir, "failed_svg.json"), "w", encoding="utf-8") as f:
        json.dump(failed_svgs, f, indent=2, ensure_ascii=False)

    # ---- Write run_summary.json ----
    total_elapsed = time.time() - t_start
    run_summary = {
        "time": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "output_dir": output_dir,
        "total": len(pending),
        "success": success_count,
        "failed": fail_count,
        "render_ok": render_ok,
        "render_fail": render_fail,
        "elapsed_seconds": round(total_elapsed, 3),
        "avg_rps": round(len(pending) / total_elapsed, 4) if total_elapsed > 0 else 0,
    }
    with open(os.path.join(output_dir, "run_summary.json"), "w") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Summary ===")
    print(f"  Total     : {run_summary['total']}")
    print(f"  Success   : {run_summary['success']}")
    print(f"  Failed    : {run_summary['failed']}")
    print(f"  Render OK : {run_summary['render_ok']}")
    print(f"  Render Fail: {run_summary['render_fail']}")
    print(f"  Elapsed   : {run_summary['elapsed_seconds']}s")
    print(f"  Avg RPS   : {run_summary['avg_rps']}")
    print(f"\nOutput: {output_dir}")
    print("Done!")


if __name__ == "__main__":
    main()
