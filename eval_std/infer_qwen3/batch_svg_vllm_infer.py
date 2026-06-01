#!/usr/bin/env python3
"""Batch SVG inference through vLLM OpenAI API.

Input: one directory of images.
Output: <output-root>/<series>/<model>/<canvas>/
  - results.jsonl (detailed raw outputs)
  - failed.jsonl
  - svgs/<image_name>.svg
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import re
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_PROMPT = (
    "You are an expert SVG Vector Graphics Designer and Engineer."
    "After receiving an image, generate the corresponding SVG code for this image."
)


@dataclass(frozen=True)
class RunConfig:
    base_url: str
    api_key: str
    served_model_name: str
    model_path: str
    base_model_path: str
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    repetition_penalty: float
    frequency_penalty: float
    presence_penalty: float
    timeout: float
    image_source: str
    rgba_handling: str


def parse_args(default_series: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", default=default_series)
    parser.add_argument("--model-path", required=True, help="Your trained model path (usually .../sft)")
    parser.add_argument("--base-model-path", default="", help="Base model path for metadata comparison")
    parser.add_argument("--served-model-name", default="", help="Model name exposed by vLLM /v1/models")

    parser.add_argument("--input-dir", required=True, help="Directory with images to infer")
    parser.add_argument("--canvas-name", default="", help="Override canvas tag in output path")
    parser.add_argument("--allow-canvas-mismatch", action="store_true", help="Allow model/input canvas mismatch")
    parser.add_argument("--recursive", action="store_true", help="Recursively load images")
    parser.add_argument("--extensions", default="png,jpg,jpeg,webp,bmp", help="Comma-separated file extensions")

    parser.add_argument("--base-url", default="http://127.0.0.1:8101/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--output-root", default="./outputs")

    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Penalize repeated tokens. >1.0 suppresses repetition (vLLM-specific).")
    parser.add_argument("--frequency-penalty", type=float, default=0.0,
                        help="Penalize tokens by their frequency so far. Range [0.0, 2.0].")
    parser.add_argument("--presence-penalty", type=float, default=0.0,
                        help="Penalize tokens that have appeared at all. Range [0.0, 2.0].")
    parser.add_argument("--timeout", type=float, default=180.0)

    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--image-source", choices=["data_uri", "file_uri"], default="data_uri")
    parser.add_argument(
        "--rgba-handling",
        choices=["drop_alpha", "black", "white", "as_is"],
        default="white",
        help="How to handle RGBA input when sending data_uri. white composites onto white background.",
    )

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def sanitize_name(text: str) -> str:
    text = re.sub(r"[^0-9A-Za-z._-]+", "_", text.strip())
    text = re.sub(r"_+", "_", text)
    return text.strip("_") or "unnamed"


def normalize_base_url(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def infer_model_name(model_path: str, served_model_name: str) -> str:
    if served_model_name:
        return served_model_name
    p = Path(model_path)
    if p.name == "sft":
        return p.parent.name
    return p.name


def extract_canvas_token(*texts: str) -> str:
    for text in texts:
        if not text:
            continue
        m = re.search(r"canvas(\d+)", text, flags=re.IGNORECASE)
        if m:
            return f"canvas{m.group(1)}"
    return ""


def resolve_canvas_name(input_dir: Path, model_name: str, model_path: str, user_canvas: str) -> tuple[str, str, str]:
    model_canvas = extract_canvas_token(model_name, model_path)
    input_canvas = extract_canvas_token(str(input_dir), input_dir.name, input_dir.parent.name)

    if user_canvas:
        return user_canvas, model_canvas, input_canvas
    if model_canvas:
        return model_canvas, model_canvas, input_canvas
    if input_canvas:
        return input_canvas, model_canvas, input_canvas
    return sanitize_name(input_dir.name), model_canvas, input_canvas


def list_images(input_dir: Path, recursive: bool, extensions: str) -> list[Path]:
    ext_set = {x.strip().lower().lstrip(".") for x in extensions.split(",") if x.strip()}
    paths: list[Path] = []
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    for p in iterator:
        if not p.is_file():
            continue
        if p.suffix.lower().lstrip(".") in ext_set:
            paths.append(p)
    paths.sort(key=lambda x: x.as_posix())
    return paths


def guess_image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            return int(img.width), int(img.height)
    except Exception:  # noqa: BLE001
        return None, None


def make_image_ref(image_path: Path, image_source: str, rgba_handling: str) -> str:
    if image_source == "file_uri":
        return image_path.resolve().as_uri()

    from PIL import Image  # type: ignore

    with Image.open(image_path) as img:
        img.load()

        if img.mode == "RGBA":
            if rgba_handling == "drop_alpha":
                # Match common training preprocessing: direct convert("RGB"), no alpha compositing.
                img = img.convert("RGB")
            elif rgba_handling in {"black", "white"}:
                bg = (0, 0, 0) if rgba_handling == "black" else (255, 255, 255)
                canvas = Image.new("RGB", img.size, bg)
                canvas.paste(img, mask=img.split()[3])
                img = canvas
            else:  # as_is
                img = img.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        raw = buf.getvalue()

    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


_METRICS_RE = re.compile(r"^(\S+?)(?:\{[^}]*\})?\s+(\S+)\s*$")

# vLLM Prometheus histogram metrics we care about.
_VLLM_HISTOGRAM_KEYS = [
    "e2e_request_latency_seconds",
    "time_to_first_token_seconds",
    "time_per_output_token_seconds",
    "request_queue_time_seconds",
    "request_inference_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
]


def fetch_vllm_metrics(base_url: str, timeout: float) -> dict[str, dict[str, float]]:
    """Fetch vLLM /metrics and return {metric_base: {"sum": X, "count": Y}} for histograms."""
    metrics_url = base_url.rsplit("/v1", 1)[0] + "/metrics"
    req = urllib.request.Request(url=metrics_url)
    with urllib.request.urlopen(req, timeout=min(timeout, 10.0)) as resp:
        text = resp.read().decode("utf-8")

    raw: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = _METRICS_RE.match(line)
        if m:
            try:
                raw[m.group(1)] = float(m.group(2))
            except ValueError:
                continue

    result: dict[str, dict[str, float]] = {}
    for full_name, value in raw.items():
        for suffix in ("_sum", "_count"):
            if full_name.endswith(suffix):
                base = full_name[: -len(suffix)]
                # Check if this is one of the metrics we care about.
                if any(base.endswith(k) for k in _VLLM_HISTOGRAM_KEYS):
                    result.setdefault(base, {})[suffix.lstrip("_")] = value
    return result


def compute_metrics_delta(
    pre: dict[str, dict[str, float]],
    post: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compute average values from histogram deltas between two /metrics snapshots."""
    stats: dict[str, Any] = {}
    for base in post:
        pre_sum = pre.get(base, {}).get("sum", 0.0)
        pre_count = pre.get(base, {}).get("count", 0.0)
        post_sum = post.get(base, {}).get("sum", 0.0)
        post_count = post.get(base, {}).get("count", 0.0)

        delta_count = post_count - pre_count
        delta_sum = post_sum - pre_sum
        if delta_count > 0:
            # Strip "vllm:" prefix, e.g. "vllm:e2e_request_latency_seconds" → "e2e_request_latency_seconds"
            key = base.split(":")[-1] if ":" in base else base
            stats[f"avg_{key}"] = round(delta_sum / delta_count, 6)
            stats[f"total_{key}"] = round(delta_sum, 4)
            stats[f"count_{key}"] = int(delta_count)
    return stats


def request_json(url: str, payload: dict[str, Any] | None, api_key: str, timeout: float) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = None
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(url=url, data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class StreamingResult:
    """Result from a streaming chat completion request with per-request timing."""
    raw_text: str
    usage: dict[str, Any]
    finish_reason: str | None
    response_id: str
    model: str
    ttft_seconds: float       # time to first token (queue + prefill)
    decode_seconds: float     # first token → last token (pure decode)
    api_seconds: float        # total API round-trip


def request_streaming(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> StreamingResult:
    """Send a streaming chat completion and return text + timing breakdown."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    stream_payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    body = json.dumps(stream_payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url=url, data=body, headers=headers)

    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    response_id = ""
    model = ""
    first_token_time: float | None = None

    api_start = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            if not response_id and event.get("id"):
                response_id = event["id"]
            if not model and event.get("model"):
                model = event["model"]

            choices = event.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                token_text = delta.get("content", "")
                if token_text:
                    if first_token_time is None:
                        first_token_time = time.time()
                    content_parts.append(token_text)
                fr = choices[0].get("finish_reason")
                if fr:
                    finish_reason = fr

            if event.get("usage"):
                usage = event["usage"]

    end_time = time.time()
    api_seconds = round(end_time - api_start, 4)
    ttft = round((first_token_time - api_start), 4) if first_token_time else api_seconds
    decode_secs = round((end_time - first_token_time), 4) if first_token_time else 0.0

    return StreamingResult(
        raw_text="".join(content_parts),
        usage=usage,
        finish_reason=finish_reason,
        response_id=response_id,
        model=model,
        ttft_seconds=ttft,
        decode_seconds=decode_secs,
        api_seconds=api_seconds,
    )


def get_response_text(response: dict[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content", "")

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return str(content)


def extract_svg(raw_text: str) -> tuple[str, bool]:
    if not raw_text:
        return "", False

    fenced = re.search(r"```(?:svg)?\s*([\s\S]*?)```", raw_text, flags=re.IGNORECASE)
    if fenced:
        raw_text = fenced.group(1).strip()

    full = re.search(r"<svg\b[\s\S]*?</svg>", raw_text, flags=re.IGNORECASE)
    if full:
        return full.group(0), True

    start = re.search(r"<svg\b", raw_text, flags=re.IGNORECASE)
    if start:
        return raw_text[start.start() :].strip(), False

    return raw_text.strip(), False


def infer_one(image_path: Path, input_dir: Path, conf: RunConfig, series: str) -> dict[str, Any]:
    started = time.time()
    width, height = guess_image_size(image_path)
    image_ref = make_image_ref(image_path, conf.image_source, conf.rgba_handling)
    preprocess_seconds = round(time.time() - started, 4)

    payload: dict[str, Any] = {
        "model": conf.served_model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_ref}},
                    {"type": "text", "text": conf.prompt},
                ],
            }
        ],
        "max_tokens": conf.max_tokens,
        "temperature": conf.temperature,
        "top_p": conf.top_p,
        "frequency_penalty": conf.frequency_penalty,
        "presence_penalty": conf.presence_penalty,
        "repetition_penalty": conf.repetition_penalty,
        "stream": False,  # streaming handled by request_streaming()
    }

    base_record: dict[str, Any] = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "ok": False,
        "series": series,
        "model_path": conf.model_path,
        "base_model_path": conf.base_model_path,
        "served_model_name": conf.served_model_name,
        "prompt": conf.prompt,
        "image_path": str(image_path),
        "image_rel": str(image_path.relative_to(input_dir)),
        "image_name": image_path.name,
        "image_size_bytes": image_path.stat().st_size,
        "image_width": width,
        "image_height": height,
    }

    try:
        result = request_streaming(
            url=f"{conf.base_url}/chat/completions",
            payload=payload,
            api_key=conf.api_key,
            timeout=conf.timeout,
        )
        raw_text = result.raw_text
        svg_text, svg_complete = extract_svg(raw_text)

        usage = result.usage
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)
        decode_tps = round(completion_tokens / result.decode_seconds, 2) if result.decode_seconds > 0 else 0.0

        return {
            **base_record,
            "ok": True,
            "request_seconds": round(time.time() - started, 4),
            "preprocess_seconds": preprocess_seconds,
            "api_seconds": result.api_seconds,
            "ttft_seconds": result.ttft_seconds,
            "decode_seconds": result.decode_seconds,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "tokens_per_second": decode_tps,
            "finish_reason": result.finish_reason,
            "raw_text": raw_text,
            "svg_text": svg_text,
            "svg_complete": svg_complete,
        }
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            err_body = ""
        return {
            **base_record,
            "ok": False,
            "request_seconds": round(time.time() - started, 4),
            "preprocess_seconds": preprocess_seconds,
            "error": f"HTTPError: {exc.code} {exc.reason}",
            "error_body": err_body,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            **base_record,
            "ok": False,
            "request_seconds": round(time.time() - started, 4),
            "preprocess_seconds": preprocess_seconds,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": "".join(traceback.format_exception_only(type(exc), exc)).strip(),
        }


def load_done_images(result_jsonl: Path) -> set[str]:
    done: set[str] = set()
    if not result_jsonl.exists():
        return done
    with result_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("ok") is True and isinstance(obj.get("image_rel"), str):
                done.add(obj["image_rel"])
    return done


def append_jsonl(path: Path, payload: dict[str, Any], lock: threading.Lock) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def render_svg_to_png(svg_text: str, output_png_path: Path | None = None) -> tuple[bool, str]:
    """Try to render SVG text to a PNG image.

    Returns (success, error_message). If *output_png_path* is given the PNG
    bytes are written there on success.
    """
    try:
        import cairosvg  # type: ignore

        png_data = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"))
        if output_png_path is not None:
            output_png_path.parent.mkdir(parents=True, exist_ok=True)
            output_png_path.write_bytes(png_data)
        return True, ""
    except ImportError:
        pass  # fall through to Pillow-based approach
    except Exception as exc:  # noqa: BLE001
        return False, f"cairosvg error: {type(exc).__name__}: {exc}"

    # Fallback: wand (ImageMagick binding) or resvg-based rendering
    try:
        from wand.image import Image as WandImage  # type: ignore

        with WandImage(blob=svg_text.encode("utf-8"), format="svg") as img:
            img.format = "png"
            png_blob = img.make_blob()
        if output_png_path is not None:
            output_png_path.parent.mkdir(parents=True, exist_ok=True)
            output_png_path.write_bytes(png_blob)
        return True, ""
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001
        return False, f"wand error: {type(exc).__name__}: {exc}"

    return False, "No SVG rendering backend available (install cairosvg or wand)"


def validate_model_listing(base_url: str, api_key: str, timeout: float, served_model_name: str) -> list[str]:
    payload = request_json(url=f"{base_url}/models", payload=None, api_key=api_key, timeout=min(timeout, 20.0))
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    model_ids = [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id") is not None]
    if model_ids and served_model_name not in model_ids:
        raise RuntimeError(
            f"served model '{served_model_name}' not found in /v1/models: {model_ids}. "
            f"Please check start script model path / served-model-name."
        )
    return model_ids


def run(default_series: str) -> None:
    args = parse_args(default_series)

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    model_path = str(Path(args.model_path).resolve())
    served_model_name = infer_model_name(model_path=model_path, served_model_name=args.served_model_name)
    canvas_name, model_canvas, input_canvas = resolve_canvas_name(
        input_dir=input_dir,
        model_name=served_model_name,
        model_path=model_path,
        user_canvas=args.canvas_name,
    )

    if model_canvas and input_canvas and model_canvas != input_canvas and not args.allow_canvas_mismatch:
        raise RuntimeError(
            f"canvas mismatch: model={model_canvas}, input={input_canvas}. "
            f"Use matched input folder, or set --allow-canvas-mismatch if intentional."
        )

    output_dir = (
        Path(args.output_root).resolve()
        / sanitize_name(args.series)
        / sanitize_name(served_model_name)
        / sanitize_name(canvas_name)
    )
    results_jsonl = output_dir / "results.jsonl"
    failed_jsonl = output_dir / "failed.jsonl"
    failed_svg_json = output_dir / "failed_svg.json"
    svg_dir = output_dir / "svgs"
    rendered_dir = output_dir / "rendered_pngs"

    if args.overwrite and output_dir.exists():
        import shutil

        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)
    rendered_dir.mkdir(parents=True, exist_ok=True)

    if results_jsonl.exists() and not args.resume and not args.overwrite:
        raise RuntimeError(f"{results_jsonl} already exists, use --resume or --overwrite")

    images = list_images(input_dir=input_dir, recursive=args.recursive, extensions=args.extensions)
    if args.limit > 0:
        images = images[: args.limit]

    done = load_done_images(results_jsonl) if args.resume else set()
    pending = [p for p in images if str(p.relative_to(input_dir)) not in done]

    conf = RunConfig(
        base_url=normalize_base_url(args.base_url),
        api_key=args.api_key,
        served_model_name=served_model_name,
        model_path=model_path,
        base_model_path=str(Path(args.base_model_path).resolve()) if args.base_model_path else "",
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
        timeout=args.timeout,
        image_source=args.image_source,
        rgba_handling=args.rgba_handling,
    )

    meta = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "series": args.series,
        "model_path": model_path,
        "base_model_path": conf.base_model_path,
        "served_model_name": served_model_name,
        "canvas_name": canvas_name,
        "model_canvas": model_canvas,
        "input_canvas": input_canvas,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "base_url": conf.base_url,
        "prompt": args.prompt,
        "image_source": args.image_source,
        "rgba_handling": args.rgba_handling,
        "total_images": len(images),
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
    (output_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[INFO] input_dir={input_dir}")
    print(f"[INFO] output_dir={output_dir}")
    print(f"[INFO] served_model_name={served_model_name}")
    print(f"[INFO] model_canvas={model_canvas or 'unknown'} input_canvas={input_canvas or 'unknown'}")
    print(f"[INFO] images={len(images)} pending={len(pending)}")
    print(f"[INFO] rgba_handling={args.rgba_handling}")

    if args.dry_run:
        print("[DRY-RUN] done")
        return

    # Reachability + model identity check.
    try:
        listed = validate_model_listing(
            base_url=conf.base_url,
            api_key=conf.api_key,
            timeout=conf.timeout,
            served_model_name=served_model_name,
        )
        if listed:
            print(f"[INFO] /v1/models has {len(listed)} model(s), target loaded: {served_model_name}")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Cannot validate vLLM server/model at {conf.base_url}: {exc}") from exc

    lock = threading.Lock()
    success = 0
    failed = 0
    render_ok_count = 0
    render_fail_count = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_decode_seconds = 0.0
    all_tokens_per_second: list[float] = []
    all_ttft: list[float] = []
    failed_svg_records: list[dict[str, Any]] = []

    # Snapshot vLLM server metrics before the batch.
    pre_metrics: dict[str, dict[str, float]] = {}
    try:
        pre_metrics = fetch_vllm_metrics(conf.base_url, conf.timeout)
        print(f"[INFO] captured pre-batch /metrics snapshot ({len(pre_metrics)} histograms)")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] failed to fetch /metrics (server-side stats will be unavailable): {exc}")

    start_time = time.time()

    futures: dict[Any, Path] = {}
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for image_path in pending:
            future = pool.submit(infer_one, image_path, input_dir, conf, args.series)
            futures[future] = image_path

        total = len(futures)
        for idx, future in enumerate(as_completed(futures), start=1):
            rec = future.result()
            append_jsonl(results_jsonl, rec, lock=lock)

            if rec.get("ok") is True:
                success += 1
                total_prompt_tokens += rec.get("prompt_tokens", 0)
                total_completion_tokens += rec.get("completion_tokens", 0)
                total_decode_seconds += rec.get("decode_seconds", 0.0)
                if rec.get("tokens_per_second", 0) > 0:
                    all_tokens_per_second.append(rec["tokens_per_second"])
                if rec.get("ttft_seconds", 0) > 0:
                    all_ttft.append(rec["ttft_seconds"])
                svg_text = rec.get("svg_text")
                if isinstance(svg_text, str) and svg_text:
                    img_rel = Path(str(rec["image_rel"]))
                    out_svg = svg_dir / img_rel.with_suffix(".svg")
                    out_svg.parent.mkdir(parents=True, exist_ok=True)
                    out_svg.write_text(svg_text, encoding="utf-8")

                    # Try rendering SVG to PNG for validation
                    out_png = rendered_dir / img_rel.with_suffix(".png")
                    render_success, render_err = render_svg_to_png(svg_text, out_png)
                    if render_success:
                        render_ok_count += 1
                    else:
                        render_fail_count += 1
                        failed_svg_records.append({
                            "image_path": str(rec.get("image_path", "")),
                            "image_rel": str(rec.get("image_rel", "")),
                            "image_name": str(rec.get("image_name", "")),
                            "svg_path": str(out_svg),
                            "svg_complete": rec.get("svg_complete", False),
                            "render_error": render_err,
                            "svg_text": svg_text,
                        })
                else:
                    # No SVG text extracted at all – also a render failure
                    render_fail_count += 1
                    failed_svg_records.append({
                        "image_path": str(rec.get("image_path", "")),
                        "image_rel": str(rec.get("image_rel", "")),
                        "image_name": str(rec.get("image_name", "")),
                        "svg_path": "",
                        "svg_complete": False,
                        "render_error": "Empty SVG text extracted from model output",
                        "svg_text": svg_text or "",
                    })
            else:
                failed += 1
                append_jsonl(failed_jsonl, rec, lock=lock)

            if idx % args.print_every == 0 or idx == total:
                elapsed = time.time() - start_time
                rps = idx / elapsed if elapsed > 0 else 0.0
                avg_tps = (sum(all_tokens_per_second) / len(all_tokens_per_second)) if all_tokens_per_second else 0.0
                avg_ttft = (sum(all_ttft) / len(all_ttft)) if all_ttft else 0.0
                print(
                    f"[PROGRESS] {idx}/{total} success={success} failed={failed} "
                    f"render_ok={render_ok_count} render_fail={render_fail_count} "
                    f"prompt_tok={total_prompt_tokens} compl_tok={total_completion_tokens} "
                    f"avg_decode_tok/s={avg_tps:.1f} avg_ttft={avg_ttft:.3f}s "
                    f"elapsed={elapsed:.1f}s rps={rps:.2f}",
                    flush=True,
                )

    # Write failed SVG records to failed_svg.json
    if failed_svg_records:
        failed_svg_json.write_text(
            json.dumps(failed_svg_records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[INFO] {len(failed_svg_records)} failed SVG render(s) saved to {failed_svg_json}")

    elapsed = time.time() - start_time
    avg_tps = (sum(all_tokens_per_second) / len(all_tokens_per_second)) if all_tokens_per_second else 0.0
    avg_ttft = (sum(all_ttft) / len(all_ttft)) if all_ttft else 0.0

    # Snapshot vLLM server metrics after the batch and compute deltas.
    server_metrics: dict[str, Any] = {}
    try:
        post_metrics = fetch_vllm_metrics(conf.base_url, conf.timeout)
        if pre_metrics and post_metrics:
            server_metrics = compute_metrics_delta(pre_metrics, post_metrics)
            print(f"[INFO] captured post-batch /metrics snapshot, {len(server_metrics)} delta stats")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] failed to fetch post-batch /metrics: {exc}")

    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "total": len(pending),
        "success": success,
        "failed": failed,
        "render_ok": render_ok_count,
        "render_fail": render_fail_count,
        "elapsed_seconds": round(elapsed, 3),
        "avg_rps": round((len(pending) / elapsed), 4) if elapsed > 0 else 0.0,
        "client_side": {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_decode_seconds": round(total_decode_seconds, 3),
            "avg_decode_seconds": round(total_decode_seconds / success, 4) if success > 0 else 0.0,
            "avg_decode_tokens_per_second": round(avg_tps, 2),
            "avg_ttft_seconds": round(avg_ttft, 4),
        },
        "server_side": server_metrics,
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main(default_series: str = "qwen-vl") -> None:
    run(default_series=default_series)


if __name__ == "__main__":
    main()
