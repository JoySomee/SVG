#!/usr/bin/env python3
"""Qwen3-VL batch inference launcher with explicit tunable defaults."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_MODEL_PATH = "/path/to/qwen3-VL-4B-sft-canvas256/sft"
DEFAULT_BASE_MODEL_PATH = "/path/to/Qwen3-VL-4B-Instruct"
DEFAULT_SERVED_MODEL_NAME = "qwen3-VL-4B-sft-canvas256"
DEFAULT_INPUT_DIR = "/path/to/images"
DEFAULT_BASE_URL = "http://127.0.0.1:8102/v1"
DEFAULT_OUTPUT_ROOT = "./outputs"
DEFAULT_RGBA_HANDLING = "white"
DEFAULT_PROMPT = (
    "You are an expert SVG Vector Graphics Designer and Engineer."
    "After receiving an image, generate the corresponding SVG code for this image."
)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Batch infer for qwen3-VL with visible sampling and decode params."
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--base-model-path", default=DEFAULT_BASE_MODEL_PATH)
    parser.add_argument("--served-model-name", default=DEFAULT_SERVED_MODEL_NAME)

    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--canvas-name", default="")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)

    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Penalize repeated tokens. >1.0 suppresses repetition.")
    parser.add_argument("--frequency-penalty", type=float, default=0.0,
                        help="Penalize tokens by frequency. Range [0.0, 2.0].")
    parser.add_argument("--presence-penalty", type=float, default=0.0,
                        help="Penalize tokens that appeared. Range [0.0, 2.0].")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--concurrency", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--image-source", choices=["data_uri", "file_uri"], default="data_uri")
    parser.add_argument(
        "--rgba-handling",
        choices=["drop_alpha", "black", "white", "as_is"],
        default=DEFAULT_RGBA_HANDLING,
        help="RGBA to RGB handling: drop_alpha matches training-side convert('RGB').",
    )

    parser.add_argument("--allow-canvas-mismatch", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")

    return parser.parse_known_args()


def build_cmd(args: argparse.Namespace, unknown: list[str]) -> list[str]:
    core_script = Path(__file__).with_name("batch_svg_vllm_infer.py")
    cmd = [
        sys.executable,
        str(core_script),
        "--series",
        "qwen3-VL",
        "--model-path",
        args.model_path,
        "--base-model-path",
        args.base_model_path,
        "--served-model-name",
        args.served_model_name,
        "--input-dir",
        args.input_dir,
        "--base-url",
        args.base_url,
        "--api-key",
        args.api_key,
        "--output-root",
        args.output_root,
        "--prompt",
        args.prompt,
        "--max-tokens",
        str(args.max_tokens),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--repetition-penalty",
        str(args.repetition_penalty),
        "--frequency-penalty",
        str(args.frequency_penalty),
        "--presence-penalty",
        str(args.presence_penalty),
        "--timeout",
        str(args.timeout),
        "--concurrency",
        str(args.concurrency),
        "--limit",
        str(args.limit),
        "--print-every",
        str(args.print_every),
        "--image-source",
        args.image_source,
        "--rgba-handling",
        args.rgba_handling,
    ]

    if args.canvas_name:
        cmd += ["--canvas-name", args.canvas_name]
    if args.allow_canvas_mismatch:
        cmd.append("--allow-canvas-mismatch")
    if args.recursive:
        cmd.append("--recursive")
    if args.overwrite:
        cmd.append("--overwrite")
    if args.resume:
        cmd.append("--resume")
    if args.dry_run:
        cmd.append("--dry-run")

    cmd += unknown
    return cmd


def main() -> None:
    args, unknown = parse_args()
    cmd = build_cmd(args, unknown)
    print("[INFO] launch cmd:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
