#!/usr/bin/env python3
"""Batch painterly rendering: PNG folder -> SVG+PNG with GPU or multiprocessing.

Multi-GPU uses subprocess.Popen (like LIVE's launch_multi_gpu.py) so that
CUDA_VISIBLE_DEVICES is set BEFORE the process starts — no import-order issues.
"""

import random
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import tempfile
import shutil
import multiprocessing
from multiprocessing import Pool, cpu_count
from tqdm import tqdm


gamma = 1.0


# ---------------------------------------------------------------------------
# Core rendering logic (runs in any mode: single GPU, CPU worker, GPU worker)
# ---------------------------------------------------------------------------
def render_single_image(img_path, output_dir, num_paths, max_width, num_iter,
                        save_every, patience, use_blob, use_gpu, output_size=256):
    """Render one image. Returns a result dict."""
    import torch
    import pydiffvg
    import skimage.io
    import cairosvg

    target_stem = os.path.splitext(os.path.basename(img_path))[0]

    try:
        pydiffvg.set_use_gpu(use_gpu)
        pydiffvg.set_print_timing(False)
        device = pydiffvg.get_device()

        target = torch.from_numpy(skimage.io.imread(img_path)).to(torch.float32) / 255.0
        if target.dim() == 2:
            target = target.unsqueeze(-1).repeat(1, 1, 3)
        if target.shape[2] == 4:
            target = target[:, :, :3]
        target = target.pow(gamma)
        target = target.to(device)
        target = target.unsqueeze(0).permute(0, 3, 1, 2)  # NHWC -> NCHW
        # Resize target to output_size to keep canvas small and avoid diffvg CUDA issues
        target = torch.nn.functional.interpolate(
            target, size=[output_size, output_size], mode='area')

        canvas_width, canvas_height = target.shape[3], target.shape[2]

        seed = hash(target_stem) % (2**31)
        random.seed(seed)
        torch.manual_seed(seed)

        shapes = []
        shape_groups = []

        if use_blob:
            for i in range(num_paths):
                num_segments = random.randint(3, 5)
                num_control_points = torch.zeros(num_segments, dtype=torch.int32) + 2
                points = []
                p0 = (random.random(), random.random())
                points.append(p0)
                for j in range(num_segments):
                    radius = 0.05
                    p1 = (p0[0] + radius * (random.random() - 0.5), p0[1] + radius * (random.random() - 0.5))
                    p2 = (p1[0] + radius * (random.random() - 0.5), p1[1] + radius * (random.random() - 0.5))
                    p3 = (p2[0] + radius * (random.random() - 0.5), p2[1] + radius * (random.random() - 0.5))
                    points.append(p1)
                    points.append(p2)
                    if j < num_segments - 1:
                        points.append(p3)
                        p0 = p3
                points = torch.tensor(points)
                points[:, 0] *= canvas_width
                points[:, 1] *= canvas_height
                path = pydiffvg.Path(num_control_points=num_control_points,
                                     points=points, stroke_width=torch.tensor(1.0),
                                     is_closed=True)
                shapes.append(path)
                shape_groups.append(pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([len(shapes) - 1]),
                    fill_color=torch.tensor([random.random(), random.random(),
                                             random.random(), random.random()])))
        else:
            for i in range(num_paths):
                num_segments = random.randint(1, 3)
                num_control_points = torch.zeros(num_segments, dtype=torch.int32) + 2
                points = []
                p0 = (random.random(), random.random())
                points.append(p0)
                for j in range(num_segments):
                    radius = 0.05
                    p1 = (p0[0] + radius * (random.random() - 0.5), p0[1] + radius * (random.random() - 0.5))
                    p2 = (p1[0] + radius * (random.random() - 0.5), p1[1] + radius * (random.random() - 0.5))
                    p3 = (p2[0] + radius * (random.random() - 0.5), p2[1] + radius * (random.random() - 0.5))
                    points.append(p1)
                    points.append(p2)
                    points.append(p3)
                    p0 = p3
                points = torch.tensor(points)
                points[:, 0] *= canvas_width
                points[:, 1] *= canvas_height
                path = pydiffvg.Path(num_control_points=num_control_points,
                                     points=points, stroke_width=torch.tensor(1.0),
                                     is_closed=False)
                shapes.append(path)
                shape_groups.append(pydiffvg.ShapeGroup(
                    shape_ids=torch.tensor([len(shapes) - 1]),
                    fill_color=None,
                    stroke_color=torch.tensor([random.random(), random.random(),
                                               random.random(), random.random()])))

        render = pydiffvg.RenderFunction.apply

        points_vars = []
        stroke_width_vars = []
        color_vars = []
        for path in shapes:
            path.points.requires_grad = True
            points_vars.append(path.points)
        if not use_blob:
            for path in shapes:
                path.stroke_width.requires_grad = True
                stroke_width_vars.append(path.stroke_width)
        if use_blob:
            for group in shape_groups:
                group.fill_color.requires_grad = True
                color_vars.append(group.fill_color)
        else:
            for group in shape_groups:
                group.stroke_color.requires_grad = True
                color_vars.append(group.stroke_color)

        points_optim = torch.optim.Adam(points_vars, lr=1.0)
        width_optim = torch.optim.Adam(stroke_width_vars, lr=0.1) if stroke_width_vars else None
        color_optim = torch.optim.Adam(color_vars, lr=0.01)

        inter_dir = os.path.join(output_dir, 'intermediate', target_stem)
        os.makedirs(inter_dir, exist_ok=True)

        best_loss = float('inf')
        best_step = 0
        best_shapes_state = None
        best_groups_state = None
        best_widths_state = None

        infer_start = time.time()
        for t in range(num_iter):
            points_optim.zero_grad()
            if width_optim:
                width_optim.zero_grad()
            color_optim.zero_grad()

            scene_args = pydiffvg.RenderFunction.serialize_scene(
                canvas_width, canvas_height, shapes, shape_groups)
            img = render(canvas_width, canvas_height, 2, 2, t, None, *scene_args)

            img = img[:, :, 3:4] * img[:, :, :3] + \
                  torch.ones(img.shape[0], img.shape[1], 3, device=device) * (1 - img[:, :, 3:4])

            if t % save_every == 0:
                pydiffvg.imwrite(img.cpu(), os.path.join(inter_dir, f'iter_{t}.png'), gamma=gamma)
                pydiffvg.save_svg(os.path.join(inter_dir, f'iter_{t}.svg'),
                                  canvas_width, canvas_height, shapes, shape_groups)

            img = img[:, :, :3].unsqueeze(0).permute(0, 3, 1, 2)

            loss = (img - target).pow(2).mean()
            cur_loss = loss.item()

            if cur_loss < best_loss:
                best_loss = cur_loss
                best_step = t
                best_shapes_state = [p.points.data.clone() for p in shapes]
                best_groups_state = []
                for g in shape_groups:
                    c = g.fill_color if use_blob else g.stroke_color
                    best_groups_state.append(c.data.clone())
                if not use_blob:
                    best_widths_state = [p.stroke_width.data.clone() for p in shapes]

            if t - best_step >= patience:
                break

            loss.backward()
            points_optim.step()
            if width_optim:
                width_optim.step()
            color_optim.step()

            if width_optim:
                for path in shapes:
                    path.stroke_width.data.clamp_(1.0, max_width)
            if use_blob:
                for group in shape_groups:
                    group.fill_color.data.clamp_(0.0, 1.0)
            else:
                for group in shape_groups:
                    group.stroke_color.data.clamp_(0.0, 1.0)

        infer_seconds = round(time.time() - infer_start, 4)

        if best_shapes_state is not None:
            for path, pts in zip(shapes, best_shapes_state):
                path.points.data.copy_(pts)
            for g, c in zip(shape_groups, best_groups_state):
                if use_blob:
                    g.fill_color.data.copy_(c)
                else:
                    g.stroke_color.data.copy_(c)
            if not use_blob and best_widths_state:
                for path, w in zip(shapes, best_widths_state):
                    path.stroke_width.data.copy_(w)

        try:
            svg_path = os.path.join(output_dir, 'final_svg', f'{target_stem}.svg')
            png_path = os.path.join(output_dir, 'final_png', f'{target_stem}.png')
            pydiffvg.save_svg(svg_path, canvas_width, canvas_height, shapes, shape_groups)
            cairosvg.svg2png(url=svg_path, write_to=png_path,
                             output_width=output_size, output_height=output_size)
        except Exception as e:
            return {"file": os.path.basename(img_path), "status": "fail",
                    "error": f"Final render failed: {e}"}

        return {"file": os.path.basename(img_path), "status": "ok",
                "loss": best_loss, "best_step": best_step, "total_steps": t + 1,
                "infer_seconds": infer_seconds}

    except Exception as e:
        return {"file": os.path.basename(img_path), "status": "fail", "error": str(e),
                "traceback": traceback.format_exc()}


# ---------------------------------------------------------------------------
# Wrapper for multiprocessing.Pool (CPU mode)
# ---------------------------------------------------------------------------
def _pool_render(task):
    img_path, output_dir, num_paths, max_width, num_iter, save_every, patience, use_blob, use_gpu, output_size = task
    return render_single_image(img_path, output_dir, num_paths, max_width,
                               num_iter, save_every, patience, use_blob, use_gpu, output_size)


# ---------------------------------------------------------------------------
# GPU worker subprocess entry point (--_worker_gpu mode)
# ---------------------------------------------------------------------------
def _run_gpu_worker():
    """Called when script is invoked with --_worker_gpu. Processes a task file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--_worker_gpu", type=int, required=True)
    parser.add_argument("--task_file", required=True)
    parser.add_argument("--result_file", required=True)
    args = parser.parse_args()

    with open(args.task_file, 'r') as f:
        task_cfg = json.load(f)

    import torch

    total_images = len(task_cfg["images"])
    print(f"[GPU worker gpu={args._worker_gpu}] Starting, {total_images} images to process",
          flush=True)

    results = []
    for idx, img_path in enumerate(task_cfg["images"]):
        basename = os.path.basename(img_path)
        print(f"[GPU worker gpu={args._worker_gpu}] Processing [{idx+1}/{total_images}]: {basename}",
              flush=True)
        r = render_single_image(
            img_path=img_path,
            output_dir=task_cfg["output_dir"],
            num_paths=task_cfg["num_paths"],
            max_width=task_cfg["max_width"],
            num_iter=task_cfg["num_iter"],
            save_every=task_cfg["save_every"],
            patience=task_cfg["patience"],
            use_blob=task_cfg["use_blob"],
            use_gpu=True,
            output_size=task_cfg.get("output_size", 256),
        )
        results.append(r)
        print(f"[GPU worker gpu={args._worker_gpu}] Result: {r.get('status')} "
              f"loss={r.get('loss', 'N/A')} steps={r.get('total_steps', 'N/A')}",
              flush=True)
        # Write incrementally so main process can track progress
        with open(args.result_file, 'w') as f:
            json.dump(results, f, ensure_ascii=False)

        # After a CUDA error (illegal memory access etc.), the device enters an
        # unrecoverable state.  Any subsequent CUDA call will either fail or
        # hang forever.  Detect this and exit the worker immediately so the
        # main process doesn't get stuck waiting.
        if r.get("status") == "fail" and "CUDA" in r.get("error", ""):
            print(f"[GPU worker gpu={args._worker_gpu}] Fatal CUDA error on {r['file']}, "
                  f"stopping worker to avoid hang. Error: {r['error']}",
                  flush=True)
            # IMPORTANT: Do NOT call any CUDA functions here (empty_cache,
            # synchronize, etc.) — they will hang forever once the device is
            # in an unrecoverable error state.  Use os._exit() to bypass all
            # Python cleanup (including C++ destructors that touch CUDA).
            os._exit(42)

    print(f"[GPU worker gpu={args._worker_gpu}] All {total_images} images done.", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import torch

    parser = argparse.ArgumentParser(description="Batch painterly rendering")
    parser.add_argument("input_dir", help="Directory containing target images")
    parser.add_argument("-o", "--output_dir", default="results/batch_rendering",
                        help="Output directory")
    parser.add_argument("--num_paths", type=int, default=512)
    parser.add_argument("--max_width", type=float, default=1.0)
    parser.add_argument("--num_iter", type=int, default=500)
    parser.add_argument("--save_every", type=int, default=20,
                        help="Save intermediate result every N steps (default: 20)")
    parser.add_argument("--patience", type=int, default=50,
                        help="Early stop if no improvement for N steps (default: 50)")
    parser.add_argument("--use_blob", action='store_true')
    parser.add_argument("-j", "--workers", type=int, default=0,
                        help="Number of parallel workers for CPU mode (default: half of CPU cores)")
    parser.add_argument("--cpu", action='store_true', default=False,
                        help="Force CPU mode with multiprocessing (default: use GPU if available)")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs (e.g., 0,1,2,3). Default: all available")
    parser.add_argument("--output_size", type=int, default=256,
                        help="Final PNG output size in pixels (default: 256, square)")
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: {args.input_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    img_files = sorted(
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in exts
    )
    if not img_files:
        print(f"No image files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.join(args.output_dir, 'final_png'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'final_svg'), exist_ok=True)

    # Resume support
    final_png_dir = os.path.join(args.output_dir, 'final_png')
    todo_files = []
    skipped = 0
    for f in img_files:
        stem = os.path.splitext(f)[0]
        if os.path.exists(os.path.join(final_png_dir, f'{stem}.png')):
            skipped += 1
        else:
            todo_files.append(f)

    if skipped > 0:
        print(f"Skipping {skipped} already completed images, {len(todo_files)} remaining")

    if not todo_files:
        print("All images already processed. Nothing to do.")
        return

    use_gpu = torch.cuda.is_available() and not args.cpu

    # Determine GPU list
    if args.gpus is not None:
        gpu_ids = [int(x.strip()) for x in args.gpus.split(',')]
    elif use_gpu:
        gpu_ids = list(range(torch.cuda.device_count()))
    else:
        gpu_ids = []

    num_gpus = len(gpu_ids)

    # ==================================================================
    # Multi-GPU: subprocess.Popen (CUDA_VISIBLE_DEVICES set in env)
    # ==================================================================
    if use_gpu and num_gpus > 1:
        gpu_names = [torch.cuda.get_device_name(i) for i in gpu_ids]
        print(f"Processing {len(todo_files)} images | {num_gpus} GPUs {gpu_names} | "
              f"{args.num_paths} paths | {args.num_iter} iters")

        tmp_dir = tempfile.mkdtemp(prefix='batch_render_')
        # all_procs tracks every worker ever launched (for final result collection)
        all_procs = []  # list of (gid, proc, log_file, result_file, assigned_images)

        # --- Helper: compute remaining images for a GPU given its result file ---
        def _get_completed_files(result_file):
            """Return set of filenames that have been completed in result_file."""
            completed = set()
            if os.path.exists(result_file):
                try:
                    with open(result_file, 'r') as f:
                        for r in json.load(f):
                            completed.add(r.get("file", ""))
                except (json.JSONDecodeError, ValueError):
                    pass
            return completed

        # --- Helper: launch a worker on a given GPU with a list of images ---
        worker_seq = {}  # gid -> sequence counter for unique file names

        def _launch_worker(gid, image_list):
            """Launch a new GPU worker subprocess. Returns the proc tuple."""
            seq = worker_seq.get(gid, 0)
            worker_seq[gid] = seq + 1

            task_file = os.path.join(tmp_dir, f'tasks_gpu{gid}_s{seq}.json')
            result_file = os.path.join(tmp_dir, f'results_gpu{gid}_s{seq}.json')
            with open(task_file, 'w') as fout:
                json.dump({
                    "images": image_list,
                    "output_dir": args.output_dir,
                    "num_paths": args.num_paths,
                    "max_width": args.max_width,
                    "num_iter": args.num_iter,
                    "save_every": args.save_every,
                    "patience": args.patience,
                    "use_blob": args.use_blob,
                    "output_size": args.output_size,
                }, fout)

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)

            log_path = os.path.join(args.output_dir, f'gpu{gid}.log')
            # Append mode so restarts don't overwrite previous logs
            log_file = open(log_path, 'a')

            cmd = [sys.executable, __file__,
                   f"--_worker_gpu={gid}",
                   f"--task_file={task_file}",
                   f"--result_file={result_file}"]

            proc = subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT)
            entry = (gid, proc, log_file, result_file, image_list)
            all_procs.append(entry)
            return entry

        # --- Initial split and launch ---
        chunks = [[] for _ in gpu_ids]
        for i, f in enumerate(todo_files):
            chunks[i % num_gpus].append(os.path.join(args.input_dir, f))

        running = []  # currently running workers
        try:
            for idx, gid in enumerate(gpu_ids):
                if not chunks[idx]:
                    continue
                entry = _launch_worker(gid, chunks[idx])
                running.append(entry)
                print(f"  GPU {gid}: {len(chunks[idx])} images, PID={entry[1].pid}, "
                      f"log={args.output_dir}/gpu{gid}.log")

            # --- Progress tracking with auto-restart ---
            import signal as _signal
            MAX_RESTARTS_PER_GPU = 50  # safety limit to avoid infinite restart loops
            WORKER_TIMEOUT = 360  # seconds with no new progress before we kill a worker
            restart_count = {}  # gid -> number of restarts
            total_tasks = len(todo_files)
            pbar = tqdm(total=total_tasks, desc=f"Rendering ({num_gpus} GPUs)")
            prev_done = 0
            # Per-worker progress tracking for timeout detection
            # key = (gid, pid), value = (last_completed_count, timestamp)
            worker_progress = {}

            def _count_completed(result_file):
                """Count how many results are in a result file."""
                if os.path.exists(result_file):
                    try:
                        with open(result_file, 'r') as f:
                            return len(json.load(f))
                    except (json.JSONDecodeError, ValueError):
                        pass
                return 0

            def _handle_dead_worker(gid, proc, log_file, result_file,
                                    assigned_images, cause_str):
                """Handle a worker that has exited or been killed. Returns new entry or None."""
                if not log_file.closed:
                    log_file.close()

                completed = _get_completed_files(result_file)
                remaining_imgs = [img for img in assigned_images
                                  if os.path.basename(img) not in completed]
                final_png_dir_check = os.path.join(args.output_dir, 'final_png')
                remaining_imgs = [
                    img for img in remaining_imgs
                    if not os.path.exists(os.path.join(
                        final_png_dir_check,
                        os.path.splitext(os.path.basename(img))[0] + '.png'))
                ]

                if not remaining_imgs:
                    tqdm.write(
                        f"  [OK] GPU {gid} worker (PID={proc.pid}): {cause_str}, "
                        f"but all {len(completed)} assigned images are done.")
                    return None

                tqdm.write(
                    f"\n[AUTO-RESTART] GPU {gid} worker (PID={proc.pid}): {cause_str}\n"
                    f"  Completed: {len(completed)}/{len(assigned_images)} images\n"
                    f"  Remaining: {len(remaining_imgs)} images to retry")

                gpu_restarts = restart_count.get(gid, 0)
                if gpu_restarts >= MAX_RESTARTS_PER_GPU:
                    tqdm.write(
                        f"  [ABORT] GPU {gid} has restarted {gpu_restarts} times, "
                        f"giving up. {len(remaining_imgs)} images will be skipped.")
                    return None

                restart_count[gid] = gpu_restarts + 1
                time.sleep(5)
                new_entry = _launch_worker(gid, remaining_imgs)
                tqdm.write(
                    f"  Restarted worker on GPU {gid}: "
                    f"PID={new_entry[1].pid}, {len(remaining_imgs)} images "
                    f"(restart #{gpu_restarts + 1})")
                return new_entry

            while running:
                # Count total completed across ALL workers (including dead ones)
                done = 0
                for _gid, _proc, _lf, _rf, _imgs in all_procs:
                    if os.path.exists(_rf):
                        try:
                            with open(_rf, 'r') as f:
                                done += len(json.load(f))
                        except (json.JSONDecodeError, ValueError):
                            pass
                if done > prev_done:
                    pbar.update(done - prev_done)
                    prev_done = done

                now = time.time()
                still_running = []
                for entry in running:
                    gid, proc, log_file, result_file, assigned_images = entry
                    rc = proc.poll()

                    if rc is None:
                        # Still running — check for timeout (stuck worker)
                        wkey = (gid, proc.pid)
                        cur_count = _count_completed(result_file)
                        prev_info = worker_progress.get(wkey)
                        if prev_info is None:
                            # First time seeing this worker
                            worker_progress[wkey] = (cur_count, now)
                            still_running.append(entry)
                            continue

                        prev_count, prev_time = prev_info
                        if cur_count > prev_count:
                            # Progress made — update timestamp
                            worker_progress[wkey] = (cur_count, now)
                            still_running.append(entry)
                            continue

                        # No progress — check if timeout exceeded
                        stall_seconds = now - prev_time
                        if stall_seconds < WORKER_TIMEOUT:
                            still_running.append(entry)
                            continue

                        # TIMEOUT: worker is stuck, kill it
                        tqdm.write(
                            f"\n[TIMEOUT] GPU {gid} worker (PID={proc.pid}) has made "
                            f"no progress for {int(stall_seconds)}s. "
                            f"Sending SIGKILL...")
                        try:
                            os.kill(proc.pid, _signal.SIGKILL)
                        except OSError:
                            pass
                        proc.wait()  # reap the zombie
                        del worker_progress[wkey]

                        new_entry = _handle_dead_worker(
                            gid, proc, log_file, result_file, assigned_images,
                            f"killed after {int(stall_seconds)}s timeout (stuck CUDA)")
                        if new_entry:
                            still_running.append(new_entry)
                        continue

                    # Worker exited on its own
                    wkey = (gid, proc.pid)
                    worker_progress.pop(wkey, None)

                    # Determine cause for debug message
                    if rc == 42:
                        cause = "CUDA error (Python-level catch, exit 42)"
                    elif rc == 0:
                        completed = _get_completed_files(result_file)
                        remaining = [img for img in assigned_images
                                     if os.path.basename(img) not in completed]
                        final_png_dir_check = os.path.join(args.output_dir, 'final_png')
                        remaining = [
                            img for img in remaining
                            if not os.path.exists(os.path.join(
                                final_png_dir_check,
                                os.path.splitext(os.path.basename(img))[0] + '.png'))
                        ]
                        if not remaining:
                            if not log_file.closed:
                                log_file.close()
                            tqdm.write(
                                f"  [OK] GPU {gid} worker (PID={proc.pid}) finished normally. "
                                f"Completed {len(completed)}/{len(assigned_images)} images.")
                            continue
                        cause = f"exited 0 but {len(remaining)} images unfinished"
                    elif rc < 0:
                        sig_name = "unknown"
                        try:
                            sig_name = _signal.Signals(-rc).name
                        except (ValueError, AttributeError):
                            sig_name = f"signal {-rc}"
                        cause = f"killed by {sig_name}"
                    else:
                        cause = f"exit code {rc}"

                    new_entry = _handle_dead_worker(
                        gid, proc, log_file, result_file, assigned_images, cause)
                    if new_entry:
                        still_running.append(new_entry)

                running = still_running
                if running:
                    time.sleep(2)

            # Final progress update
            done = 0
            for _gid, _proc, _lf, _rf, _imgs in all_procs:
                if os.path.exists(_rf):
                    try:
                        with open(_rf, 'r') as f:
                            done += len(json.load(f))
                    except (json.JSONDecodeError, ValueError):
                        pass
            if done > prev_done:
                pbar.update(done - prev_done)
            pbar.close()

            # Collect all results from every worker run
            results = []
            seen_files = set()
            for _gid, _proc, _lf, _rf, _imgs in all_procs:
                if not _lf.closed:
                    _lf.close()
                if os.path.exists(_rf):
                    with open(_rf, 'r') as f:
                        for r in json.load(f):
                            # Deduplicate: the crashed image may appear in both
                            # the old and new worker's results
                            fname = r.get("file", "")
                            if fname not in seen_files:
                                results.append(r)
                                seen_files.add(fname)
                            else:
                                # Keep the latest (ok > fail)
                                if r.get("status") == "ok":
                                    results = [x for x in results if x.get("file") != fname]
                                    results.append(r)
                                    # seen_files already has it

            # Print restart summary
            total_workers = len(all_procs)
            initial_workers = num_gpus
            restarts = total_workers - initial_workers
            if restarts > 0:
                print(f"\n[AUTO-RESTART SUMMARY] {restarts} worker restart(s) occurred "
                      f"across {initial_workers} GPUs.")

        finally:
            for _gid, _proc, _lf, _rf, _imgs in all_procs:
                if _proc.poll() is None:
                    _proc.kill()  # SIGKILL — terminate may hang on stuck CUDA
                    _proc.wait()
                if not _lf.closed:
                    _lf.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ==================================================================
    # Single GPU: sequential in main process
    # ==================================================================
    elif use_gpu:
        print(f"Processing {len(todo_files)} images | GPU ({torch.cuda.get_device_name(0)}) | "
              f"{args.num_paths} paths | {args.num_iter} iters")
        results = []
        for f in tqdm(todo_files, desc="Rendering (GPU)"):
            r = render_single_image(
                os.path.join(args.input_dir, f), args.output_dir,
                args.num_paths, args.max_width, args.num_iter,
                args.save_every, args.patience, args.use_blob, True, args.output_size)
            results.append(r)

    # ==================================================================
    # CPU: multiprocessing Pool
    # ==================================================================
    else:
        num_workers = args.workers if args.workers > 0 else max(1, cpu_count() // 2)
        print(f"Processing {len(todo_files)} images | {num_workers} CPU workers | "
              f"{args.num_paths} paths | {args.num_iter} iters")
        tasks = [(os.path.join(args.input_dir, f), args.output_dir,
                  args.num_paths, args.max_width, args.num_iter,
                  args.save_every, args.patience, args.use_blob, False, args.output_size)
                 for f in todo_files]
        results = []
        with Pool(num_workers) as pool:
            for result in tqdm(pool.imap_unordered(_pool_render, tasks),
                               total=len(tasks), desc="Rendering (CPU)"):
                results.append(result)

    # ==================================================================
    # Statistics
    # ==================================================================
    success = [r for r in results if r.get("status") == "ok"]
    failed = [r for r in results if r.get("status") == "fail"]

    # Per-sample detail
    detail_path = os.path.join(args.output_dir, "sample_stats.jsonl")
    with open(detail_path, "w", encoding="utf-8") as f:
        for r in success:
            f.write(json.dumps({
                "file": r["file"],
                "infer_seconds": r["infer_seconds"],
                "total_steps": r["total_steps"],
                "loss": r["loss"],
            }, ensure_ascii=False) + "\n")

    # Aggregate
    infer_times = [r["infer_seconds"] for r in success]

    def _stats(vals):
        if not vals:
            return {}
        s = sorted(vals)
        n = len(s)
        return {
            "min": round(s[0], 4),
            "max": round(s[-1], 4),
            "mean": round(sum(s) / n, 4),
            "median": round(s[n // 2], 4),
            "p95": round(s[int(n * 0.95)], 4) if n > 1 else round(s[0], 4),
            "total": round(sum(s), 4),
        }

    report = {
        "total": len(results),
        "success": len(success),
        "failed_count": len(failed),
        "infer_seconds": _stats(infer_times),
        "failed": [{"file": r["file"], "error": r.get("error", "")} for r in failed],
    }
    report_path = os.path.join(args.output_dir, "report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Done: {len(success)} succeeded, {len(failed)} failed")
    if infer_times:
        print(f"Infer time  : mean={report['infer_seconds']['mean']:.2f}s  "
              f"min={report['infer_seconds']['min']:.2f}s  "
              f"max={report['infer_seconds']['max']:.2f}s  "
              f"total={report['infer_seconds']['total']:.1f}s")
    print(f"Detail: {detail_path}")
    print(f"Report: {report_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    # Hidden worker mode: launched by main process with CUDA_VISIBLE_DEVICES set
    if "--_worker_gpu" in " ".join(sys.argv):
        _run_gpu_worker()
    else:
        main()
