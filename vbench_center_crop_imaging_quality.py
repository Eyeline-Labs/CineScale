#!/usr/bin/env python3
"""Evaluate VBench Imaging Quality on the center 512x512 crop of each video.

The source videos are left untouched. Cropped MP4s and VBench's raw results
are saved in a work directory next to the consolidated JSON report.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from vbench_evaluate import (discover_videos, find_vbench_launcher,
                             format_result, load_dimension_result)


CROP_SIZE = 512
DIMENSION = "imaging_quality"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos_dir", type=Path,
                        help="Directory containing MP4 or GIF videos.")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="JSON destination (default: <videos_dir>/vbench_center_crop_imaging_quality.json).")
    parser.add_argument("--gpus", default="0",
                        help="Comma-separated visible GPU IDs (default: 0).")
    parser.add_argument(
        "--work_dir", type=Path, default=None,
        help="Directory for cropped videos and raw VBench results.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing JSON report.")
    return parser.parse_args()


def video_dimensions(video):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(video)],
        check=True, capture_output=True, text=True)
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video}")
    return int(streams[0]["width"]), int(streams[0]["height"])


def crop_videos(videos, crop_dir):
    crop_dir.mkdir()
    mapping = {}
    used_names = set()
    for video in videos:
        width, height = video_dimensions(video)
        if width < CROP_SIZE or height < CROP_SIZE:
            raise ValueError(
                f"{video.name} is {width}x{height}; a {CROP_SIZE}x{CROP_SIZE} "
                "center crop requires both dimensions to be at least 512.")
        crop_name = (video.name if video.suffix.lower() == ".mp4"
                     else f"{video.stem}__gif.mp4")
        if crop_name in used_names:
            raise ValueError(f"Cropped video filename collision: {crop_name}")
        used_names.add(crop_name)
        destination = crop_dir / crop_name
        print(f"Cropping {video.name} ({width}x{height}) -> {crop_name}",
              flush=True)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(video), "-map", "0:v:0", "-vf",
             f"crop={CROP_SIZE}:{CROP_SIZE}:(iw-{CROP_SIZE})/2:(ih-{CROP_SIZE})/2:exact=1",
             "-an", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p",
             str(destination)],
            check=True)
        mapping[video.name] = crop_name
    return mapping


def main():
    args = parse_args()
    videos_dir = args.videos_dir.expanduser().resolve()
    if not videos_dir.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {videos_dir}")
    videos = discover_videos(videos_dir)
    output = (args.output.expanduser().resolve() if args.output else
              videos_dir / "vbench_center_crop_imaging_quality.json")
    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Pass --overwrite to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)

    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"{executable} is required to crop videos.")
    launcher = find_vbench_launcher()
    gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU ID.")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    probe = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
        check=True, capture_output=True, text=True, env=env)
    if int(probe.stdout.strip()) < len(gpu_ids):
        raise RuntimeError(
            f"VBench requested {len(gpu_ids)} GPU(s), but this shell sees "
            f"only {probe.stdout.strip()}. Run on a GPU worker.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = (args.work_dir.expanduser().resolve() if args.work_dir else
                output.parent / f".{output.stem}_vbench_{timestamp}")
    work_dir.mkdir(parents=True, exist_ok=False)
    crop_dir = work_dir / "cropped_videos"
    crop_map = crop_videos(videos, crop_dir)
    dimension_dir = work_dir / DIMENSION
    dimension_dir.mkdir()
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node", str(len(gpu_ids)), str(launcher),
        "--output_path", str(dimension_dir), "--videos_path", str(crop_dir),
        "--dimension", DIMENSION, "--mode", "custom_input",
    ]
    print("Running VBench: imaging_quality on center crops", flush=True)
    subprocess.run(command, check=True, env=env)
    result, raw_path = load_dimension_result(dimension_dir, DIMENSION)
    report = {
        "videos_dir": str(videos_dir),
        "video_count": len(videos),
        "videos": [video.name for video in videos],
        "prompt_file": None,
        "dimensions": [DIMENSION],
        "gpus": gpu_ids,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_results_dir": str(work_dir),
        "crop_size": [CROP_SIZE, CROP_SIZE],
        "cropped_videos_dir": str(crop_dir),
        "crop_video_map": crop_map,
        "scores": {DIMENSION: format_result(result, raw_path)},
    }
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    temporary_output.replace(output)
    print(f"VBench report saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
