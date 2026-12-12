#!/usr/bin/env python3
"""Evaluate a directory of videos with VBench and write one JSON report.

When --prompts is provided, it must be a JSON object mapping each video
filename or filename suffix (for example ``0001``) to its text prompt. The
ViCLIP-backed ``overall_consistency`` metric is then enabled automatically
unless --dimensions is supplied explicitly.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "temporal_flickering",
    "aesthetic_quality",
    "imaging_quality",
)

CUSTOM_INPUT_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "temporal_style",
    "overall_consistency",
    "human_action",
    "temporal_flickering",
    "motion_smoothness",
    "dynamic_degree",
)

VIDEO_SUFFIXES = {".mp4", ".gif"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run VBench on a video directory and consolidate scores "
        "into a single JSON report.")
    parser.add_argument("videos_dir", type=Path,
                        help="Directory containing videos to evaluate.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Consolidated JSON destination. Defaults to "
        "<videos_dir>/vbench_scores.json.")
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="Optional JSON object mapping video filename or trailing ID to text prompt. "
        "Supplying this enables ViCLIP overall_consistency by default.")
    parser.add_argument(
        "--dimensions",
        nargs="+",
        choices=CUSTOM_INPUT_DIMENSIONS,
        default=None,
        help="Metrics to run. Defaults to five common VBench metrics, plus "
        "overall_consistency when --prompts is supplied.")
    parser.add_argument(
        "--gpus",
        default="0",
        help="Comma-separated visible GPU IDs. Defaults to 0.")
    parser.add_argument(
        "--work_dir",
        type=Path,
        default=None,
        help="Directory for raw per-metric VBench outputs. A timestamped "
        "directory beside --output is used by default.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of an existing consolidated JSON report.")
    return parser.parse_args()


def discover_videos(videos_dir):
    videos = sorted(
        path for path in videos_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES)
    if not videos:
        raise FileNotFoundError(f"No supported videos found in {videos_dir}")
    duplicate_names = {
        path.name for path in videos
        if sum(other.name == path.name for other in videos) > 1
    }
    if duplicate_names:
        raise ValueError(f"Duplicate video filenames: {sorted(duplicate_names)}")
    return videos


def normalize_prompts(prompt_path, videos, destination):
    data = json.loads(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            "--prompts must contain a JSON object mapping filename to prompt.")
    if not all(isinstance(key, str) and isinstance(value, str) and value.strip()
               for key, value in data.items()):
        raise ValueError("Every prompt key and value must be a non-empty string.")

    # Prefer an exact filename or path basename; otherwise match a trailing
    # underscore-separated ID such as 0006 in 3200x1800_0006.mp4.
    by_name = {}
    by_suffix = {}
    for key, prompt in data.items():
        name = Path(key).name
        if name in by_name and by_name[name] != prompt:
            raise ValueError(f"Conflicting prompts for filename: {name}")
        by_name[name] = prompt
        suffix = Path(name).stem if Path(name).suffix.lower() in VIDEO_SUFFIXES else name
        if suffix in by_suffix and by_suffix[suffix] != prompt:
            raise ValueError(f"Conflicting prompts for suffix: {suffix}")
        by_suffix[suffix] = prompt

    normalized = {}
    missing = []
    for video in videos:
        if video.name in by_name:
            normalized[video.name] = by_name[video.name]
            continue
        matches = [(suffix, prompt) for suffix, prompt in by_suffix.items()
                   if video.stem == suffix or video.stem.endswith("_" + suffix)]
        if not matches:
            missing.append(video.name)
            continue
        longest = max(len(suffix) for suffix, _ in matches)
        best = {prompt for suffix, prompt in matches if len(suffix) == longest}
        if len(best) != 1:
            raise ValueError(f"Ambiguous prompt suffix for video: {video.name}")
        normalized[video.name] = best.pop()

    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise ValueError(
            f"Prompt JSON is missing {len(missing)} video(s): {preview}{suffix}")

    destination.write_text(
        json.dumps(normalized, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return normalized


def find_vbench_launcher():
    try:
        import vbench
    except ImportError as exc:
        raise RuntimeError(
            "VBench is not installed in this Python environment. Run this "
            "script with the vbench_eval environment's Python executable.") from exc
    launcher = Path(vbench.__file__).resolve().parent / "launch" / "evaluate.py"
    if not launcher.is_file():
        raise FileNotFoundError(f"VBench launcher not found: {launcher}")
    return launcher


def load_dimension_result(output_dir, dimension):
    result_paths = sorted(output_dir.glob("*_eval_results.json"))
    if len(result_paths) != 1:
        raise RuntimeError(
            f"Expected one VBench result JSON for {dimension}, found "
            f"{len(result_paths)} in {output_dir}")
    data = json.loads(result_paths[0].read_text(encoding="utf-8"))
    if dimension not in data:
        raise KeyError(
            f"{result_paths[0]} does not contain dimension '{dimension}'.")
    return data[dimension], result_paths[0]


def format_result(result, raw_path):
    if isinstance(result, list) and len(result) == 2:
        return {
            "score": result[0],
            "per_video": result[1],
            "raw_result_file": str(raw_path),
        }
    return {
        "result": result,
        "raw_result_file": str(raw_path),
    }


def main():
    args = parse_args()
    videos_dir = args.videos_dir.expanduser().resolve()
    if not videos_dir.is_dir():
        raise NotADirectoryError(f"Video directory does not exist: {videos_dir}")
    videos = discover_videos(videos_dir)

    output = (args.output.expanduser().resolve() if args.output else
              videos_dir / "vbench_scores.json")
    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Pass --overwrite to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)

    gpu_ids = [item.strip() for item in args.gpus.split(",") if item.strip()]
    if not gpu_ids:
        raise ValueError("--gpus must contain at least one GPU ID.")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    probe = subprocess.run(
        [sys.executable, "-c",
         "import torch; print(torch.cuda.device_count())"],
        check=True,
        capture_output=True,
        text=True,
        env=env)
    visible_gpu_count = int(probe.stdout.strip())
    if visible_gpu_count < len(gpu_ids):
        raise RuntimeError(
            f"VBench requested {len(gpu_ids)} GPU(s), but this shell can see "
            f"only {visible_gpu_count}. Run the command from a GPU worker/job "
            "terminal rather than the app/login container.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    work_dir = (args.work_dir.expanduser().resolve() if args.work_dir else
                output.parent / f".{output.stem}_vbench_{timestamp}")
    work_dir.mkdir(parents=True, exist_ok=False)

    prompt_map = None
    normalized_prompt_path = None
    if args.prompts is not None:
        normalized_prompt_path = work_dir / "prompts.normalized.json"
        prompt_map = normalize_prompts(
            args.prompts.expanduser().resolve(), videos,
            normalized_prompt_path)

    dimensions = list(args.dimensions or DEFAULT_DIMENSIONS)
    if args.dimensions is None and prompt_map is not None:
        dimensions.append("overall_consistency")
    dimensions = list(dict.fromkeys(dimensions))

    launcher = find_vbench_launcher()
    report = {
        "videos_dir": str(videos_dir),
        "video_count": len(videos),
        "videos": [video.name for video in videos],
        "prompt_file": (str(args.prompts.expanduser().resolve())
                        if args.prompts else None),
        "dimensions": dimensions,
        "gpus": gpu_ids,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_results_dir": str(work_dir),
        "scores": {},
    }

    for dimension in dimensions:
        dimension_dir = work_dir / dimension
        dimension_dir.mkdir()
        command = [
            sys.executable,
            "-m", "torch.distributed.run",
            "--standalone",
            "--nproc_per_node", str(len(gpu_ids)),
            str(launcher),
            "--output_path", str(dimension_dir),
            "--videos_path", str(videos_dir),
            "--dimension", dimension,
            "--mode", "custom_input",
        ]
        if normalized_prompt_path is not None:
            command.extend(["--prompt_file", str(normalized_prompt_path)])

        print(f"Running VBench: {dimension}", flush=True)
        subprocess.run(command, check=True, env=env)
        result, raw_path = load_dimension_result(dimension_dir, dimension)
        report["scores"][dimension] = format_result(result, raw_path)

        temporary_output = output.with_suffix(output.suffix + ".tmp")
        temporary_output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        temporary_output.replace(output)
        print(f"Recorded {dimension} in {output}", flush=True)

    print(f"VBench report saved to: {output}", flush=True)


if __name__ == "__main__":
    main()
