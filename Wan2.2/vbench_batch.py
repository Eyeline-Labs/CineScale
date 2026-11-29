#!/usr/bin/env python3
"""Discover CineScale latent payloads, decode them, and optionally run VBench."""

import argparse
import gc
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

import cinescale


DEFAULT_DIMENSIONS = (
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
    "aesthetic_quality",
    "imaging_quality",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Batch-decode CineScale .pt payloads into an MP4-only directory "
            "and optionally score the supported VBench custom-input "
            "dimensions."))
    parser.add_argument(
        "--latents_dir",
        type=Path,
        required=True,
        help="Directory containing completed CineScale .pt payloads.")
    parser.add_argument(
        "--videos_dir",
        type=Path,
        required=True,
        help="MP4-only output directory passed to VBench.")
    parser.add_argument(
        "--prompts_json",
        type=Path,
        default=None,
        help="Optional original prompts JSON used to report missing or stale "
        "payloads before scoring.")
    parser.add_argument(
        "--ckpt_dir",
        required=True,
        help="Checkpoint directory containing the VAE used for generation.")
    parser.add_argument(
        "--model_variant",
        type=cinescale.parse_model_variant,
        default="auto",
        metavar="{auto,t2v-A14B,ti2v-5B,wan2.1-t2v-1.3B}",
        help="Model variant used to create the payloads.")
    parser.add_argument(
        "--latent_key",
        default="final_latent",
        choices=("final_latent", "prompt_base_latent", "clean_latent"),
        help="Payload tensor to decode. VBench normally uses final_latent.")
    parser.add_argument(
        "--vae_dtype",
        default="fp16",
        choices=("fp32", "fp16", "bf16"),
        help="VAE decoding dtype.")
    parser.add_argument(
        "--vae_decode_tile_height",
        type=int,
        default=None,
        help="VAE decode tile height in latent positions. Uses the selected "
        "model's safe default when omitted.")
    parser.add_argument(
        "--vae_decode_tile_width",
        type=int,
        default=None,
        help="VAE decode tile width in latent positions. Uses the selected "
        "model's safe default when omitted.")
    parser.add_argument(
        "--device_id",
        type=int,
        default=0,
        help="CUDA device index within CUDA_VISIBLE_DEVICES.")
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Override payload FPS. By default, use payload/model metadata.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Decode again when the destination MP4 already exists.")
    parser.add_argument(
        "--list_only",
        action="store_true",
        help="List payload filenames and stored prompts without decoding.")
    parser.add_argument(
        "--manifest_path",
        type=Path,
        default=None,
        help="Manifest destination. Defaults beside videos_dir.")
    parser.add_argument(
        "--run_vbench",
        action="store_true",
        help="Run VBench after every payload has decoded successfully.")
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="Allow VBench to run despite decode failures or incomplete "
        "prompt coverage.")
    parser.add_argument(
        "--dimension",
        nargs="+",
        default=list(DEFAULT_DIMENSIONS),
        choices=DEFAULT_DIMENSIONS,
        help="VBench custom-input dimensions to score.")
    parser.add_argument(
        "--vbench_executable",
        default="vbench",
        help="VBench command name or executable path.")
    return parser.parse_args()


def audit_prompt_coverage(expected_prompts, records):
    records_by_index = {}
    issues = []
    for record in records:
        prompt_index = record["prompt_index"]
        if not isinstance(prompt_index, int):
            issues.append({
                "type": "missing_prompt_index",
                "latent_path": record["latent_path"],
            })
            continue
        if not 0 <= prompt_index < len(expected_prompts):
            issues.append({
                "type": "unexpected_prompt_index",
                "prompt_index": prompt_index,
                "latent_path": record["latent_path"],
            })
            continue
        if prompt_index in records_by_index:
            issues.append({
                "type": "duplicate_prompt_index",
                "prompt_index": prompt_index,
                "latent_path": record["latent_path"],
            })
            continue
        records_by_index[prompt_index] = record
        if record["prompt"] != expected_prompts[prompt_index]:
            issues.append({
                "type": "prompt_mismatch",
                "prompt_index": prompt_index,
                "expected_prompt": expected_prompts[prompt_index],
                "payload_prompt": record["prompt"],
                "latent_path": record["latent_path"],
            })

    missing = [{
        "prompt_index": prompt_index,
        "prompt": prompt,
    } for prompt_index, prompt in enumerate(expected_prompts)
               if prompt_index not in records_by_index]
    return {
        "expected": len(expected_prompts),
        "found_by_prompt_index": len(records_by_index),
        "missing": missing,
        "issues": issues,
    }


def write_manifest(path, args, model_variant, records, failures,
                   prompt_coverage):
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "latents_dir": str(args.latents_dir.resolve()),
        "videos_dir": str(args.videos_dir.resolve()),
        "model_variant": model_variant,
        "latent_key": args.latent_key,
        "vae_decode_tile_height": args.vae_decode_tile_height,
        "vae_decode_tile_width": args.vae_decode_tile_width,
        "decoded_or_existing": sum(
            record["status"] in ("decoded", "existing")
            for record in records),
        "prompt_coverage": prompt_coverage,
        "failures": failures,
        "videos": records,
    }
    path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")


def decode_payload(vae, cfg, latent, metadata, output_path, fps, tile_h,
                   tile_w):
    if metadata.get("decoded_latent_key") == "prompt_base_latent":
        with torch.no_grad():
            video = vae.decode([latent.to(vae.device)])[0]
        cinescale.save_video_tensor(video, output_path, fps)
        del video
        return

    cinescale.save_latent_video_tiled(
        vae,
        latent,
        output_path,
        fps,
        tile_h=tile_h,
        tile_w=tile_w,
        temporal_scale=cfg.vae_stride[0],
        spatial_scale=cfg.vae_stride[1:])


def run_vbench(args):
    executable = shutil.which(args.vbench_executable)
    if executable is None:
        raise FileNotFoundError(
            f"Could not find '{args.vbench_executable}'. Install VBench "
            "with 'pip install vbench' or pass --vbench_executable.")

    for dimension in args.dimension:
        command = [
            executable,
            "evaluate",
            "--dimension",
            dimension,
            "--videos_path",
            str(args.videos_dir),
            "--mode=custom_input",
        ]
        print(f"Running VBench dimension: {dimension}", flush=True)
        subprocess.run(command, check=True)


def main():
    args = parse_args()
    if not args.latents_dir.is_dir():
        raise NotADirectoryError(
            f"Latent directory does not exist: {args.latents_dir}")
    if args.latents_dir.resolve() == args.videos_dir.resolve():
        raise ValueError(
            "--videos_dir must differ from --latents_dir so VBench receives "
            "an MP4-only directory.")
    if args.list_only and args.run_vbench:
        raise ValueError("--list_only cannot be combined with --run_vbench.")

    latent_paths = sorted(args.latents_dir.glob("*.pt"))
    if not latent_paths:
        raise FileNotFoundError(
            f"No .pt payloads found in {args.latents_dir}")

    model_variant = cinescale.resolve_model_variant(
        args.model_variant, args.ckpt_dir)
    from wan.configs import WAN_CONFIGS

    cfg = cinescale.make_model_config(WAN_CONFIGS, model_variant)
    args.vae_decode_tile_height, args.vae_decode_tile_width = (
        cinescale.resolve_vae_decode_tile_size(
            model_variant,
            args.vae_decode_tile_height,
            args.vae_decode_tile_width))
    expected_prompts = None
    if args.prompts_json is not None:
        expected_prompts = cinescale.load_prompts(args.prompts_json)
    manifest_path = args.manifest_path
    if manifest_path is None:
        manifest_path = (
            args.videos_dir.parent / f"{args.videos_dir.name}_manifest.json")

    vae = None
    if not args.list_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required to decode CineScale latents.")
        torch.cuda.set_device(args.device_id)
        vae_dtype = cinescale.parse_torch_dtype(args.vae_dtype)
        vae = cinescale.create_vae(
            cfg,
            model_variant,
            args.ckpt_dir,
            vae_dtype,
            torch.device(f"cuda:{args.device_id}"))
        cinescale.set_vae_dtype(vae, vae_dtype)
        args.videos_dir.mkdir(parents=True, exist_ok=True)

    records = []
    failures = []
    for position, latent_path in enumerate(latent_paths, start=1):
        output_path = args.videos_dir / f"{latent_path.stem}.mp4"
        latent = None
        try:
            latent, metadata = cinescale.load_latent_payload(
                latent_path, args.latent_key)
            saved_variant = metadata.get("model_variant")
            if saved_variant is not None and saved_variant != model_variant:
                raise ValueError(
                    f"payload model_variant is {saved_variant}, expected "
                    f"{model_variant}")

            prompt_index = metadata.get("prompt_index")
            prompt = metadata.get("prompt", "")
            print(
                f"[{position}/{len(latent_paths)}] prompt_index="
                f"{prompt_index!s}: {prompt}",
                flush=True)

            if args.list_only:
                status = "listed"
            elif output_path.exists() and not args.overwrite:
                status = "existing"
                print(f"  Keeping existing {output_path}", flush=True)
            else:
                fps = args.fps
                if fps is None:
                    fps = metadata.get("fps", cfg.sample_fps)
                decode_payload(
                    vae,
                    cfg,
                    latent,
                    metadata,
                    output_path,
                    fps,
                    args.vae_decode_tile_height,
                    args.vae_decode_tile_width)
                status = "decoded"
                print(f"  Decoded {output_path}", flush=True)

            records.append({
                "prompt_index": prompt_index,
                "prompt": prompt,
                "latent_path": str(latent_path.resolve()),
                "video_path": (
                    None if args.list_only else str(output_path.resolve())),
                "status": status,
            })
        except Exception as error:
            failure = {
                "latent_path": str(latent_path.resolve()),
                "error": f"{type(error).__name__}: {error}",
            }
            failures.append(failure)
            print(
                f"FAILED {latent_path.name}: {failure['error']}",
                file=sys.stderr,
                flush=True)
        finally:
            del latent
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    prompt_coverage = None
    if expected_prompts is not None:
        prompt_coverage = audit_prompt_coverage(expected_prompts, records)
        print(
            "Prompt coverage: "
            f"{prompt_coverage['found_by_prompt_index']}/"
            f"{prompt_coverage['expected']}",
            flush=True)
        for missing in prompt_coverage["missing"]:
            print(
                f"MISSING prompt_index={missing['prompt_index']}: "
                f"{missing['prompt']}",
                file=sys.stderr,
                flush=True)
        for issue in prompt_coverage["issues"]:
            print(
                f"PROMPT COVERAGE ISSUE: {issue}",
                file=sys.stderr,
                flush=True)

    write_manifest(
        manifest_path, args, model_variant, records, failures,
        prompt_coverage)
    print(f"Wrote manifest: {manifest_path}", flush=True)

    if vae is not None:
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    incomplete_prompts = (
        prompt_coverage is not None
        and (prompt_coverage["missing"] or prompt_coverage["issues"]))
    if (failures or incomplete_prompts) and not args.allow_partial:
        raise RuntimeError(
            "The decoded set is incomplete or inconsistent. "
            f"See {manifest_path}; VBench was not started. Pass "
            "--allow_partial to score only the available videos.")

    if args.run_vbench:
        run_vbench(args)


if __name__ == "__main__":
    main()


# CUDA_VISIBLE_DEVICES=0 \
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
# python CineScale/Wan2.2/vbench_batch.py \
#   --latents_dir CineScale/example_videos_1_3b_batch_2 \
#   --videos_dir CineScale/vbench_videos_1_3b_batch_2 \
#   --prompts_json CineScale/Wan2.2/prompts.json \
#   --ckpt_dir Wan2.1-T2V-1.3B \
#   --model_variant wan2.1-t2v-1.3B \
#   --latent_key final_latent \
#   --vae_dtype fp32 \s
#   --vae_decode_tile_height 96 \
#   --vae_decode_tile_width 96 \
#   > decode_all.log 2>&1


# scp -P 36000 gchen@103.237.29.226:/home/gchen/evaluation_results/results_2026-09-11-18:15:53_eval_results.json /Users/chengordon/Desktop/