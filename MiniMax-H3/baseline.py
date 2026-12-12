"""Direct MiniMax-H3 t2va generation at the requested output resolution."""

import argparse
import gc
import os
from pathlib import Path

import torch
import torch.distributed as dist

from cinescale_geometry import padded_canvas


def parse_size(value):
    try:
        width, height = (int(part) for part in value.lower().replace("x", "*").split("*"))
        if width <= 0 or height <= 0:
            raise ValueError
        return width, height
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use positive WIDTH*HEIGHT, e.g. 2560*1440") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_dir", default="MiniMax-H3")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--size", type=parse_size, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_frames", type=int, default=124)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--shard_weights", action="store_true")
    args = parser.parse_args()

    if args.num_frames < 120 or args.num_frames > 360 or args.num_frames % 17 != 5:
        parser.error("--num_frames must be 17*n+5 within H3's 5–15 second range (e.g. 124).")
    width, height = padded_canvas(*args.size)
    output_width, output_height = args.size

    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.utils.export_utils import encode_video

    if args.shard_weights:
        from diffusers import MiniMaxH3Transformer3DModel, TensorParallelConfig

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if world_size != args.num_gpus or world_size < 2:
            raise ValueError("--num_gpus must match the torchrun world size (at least 2).")
        if 56 % world_size:
            raise ValueError("H3's 56 attention heads must divide evenly across ranks.")
        if not getattr(MiniMaxH3Transformer3DModel, "_tp_plan", None):
            raise RuntimeError("Installed Diffusers lacks H3 tensor parallelism; install requirements-tp.txt.")

        workflow = ModularPipeline.from_pretrained(args.ckpt_dir).blocks.get_workflow("t2va")
        text_manager = ComponentsManager()
        text_manager.enable_auto_cpu_offload(device=device)
        conditioner = workflow.sub_blocks.pop("text_encoder").init_pipeline(
            args.ckpt_dir, components_manager=text_manager)
        conditioner.load_components(dtype=torch.bfloat16)
        state = conditioner(prompt=args.prompt)
        del conditioner, text_manager
        gc.collect()
        torch.cuda.empty_cache()

        transformer = MiniMaxH3Transformer3DModel.from_pretrained(
            args.ckpt_dir, subfolder="transformer", dtype=torch.bfloat16,
            parallel_config=TensorParallelConfig(tp_degree=world_size))
        pipe = workflow.init_pipeline(args.ckpt_dir)
        pipe.update_components(transformer=transformer)
        pipe.load_components(dtype=torch.bfloat16)
        pipe.vae.to(device)
        pipe.audio_vae.to(device)

        def generate(**kwargs):
            return pipe(state=state, **kwargs)
    elif args.num_gpus == 2:
        if torch.cuda.device_count() < 2:
            raise RuntimeError("--num_gpus 2 requires two visible CUDA devices")
        workflow = ModularPipeline.from_pretrained(args.ckpt_dir).blocks.get_workflow("t2va")
        text_manager = ComponentsManager()
        text_manager.enable_auto_cpu_offload(device="cuda:1")
        conditioner = workflow.sub_blocks.pop("text_encoder").init_pipeline(
            args.ckpt_dir, components_manager=text_manager)
        conditioner.load_components(dtype=torch.bfloat16)
        manager = ComponentsManager()
        manager.enable_auto_cpu_offload(device="cuda:0")
        pipe = workflow.init_pipeline(args.ckpt_dir, components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16)

        def generate(**kwargs):
            return pipe(state=conditioner(prompt=args.prompt), **kwargs)
    elif args.num_gpus == 1:
        manager = ComponentsManager()
        pipe = ModularPipeline.from_pretrained(args.ckpt_dir, workflow="t2va",
                                               components_manager=manager)
        pipe.load_components(dtype=torch.bfloat16)
        manager.enable_auto_cpu_offload(device="cuda", memory_reserve_margin="12GB")

        def generate(**kwargs):
            return pipe(prompt=args.prompt, **kwargs)
    else:
        raise ValueError("Without --shard_weights, --num_gpus must be 1 or 2.")

    result = generate(height=height, width=width, num_frames=args.num_frames,
                      num_inference_steps=args.sample_steps,
                      generator=torch.Generator().manual_seed(args.seed),
                      output_type="pil", output=["videos", "audio", "sampling_rate"])
    if not args.shard_weights or dist.get_rank() == 0:
        frames = result["videos"][0]
        if (width, height) != args.size:
            left = (width - output_width) // 2
            top = (height - output_height) // 2
            frames = [frame.crop((left, top, left + output_width,
                                  top + output_height)) for frame in frames]
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        encode_video(frames, fps=24, output_path=str(output),
                     audio=result["audio"][0], audio_sample_rate=result["sampling_rate"])
    if args.shard_weights:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
