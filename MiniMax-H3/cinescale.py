"""Two-stage, spatial-only CineScale inference for MiniMax-H3 text-to-video.

Requires the pinned Diffusers H3 build in requirements.txt. The Wan pipeline is
independent of this driver. H3 audio is retained from the base pass, or sampled
jointly with the refinement when an external video supplies the base latent.
"""

import argparse
import gc
import os
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.distributed as dist

from cinescale_geometry import (padded_canvas, resize_video_latent_spatial,
                                training_rope_bounds, training_rope_spans,
                                training_rope_steps,
                                training_tile_geometry)


BASE_WIDTH = 1344
BASE_HEIGHT = 768


def parse_size(value):
    try:
        width, height = (int(x) for x in value.lower().replace("x", "*").split("*"))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("Use WIDTH*HEIGHT, e.g. 2560*1440") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("Output dimensions must be positive")
    return width, height


class SpatialTiledAttention:
    """Tile video queries; keep text/audio queries and their RoPE unchanged."""

    def __init__(self, transformer, height, width, tile_h, tile_w, halo_h, halo_w):
        self.transformer = transformer
        self.grid_h, self.grid_w = height // 32, width // 32
        self.tile_h, self.tile_w = tile_h, tile_w
        self.halo_h, self.halo_w = halo_h, halo_w
        self.max_rope_y, self.max_rope_x = training_rope_spans()
        self.native_step_y, self.native_step_x = training_rope_steps()
        self.rope_bounds_y, self.rope_bounds_x = training_rope_bounds()
        self.positions = None
        self.video_indices = None
        self.original_rope = transformer.rope.forward
        self.processors = []
        self.forward_hook = None

    def _rope(self, module, position_ids):
        self.positions = position_ids
        return self.original_rope(position_ids)

    def __enter__(self):
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        owner = self

        class Processor:
            _attention_backend = None
            _parallel_config = None

            def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
                if owner.positions is None or owner.video_indices is None:
                    raise RuntimeError("H3 tiled attention needs the packed video layout")
                if attn.fused_projections:
                    q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
                else:
                    q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
                q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
                k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
                v = v.unflatten(-1, (-1, attn.head_dim))
                cos, sin = rotary_emb
                output = torch.empty_like(q)
                video_idx = owner.video_indices
                positions = owner.positions

                # Keep the original target-grid positions here. Each spatial
                # tile gets its own center-anchored expansion below; text,
                # audio, and temporal coordinates remain untouched.
                spatial_area = owner.grid_h * owner.grid_w
                original_video_pos = positions.index_select(0, video_idx).clone()
                # Text/audio queries retain the original full attention.
                if video_idx.numel() < q.shape[1]:
                    is_video_query = torch.zeros(q.shape[1], dtype=torch.bool, device=q.device)
                    is_video_query[video_idx] = True
                    nonvideo = (~is_video_query).nonzero().flatten()
                    q_nonvideo = _apply_rotary_emb(q.index_select(1, nonvideo),
                                                    cos.index_select(0, nonvideo),
                                                    sin.index_select(0, nonvideo))
                    k_original = _apply_rotary_emb(k, cos, sin)
                    output[:, nonvideo] = dispatch_attention_fn(
                        q_nonvideo, k_original, v, attn_mask=attention_mask,
                        dropout_p=0.0, is_causal=False,
                        backend=self._attention_backend,
                        parallel_config=self._parallel_config)
                    del k_original

                if video_idx.numel() % spatial_area:
                    raise ValueError("H3 video-token count does not match target spatial grid")
                frames = video_idx.numel() // spatial_area

                # Build query tiles from the original H3 video grid, then
                # transform each tile's query/key RoPE coordinates separately.
                spatial_positions = original_video_pos[:spatial_area]
                y_coordinates = spatial_positions[:, 1].reshape(
                    owner.grid_h, owner.grid_w)[:, 0]
                x_coordinates = spatial_positions[:, 2].reshape(
                    owner.grid_h, owner.grid_w)[0]

                y_ranges = [(y0, min(y0 + owner.tile_h, owner.grid_h))
                            for y0 in range(0, owner.grid_h, owner.tile_h)]
                x_ranges = [(x0, min(x0 + owner.tile_w, owner.grid_w))
                            for x0 in range(0, owner.grid_w, owner.tile_w)]
                for y0, y1 in y_ranges:
                    for x0, x1 in x_ranges:
                        local = torch.arange(spatial_area, device=q.device)
                        selected = ((local // owner.grid_w >= y0) &
                                    (local // owner.grid_w < y1) &
                                    (local % owner.grid_w >= x0) &
                                    (local % owner.grid_w < x1)).nonzero().flatten()
                        indices = video_idx.reshape(frames, spatial_area)[:, selected].flatten()
                        # Transform video spatial query/key coordinates for
                        # this tile; preserve time and nonvideo token IDs.
                        warped = positions.clone()
                        video_pos = original_video_pos.clone()
                        for axis, coordinates, edge0, edge1, halo_tokens, trained_span, native_step in (
                                (1, y_coordinates, y0, y1,
                                 owner.halo_h, owner.max_rope_y,
                                 owner.native_step_y),
                                (2, x_coordinates, x0, x1,
                                 owner.halo_w, owner.max_rope_x,
                                 owner.native_step_x)):
                            # Expand this tile and its local key halo around
                            # the tile's original H3 center. This gives local
                            # video tokens native 768p spacing while keeping
                            # the tile center anchored in H3's target grid.
                            center = (coordinates[edge0] +
                                      coordinates[edge1 - 1]) * 0.5
                            h3_step = ((coordinates[-1] - coordinates[0]) /
                                       max(coordinates.numel() - 1, 1))
                            scale = native_step / h3_step
                            expanded = center + (coordinates - center) * scale
                            # The halo follows the current query tile.  Using
                            # the tile-relative bounds keeps its size fixed.
                            halo_index = max(0, edge0 - halo_tokens)
                            halo_end = min(expanded.numel() - 1,
                                           edge1 - 1 + halo_tokens)
                            low_bound, high_bound = (
                                owner.rope_bounds_y if axis == 1
                                else owner.rope_bounds_x)
                            interval_lo = expanded[halo_index]
                            interval_hi = expanded[halo_end]
                            if interval_hi - interval_lo > high_bound - low_bound:
                                raise ValueError(
                                    "Expanded H3 tile plus halo exceeds the native "
                                    "RoPE range; reduce tile/halo size or expansion.")
                            shift = torch.clamp(
                                expanded.new_tensor(low_bound) - interval_lo,
                                min=0.0)
                            shift = torch.minimum(
                                shift, expanded.new_tensor(high_bound) - interval_hi)
                            expanded = expanded + shift
                            video_values = video_pos[:, axis]
                            video_values = center + (video_values - center) * scale + shift
                            query_lo = expanded[edge0]
                            query_hi = expanded[edge1 - 1]
                            lo = expanded[halo_index]
                            hi = expanded[halo_end]
                            # Keep the expanded query+halo coordinates intact;
                            # compress only remote video-key tails so their
                            # offsets stay within the native H3 span.
                            left_target = max(expanded[0],
                                              query_hi - trained_span)
                            right_target = min(expanded[-1],
                                               query_lo + trained_span)
                            left_source_span = lo - expanded[0]
                            left_target_span = lo - left_target
                            right_source_span = expanded[-1] - hi
                            right_target_span = right_target - hi
                            values = video_values
                            left_scale = (left_target_span /
                                          left_source_span.clamp_min(1e-6)).clamp(0.0, 1.0)
                            right_scale = (right_target_span /
                                           right_source_span.clamp_min(1e-6)).clamp(0.0, 1.0)
                            lower = torch.where(
                                values < lo,
                                lo - (lo - values) * left_scale,
                                values)
                            upper = torch.where(
                                lower > hi,
                                hi + (lower - hi) * right_scale,
                                lower)
                            video_pos[:, axis] = upper
                        warped.index_copy_(0, video_idx, video_pos)
                        key_cos, key_sin = owner.original_rope(warped)
                        rotated_key = _apply_rotary_emb(k, key_cos, key_sin)
                        query_positions = warped.index_select(0, indices)
                        query_cos, query_sin = owner.original_rope(query_positions)
                        q_base = q.index_select(1, indices)
                        q_tile_video = _apply_rotary_emb(
                            q_base, query_cos, query_sin)
                        q_tile_original = _apply_rotary_emb(
                            q_base, cos.index_select(0, indices),
                            sin.index_select(0, indices))

                        # Use transformed Q/K for video keys and original Q/K
                        # for text/audio keys, then normalize all logits with
                        # one exact online softmax. This avoids a full QxK
                        # score allocation at high resolution.
                        key_is_video = torch.zeros(
                            k.shape[1], dtype=torch.bool, device=k.device)
                        key_is_video[video_idx] = True
                        running_max = torch.full(
                            (q.shape[0], q_tile_video.shape[2], q_tile_video.shape[1], 1),
                            -torch.inf, dtype=torch.float32, device=q.device)
                        running_sum = torch.zeros_like(running_max)
                        running_value = torch.zeros(
                            q.shape[0], q_tile_video.shape[2], q_tile_video.shape[1],
                            v.shape[-1], dtype=torch.float32, device=q.device)
                        chunk_size = 2048
                        for key_start in range(0, k.shape[1], chunk_size):
                            key_end = min(key_start + chunk_size, k.shape[1])
                            key_slice = slice(key_start, key_end)
                            k_chunk = rotated_key[:, key_slice].float().transpose(1, 2)
                            q_video = q_tile_video.float().transpose(1, 2)
                            q_original = q_tile_original.float().transpose(1, 2)
                            video_scores = torch.matmul(q_video, k_chunk.transpose(-1, -2))
                            other_scores = torch.matmul(q_original, k_chunk.transpose(-1, -2))
                            mask = key_is_video[key_slice].view(1, 1, 1, -1)
                            scores = torch.where(mask, video_scores, other_scores)
                            scores.mul_(attn.head_dim ** -0.5)
                            if attention_mask is not None:
                                scores = scores + attention_mask[..., key_slice].float()
                            chunk_max = scores.amax(dim=-1, keepdim=True)
                            next_max = torch.maximum(running_max, chunk_max)
                            old_scale = torch.exp(running_max - next_max)
                            weights = torch.exp(scores - next_max)
                            values = v[:, key_slice].float().transpose(1, 2)
                            running_value = (running_value * old_scale
                                             + torch.matmul(weights, values))
                            running_sum = running_sum * old_scale + weights.sum(
                                dim=-1, keepdim=True)
                            running_max = next_max
                        tile_output = (running_value / running_sum).transpose(
                            1, 2).to(q.dtype)
                        output.index_copy_(1, indices, tile_output)
                output = output.flatten(2, 3).type_as(q)
                return attn.to_out[1](attn.to_out[0](output))

        self.transformer.rope.forward = MethodType(self._rope, self.transformer.rope)
        def capture_layout(module, args, kwargs):
            self.video_indices = kwargs["video_indices"]
        self.forward_hook = self.transformer.register_forward_pre_hook(
            capture_layout, with_kwargs=True)
        for block in self.transformer.transformer_blocks:
            attention = block.attn
            self.processors.append((attention, attention.processor))
            attention.set_processor(Processor())
        return self

    def __exit__(self, exc_type, exc, tb):
        for attention, original in self.processors:
            attention.set_processor(original)
        self.transformer.rope.forward = self.original_rope
        self.forward_hook.remove()
        self.positions = None
        self.video_indices = None


@contextmanager
def refinement_schedulers(pipe, full_steps, restart_steps, refine_base_audio):
    """Use the tail of the H3 video schedule with its original sigma values."""
    video, audio = pipe.scheduler, pipe.audio_scheduler
    original_video, original_audio = video.set_timesteps, audio.set_timesteps
    if restart_steps < 1 or restart_steps >= full_steps - 1:
        raise ValueError("restart_steps must be between 1 and full_steps - 2")
    # H3's schedule has ``full_steps`` sigmas (including terminal zero) but
    # only ``full_steps - 1`` evaluation timesteps. Keep the start sigma and
    # terminal sigma while selecting exactly ``restart_steps`` evaluations.
    start = full_steps - 1 - restart_steps

    def video_schedule(_, requested, device=None, **kwargs):
        original_video(full_steps, device=device, **kwargs)
        video.sigmas = video.sigmas[start:]
        video.timesteps = video.timesteps[start:]
        video.num_inference_steps = len(video.timesteps)

    def audio_schedule(_, requested, device=None, **kwargs):
        if refine_base_audio:
            # Re-noise the generated base audio latent to the same suffix
            # point, then refine it over the matching H3 audio schedule tail.
            original_audio(full_steps, device=device, **kwargs)
            audio.sigmas = audio.sigmas[start:]
            audio.timesteps = audio.timesteps[start:]
            audio.num_inference_steps = len(audio.timesteps)
        else:
            # With a video input there is no base audio latent, so generate
            # audio from noise using the requested number of evaluations.
            original_audio(restart_steps + 1, device=device, **kwargs)

    video.set_timesteps = MethodType(video_schedule, video)
    audio.set_timesteps = MethodType(audio_schedule, audio)
    try:
        yield start
    finally:
        video.set_timesteps = original_video
        audio.set_timesteps = original_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_dir", default="MiniMax-H3")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--input_video")
    parser.add_argument("--size", type=parse_size, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_frames", type=int, default=124)
    parser.add_argument("--sample_steps", type=int, default=50)
    parser.add_argument("--round_noise_steps", type=int, default=30)
    parser.add_argument("--num_gpus", type=int, default=1,
                        help="Number of visible GPUs: 1 for CPU offload, 2 for component split, or torchrun world size with --shard_weights.")
    parser.add_argument("--shard_weights", action="store_true",
                        help="Shard H3 transformer weights with tensor parallelism under torchrun.")
    args = parser.parse_args()

    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.utils.export_utils import encode_video
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition
    from diffusers.utils import load_video

    if args.shard_weights:
        from diffusers import MiniMaxH3Transformer3DModel, TensorParallelConfig

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if world_size != args.num_gpus or world_size < 2:
            raise ValueError("--num_gpus must match torchrun's world size (at least 2).")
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
        # Encode prompts before loading the sharded transformer. This keeps
        # Qwen's full weights off the GPU during video denoising.
        states = [conditioner(prompt=args.prompt)
                  for _ in range(1 if args.input_video else 2)]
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
            return pipe(state=states.pop(0), **kwargs)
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
            state = conditioner(prompt=args.prompt)
            return pipe(state=state, **kwargs)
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
    generator = torch.Generator().manual_seed(args.seed)
    audio_latents = None
    if args.input_video:
        frames = load_video(args.input_video)
        if len(frames) != args.num_frames:
            raise ValueError("Input video must have exactly --num_frames frames at 24 fps")
        pixels = torch.stack([torch.as_tensor(np.asarray(frame).copy()) for frame in frames])
        pixels = pixels.permute(3, 0, 1, 2).unsqueeze(0).to(pipe._execution_device)
        with torch.no_grad():
            pipe.vae.to(pipe._execution_device)
            base_latent = encode_vae_condition(pipe.vae, pixels, pipe.pixel_mean,
                                               pipe.pixel_std, encode_seed=args.seed)
            if not args.shard_weights:
                pipe.vae.to("cpu")
    else:
        base = generate(height=BASE_HEIGHT, width=BASE_WIDTH,
                        num_frames=args.num_frames, num_inference_steps=args.sample_steps,
                        generator=generator, output=["latents", "audio_latents"])
        base_latent, audio_latents = base["latents"], base["audio_latents"]
    output_width, output_height = args.size
    width, height = padded_canvas(output_width, output_height)
    if (width, height) != args.size and (not args.shard_weights or dist.get_rank() == 0):
        print(f"Using internal H3 canvas {width}x{height}; cropping output to "
              f"{output_width}x{output_height}", flush=True)
    target = resize_video_latent_spatial(base_latent, width, height)
    if target.shape[2] != base_latent.shape[2]:
        raise RuntimeError("Temporal latent dimension changed during spatial resize")

    tile_h, tile_w, halo_h, halo_w = training_tile_geometry()
    tiled = SpatialTiledAttention(
        pipe.transformer, height, width,
        tile_h, tile_w, halo_h, halo_w)
    with refinement_schedulers(pipe, args.sample_steps,
                               args.round_noise_steps, audio_latents is not None):
        # Construct the exact scheduler sigma before the pipeline resets it.
        pipe.scheduler.set_timesteps(args.sample_steps, device=target.device)
        sigma = pipe.scheduler.sigmas[0].to(target.device)
        noise = torch.randn(target.shape, generator=generator, dtype=torch.float32)
        noisy = (1 - sigma) * target.float() + sigma * noise.to(target.device)
        if audio_latents is not None:
            pipe.audio_scheduler.set_timesteps(args.sample_steps, device=target.device)
            audio_sigma = pipe.audio_scheduler.sigmas[0].to(target.device)
            audio_noise = torch.randn(
                audio_latents.shape, generator=generator, dtype=torch.float32
            ).to(target.device)
            audio_latents = (
                (1 - audio_sigma) * audio_latents.to(target.device).float()
                + audio_sigma * audio_noise
            ).to(audio_latents.dtype)
        # The wrapper has already selected the suffix; the pipeline resets it
        # to the same schedule when generation begins.
        with tiled:
            result = generate(height=height, width=width,
                              num_frames=args.num_frames, num_inference_steps=args.sample_steps,
                              latents=noisy, audio_latents=audio_latents,
                              generator=generator,
                              output_type="pil",
                              output=["videos", "audio", "sampling_rate"])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.shard_weights or dist.get_rank() == 0:
        frames = result["videos"][0]
        if (width, height) != args.size:
            left = (width - output_width) // 2
            top = (height - output_height) // 2
            frames = [frame.crop((left, top, left + output_width,
                                  top + output_height)) for frame in frames]
        encode_video(frames, fps=24, output_path=str(output),
                     audio=result["audio"][0], audio_sample_rate=result["sampling_rate"])
    if args.shard_weights:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
