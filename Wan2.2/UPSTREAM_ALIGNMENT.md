# Wan2.2 alignment audit

Compared against official Wan-Video/Wan2.2 commit
[`1ea34ff48f87168174e12956e200b1d908b1c5ff`](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff).
This audit covers the local repository, not the separate cluster deployment.

## Intended inference differences

CineScale generates a native-resolution base latent (1280 × 720 for A14B),
bilinearly upsamples it, adds freshly sampled Gaussian noise at a selected
scheduler timestep, and resumes denoising at the target resolution. Refinement
partitions queries into non-overlapping spatial tiles spanning all latent frames.
Each tile attends to every video key/value; only distant keys' spatial RoPE
coordinates are compressed. Temporal positions, learned projections, attention
scale, text cross-attention, and classifier-free guidance retain Wan's definitions.

RoPE limits come from each configured reference token grid minus one. Tile and
per-side band sizes are 20% of (limit + 1), rounded half up. These reference sizes
are explicit inference assumptions; this audit does not establish the checkpoints'
full training-resolution distributions.

Spatial tiled VAE decoding remains the default by user choice to reduce GPU
memory. It is an additional approximation: padding, tile boundaries, and the
chosen VAE dtype can affect decoded pixels. Compare generated latents separately
from decoded videos when studying attention changes.

## Corrections made during the audit

- Use upstream UniPC by default for both stages. `--sample_solver dpm++` selects
  upstream DPM++ with its default order 2; refinement previously hard-coded order 1.
- Give generation a dedicated, explicitly seeded device generator, independent of
  model-initialization/global RNG consumption. Base noise now follows upstream's
  seeded FP32 draw. Each prompt starts from the supplied seed, including batch runs.
- Preserve FP32 diffusion latents when upscaling instead of casting them to the
  VAE decode dtype. Direct-noise initialization is FP32 as well.
- Use the upstream block and sequence-parallel forward paths when tiled attention
  is disabled. Retain memory-saving chunking/broadcasting for tiled refinement.
- Keep chunked modulation and sequence-parallel RoPE output in upstream FP32;
  avoid additional premature low-precision casts.
- Remove unused sequence-parallel activation checkpointing and autograd-gather
  extensions, and the unused A14B model-construction callback.
- Preserve the A14B pipeline's experts after `generate()` instead of deleting
  their weights, restoring the ability to call generation repeatedly.

These corrections change outputs relative to earlier CineScale runs. Use a new
output directory when comparing them; existing completed results are skipped by
the sweep script.

## Remaining repository extensions

The repositories are not byte-identical. In addition to the intended CineScale
algorithm and tiled VAE decoding, these supporting extensions remain:

| Files | Extension |
|---|---|
| `wan/modules/model.py` | Query tiling, per-tile RoPE, chunked refinement intermediates |
| `wan/distributed/sequence_parallel.py`, `ulysses.py` | Tiled query distribution, prepared global head-sharded K/V, bounded RoPE temporaries |
| `wan/distributed/fsdp.py` | Guard against a missing FSDP handle during cleanup |
| `generate.py`, `wan/text2video.py` | Latent saving, separate decode, output-grid alignment/cropping |
| `wan/configs/__init__.py`, `wan/__init__.py` | Extra output sizes and Wan2.1 1.3B registration |
| `wan/text2video_single.py`, `wan/configs/wan_t2v_1_3B.py` | Added Wan2.1 single-DiT support |
| `cinescale.py`, sweep scripts | Two-stage inference, optional V2V, output/resume handling |

The coupled baseline sweep enables the same query-tiled attention executor for
direct high-resolution Wan generation, but sets `compress_rope=False`, so
queries and keys retain ordinary Wan RoPE coordinates. CineScale keeps its
compressed-RoPE setting during high-resolution refinement.

Text-to-video
CineScale does not use image-conditioning masks or frame-visibility changes.
The local VAE implementations, T5 encoder, FlashAttention wrapper, solver source,
and original A14B/5B config files match the audited upstream source byte-for-byte.
The standard I2V, TI2V, speech-to-video, and animation pipeline source files also
match upstream, though they share the modified model/attention modules.

## Validation

All seven CPU tests passed in the cluster LAVA environment using isolated copies
of the local and official source trees. Local Python syntax and shell syntax
checks also passed. These tests did not modify the deployed cluster checkout.

`tests/test_upstream_alignment.py` loads definitions from both source trees,
uses a CPU SDPA backend instead of CUDA FlashAttention, and checks:

- Identical core source files and compatible tiny-model state dictionaries.
- Untiled model parity and tiled model parity when RoPE compression is inactive.
- Chunked modulation/FFN parity across a chunk boundary, including BF16 inputs.
- Chunked RoPE values and FP32 output, including padded distributed positions.
- Seeded base-noise parity and FP32 preservation through latent upscaling.
- Upstream UniPC and DPM++ schedules and full/partial denoising trajectories,
  including A14B expert switching and guidance.
- Two-process tiled attention versus single-process attention, including spatial
  edge tiles, warped coordinates, and padding. CPU Gloo all-gather emulates the
  layout exchange; this does not test NCCL's all-to-all implementation.

Run with an independently downloaded upstream checkout:

```bash
python tests/test_upstream_alignment.py --upstream /path/to/official/Wan2.2 -v
```

No full-checkpoint CUDA, FlashAttention, NCCL, or end-to-end video equivalence is
claimed by these CPU tests. Mathematical equivalence of memory optimizations does
not imply bit-identical GPU results across kernel shapes or precision settings.
