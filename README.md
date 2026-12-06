[![Paper](https://img.shields.io/badge/cs.CV-Paper-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2508.15774)
[![Project Page](https://img.shields.io/badge/Project-Website-green?logo=googlechrome&logoColor=green)](https://eyeline-labs.github.io/CineScale/)

> **Note:** This repository is under construction. 


<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/CineScale_Header_Dark.png">
    <source media="(prefers-color-scheme: light)" srcset="Figures/CineScale_Header_Light.png">
    <img src="Figures/CineScale_Header_Light.png" alt="CineScale: Open-Sourcing Tuning-Free High-Resolution Video Generation" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://gordonchen19.github.io">Gordon Chen</a><sup>†</sup>,
  <a href="http://haonanqiu.com/">Haonan Qiu</a><sup>†</sup>,
  <a href="https://ningyu1991.github.io/">Ning Yu</a><sup>*</sup>,
  <a href="https://ziqihuangg.github.io">Ziqi Huang</a>,
  <a href="https://www.pauldebevec.com/">Paul Debevec</a>,
  <a href="https://liuziwei7.github.io/">Ziwei Liu</a><sup>*</sup>
</p>

<p align="center">
  <sup>†</sup> Equal contribution &nbsp;&nbsp; <sup>*</sup> Corresponding authors
</p>


<p align="center">From Nanyang Technological University and Netflix Eyeline Studios.</p>


## ⚡ TL;DR

Most video generators are trained at limited spatial resolutions due to the scarcity of high-resolution 4K video data and the prohibitive computational cost of large-scale training on such data. Most video diffusion models are trained on 720p videos and are therefore effectively limited to generating videos at similar resolutions during inference. To address this gap, we propose CineScale. CineScale, to the best of our knowledge, is the first tuning-free inference framework enabling pretrained video diffusion models to generate high-fidelity videos at resolutions far beyond those encountered during training, without any fine-tuning.

CineScale unlocks tuning-free 4K video generation ([Watch our Video Demo here](https://eyeline-labs.github.io/CineScale/))!

## 🎬 Qualitative Results

<p align="center">
  <img src="Figures/Teaser_2.png" alt="Qualitative 4K video generation results from CineScale" width="100%">
</p>

<p align="center"><em>Qualitative 4K video generation results produced by CineScale.</em></p>

<p align="center">
  <img src="Figures/4K_Comparison.png" alt="Qualitative comparison of CineScale with existing video generation models" width="100%">
</p>

<p align="center"><em>Qualitative comparison with existing video generation models.</em></p>


## 📊 Quantitative Results

CineScale substantially improves perceptual quality at high resolution, with
the strongest gains in aesthetic and imaging quality. Subject consistency,
background consistency, and motion smoothness remain comparable to the base
model because CineScale focuses on recovering fine-grained spatial details
while preserving the temporal behavior and semantic structure established by
the low-resolution generation.

**VBench comparison across different target resolutions.** SC: Subject Consistency; BC: Background Consistency; TF: Temporal Flickering; AQ: Aesthetic Quality; IQ: Imaging Quality. Higher is better for every metric. The best, second-best, and third-best results are marked in **bold**, <u>underline</u>, and *italics*, respectively.

| Method | SC ↑ | BC ↑ | TF ↑ | AQ ↑ | IQ ↑ | Average ↑ |
|---|---:|---:|---:|---:|---:|---:|
| *Tuning-Free* | | | | | | |
| Wan2.1-720p | 0.9570 | 0.9605 | 0.9845 | 0.5646 | 0.6828 | 0.8299 |
| Wan2.1-1K | 0.9540 | 0.9645 | 0.9898 | 0.4989 | 0.5826 | 0.7980 |
| Wan2.1-4K | 0.9470 | 0.9760 | <u>0.9950</u> | 0.2880 | 0.3740 | 0.7160 |
| CineScale-2K (Ours) | *0.9734* | <u>0.9777</u> | 0.9795 | **0.6488** | <u>0.7156</u> | **0.8581** |
| *Tuning-Based* | | | | | | |
| UltraWan-1K | 0.9586 | 0.9661 | 0.9853 | 0.5686 | 0.6966 | 0.8350 |
| UltraWan-4K | 0.9581 | 0.9611 | 0.9771 | 0.5769 | *0.7144* | 0.8375 |
| UltraGen-1080P | <u>0.9771</u> | <u>0.9777</u> | **0.9961** | 0.5819 | **0.7350** | <u>0.8536</u> |
| UltraGen-4K | **0.9854** | **0.9894** | *0.9933* | 0.5787 | 0.6832 | *0.8460* |
| LUVE-2K | 0.9583 | 0.9676 | 0.9818 | <u>0.5978</u> | 0.7115 | 0.8434 |
| LUVE-4K | 0.9536 | 0.9646 | 0.9809 | *0.5891* | 0.7133 | 0.8403 |


## ⚙️ Setup

The setup follows exactly from the original Wan2.2 Repository. (https://github.com/Wan-Video/Wan2.2)


## 💫 Usage

Deffine your prompts in:

```bash
Wan2.2/prompts.json
```

For instance:

```bash
{
    "prompts": [
        "A little girl, lost in the city and separated from her parents in New York's Times Square, looks up. **The camera tilts up**, following her gaze. Starting from the ground, it slowly reveals the massive, glittering, and dizzying skyscrapers and billboards, powerfully emphasizing her smallness and helplessness in a vast world."
    ]   
}
```

and then run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=5 CineScale/Wan2.2/cinescale.py \
  --prompts_json CineScale/Wan2.2/prompts_2.json \
  --output_dir CineScale/example_videos \
  --ckpt_dir Wan2.2-T2V-A14B \
  --frame_num 41 \
  --round_noise_steps 25 \
  --ulysses_size 5 \
  --dit_fsdp \
  --t5_cpu \
  --offload_model true 
```

### Upstream alignment

CineScale uses upstream UniPC by default for both base generation and refinement;
`--sample_solver dpm++` selects upstream second-order DPM++. Diffusion latents stay
FP32 independently of VAE decode precision. Tiled VAE decoding remains enabled
for lower memory use. See the [source alignment audit](Wan2.2/UPSTREAM_ALIGNMENT.md)
for retained extensions, numerical checks, and comparison limitations.

### CineScale resolution sweep

Run the same prompts and seed at 1080p, 1440p, 1800p, and 4K:

```bash
CKPT_DIR=/path/to/Wan2.2-T2V-A14B \
PROMPTS_JSON=Wan2.2/prompts.json \
bash Wan2.2/run_cinescale_resolutions.sh
```

Pass one prompt directly with `--prompt` (takes precedence over `PROMPTS_JSON`):

```bash
CKPT_DIR=/path/to/Wan2.2-T2V-A14B \
OUTPUT_ROOT=Wan2.2/my_prompt_outputs \
bash Wan2.2/run_cinescale_resolutions.sh --prompt "A cinematic aerial shot of a coastal city at sunset."
```

Defaults are five GPUs, 41 frames, 40 sampling steps, and 25 refinement steps.
For a single prompt, resolution-named files are saved directly under
`OUTPUT_ROOT`, for example `3200x1800.pt` and `3200x1800.mp4`, matching
the coupled sweep layout. For multiple prompts, a prompt index is appended
(e.g. `3200x1800_0001.mp4`) to prevent collisions. Prompt JSON metadata and
a hidden `.latent_work` staging directory also live under `OUTPUT_ROOT`.
Existing files in the previous nested layout are left untouched.
Completed videos are skipped and existing latents are reused for decoding.
Set `START_RESOLUTION=2560x1440` to resume at 1440p, or `SKIP_EXISTING=false`
to regenerate. Use a new output root when changing generation settings.
The prompt list is saved and checked when resuming.

Override `GPU_IDS`, `NPROC_PER_NODE`, `BASE_SEED`, `FRAME_NUM`, `SAMPLE_STEPS`,
`ROUND_NOISE_STEPS`, `OUTPUT_ROOT`, or `MODEL_VARIANT` through the environment.
Set `NPROC_PER_NODE=1` for a single-process run. Additional CineScale options
can follow the script name; sweep-managed options take precedence.
The same seed is reset per prompt and resolution, with fresh Gaussian
refinement noise sampled directly at the target latent size. Base Wan2.2
resolution sweeps also sample directly at each target size.
Target dimensions follow CineScale's aspect-ratio preservation and latent-grid
alignment, so the decoded size can differ slightly from the resolution label.

The direct Wan baseline sweep also accepts the same prompt-list format and
flat indexed output layout:

```bash
PROMPTS_JSON=Wan2.2/prompts_120.json \
OUTPUT_ROOT=Wan2.2/coupled_resolution_outputs \
bash Wan2.2/run_coupled_resolutions.sh
```

With multiple prompts, files are named like `3200x1800_0001.mp4`; with one
prompt, they keep the simpler `3200x1800.mp4` naming. A direct `--prompt` can
be used instead of `PROMPTS_JSON`.

The baseline sweep enables query-tiled self-attention with standard,
uncompressed Wan RoPE. It remains direct target-resolution Wan generation and
does not add CineScale's 720p base generation, latent upscaling, refinement,
or RoPE compression.

### Video-to-Video (V2V)

Add `--input_video` to refine an existing video. The prompt in `prompts.json`
guides the refinement.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=5 CineScale/Wan2.2/cinescale.py \
  --input_video path/to/input.mp4 \
  --prompts_json CineScale/Wan2.2/prompts.json \
  --output_dir CineScale/v2v_latents \
  --ckpt_dir Wan2.2-T2V-A14B \
  --size '3840*2160' \
  --frame_num 41 \
  --round_noise_steps 25 \
  --ulysses_size 5 \
  --dit_fsdp \
  --t5_cpu \
  --offload_model true
```

CineScale samples up to `--frame_num` frames, VAE-encodes the video, bilinearly
upsamples its latent to `--size`, and runs high-resolution refinement. Keep
`--round_noise_steps` below `--sample_steps`; a full restart discards the input.

Wan2.2 TI2V-5B checkpoints are also supported. The model
variant is detected from the standard checkpoint layout, or it can be selected
explicitly:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python CineScale/Wan2.2/cinescale.py \
  --prompts_json CineScale/Wan2.2/prompts.json \
  --output_dir CineScale/example_videos_5b \
  --ckpt_dir Wan2.2-TI2V-5B \
  --model_variant ti2v-5B \
  --offload_model true \
  --convert_model_dtype \
  --t5_cpu
```

The 5B path uses its native `1280*704` prompt base, Wan2.2 VAE, 24 FPS, 50
sampling steps, and shift 5.0 unless those settings are overridden.

Wan2.1 T2V-1.3B checkpoints are supported through the single-DiT path. Its
standard checkpoint layout can be detected automatically, or selected
explicitly. It generates its prompt base at `832*480`.

Attention defaults derive from each model's training-reference resolution and
VAE/patch strides. Maximum relative RoPE offsets equal token-grid dimensions
minus one. Query tiles and per-side bands each use 20% of (maximum offset + 1),
rounded to the nearest token, half up. Output size and `--prompt_base_size`
overrides do not change this reference. Explicit tile/band overrides remain
supported; bands are clipped at image edges and to the available RoPE budget.

| Model | Reference pixels W × H | Maximum offset x / y | Query tile W × H | Band horizontal / vertical |
|---|---|---|---|---|
| A14B | 1280 × 720 | 79 / 44 | 16 × 9 | 16 / 9 |
| TI2V-5B | 1280 × 704 | 39 / 21 | 8 × 4 | 8 / 4 |
| T2V-1.3B | 832 × 480 | 51 / 29 | 10 × 6 | 10 / 6 |

For A14B, the full uncompressed region is 48 × 27 tokens, including bands.

Example for 1.3B:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc_per_node=4 CineScale/Wan2.2/cinescale.py \
  --prompts_json CineScale/Wan2.2/prompts.json \
  --output_dir CineScale/example_videos_1_3b \
  --ckpt_dir Wan2.1-T2V-1.3B \
  --model_variant wan2.1-t2v-1.3B \
  --block_tiled_self_attn true \
  --frame_num 41 \
  --round_noise_steps 40 \
  --ulysses_size 4 \
  --dit_fsdp \
  --t5_cpu \
  --offload_model true
```

This path uses an `832*480` prompt base, the Wan2.1 VAE, a single DiT,
16 FPS, 50 sampling steps, and shift 8.0 unless overridden.
When decoding its high-resolution latent payloads, CineScale automatically uses
`64*64` VAE latent tiles in both spatial dimensions. The tile size can be
overridden with `--vae_decode_tile_height` and `--vae_decode_tile_width`.

To decode the video, run: 

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python CineScale/Wan2.2/cinescale.py \
  --decode_latent path/to/video_latent.pt \
  --ckpt_dir checkpoint/to/model_weights/Wan2.2-T2V-A14B
```

To inspect, batch-decode, and optionally score every completed latent payload,
use `vbench_batch.py`. The VAE is loaded once and the decoded MP4 files are
written to a separate directory:

```bash
CUDA_VISIBLE_DEVICES=0 \
python CineScale/Wan2.2/vbench_batch.py \
  --latents_dir CineScale/example_videos_1_3b \
  --videos_dir CineScale/vbench_videos_1_3b \
  --prompts_json CineScale/Wan2.2/prompts.json \
  --ckpt_dir Wan2.1-T2V-1.3B \
  --model_variant wan2.1-t2v-1.3B \
  --latent_key final_latent \
  --run_vbench
```

The script prints the stored prompt for every `.pt`, skips existing MP4 files
unless `--overwrite` is supplied, writes a JSON manifest beside the video
directory, and runs the six dimensions supported by VBench custom-input mode.
Use `--list_only` to inspect payloads without decoding them.



## 🤗 Acknowledgements
This codebase is built on top of the open-source implementation of [Wan2.2](https://github.com/Wan-Video/Wan2.2) repository.

## 📖 Citation
If you find CineScale useful in your research or projects, consider citing our paper:
```bib
@article{chen2026cinescale,
  title={CineScale: Tuning-Free High-Resolution Video Generation},
  author={Chen, Gordon and Qiu, Haonan and Yu, Ning and Huang, Ziqi and Debevec, Paul and Liu, Ziwei},
  journal={arXiv preprint arXiv:2508.15774},
  year={2026}
}
```
