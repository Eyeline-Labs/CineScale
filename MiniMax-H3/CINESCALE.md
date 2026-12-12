# CineScale for MiniMax-H3 text-to-video

Use the pinned H3 Diffusers build in `requirements.txt` and the full H3 model
weights. For transformer weight sharding, also install `requirements-tp.txt`.
This is an experimental inference path for the `t2va` workflow.

```bash
python MiniMax-H3/cinescale.py \
  --ckpt_dir MiniMax-H3 \
  --prompt "A red fox crossing a snowy forest" \
  --size '2560*1440' \
  --output h3_cinescale.mp4
```

To skip native-resolution base generation and use an input video:

```bash
python MiniMax-H3/cinescale.py \
  --ckpt_dir MiniMax-H3 \
  --prompt "A red fox crossing a snowy forest" \
  --input_video input.mp4 \
  --num_frames 124 \
  --size '2560*1440' \
  --output h3_cinescale.mp4
```

The input video must contain exactly `--num_frames` frames at H3's 24 fps and
use a frame count accepted by H3. The driver encodes it once. For prompt-only
generation it retains H3's native video latent directly. Both routes resize
the video latent spatially, add noise at the start of the final
`--round_noise_steps` (30 by default), and run H3's video schedule tail. For
prompt-only runs, the native base audio latent is noised to the matching audio
schedule suffix and denoised during refinement; it is never spatially resized.
With an input video, audio is generated from noise during refinement. The
resulting H3 audio is muxed into the MP4.

H3's internal video canvas must be divisible by 32 in each spatial dimension.
The driver rounds each requested dimension up to a valid canvas, then center
crops the decoded frames to the requested output size. For example, a
1920×1080 output uses a 1920×1088 internal canvas.

The query tile and each spatial halo use the trained H3 token geometry
(`5×8` tokens). For each tile, CineScale expands the video query and key
spatial coordinates around that tile's original H3 coordinate center, scaling
neighbor spacing to the native 768p spacing. Remote video keys beyond the halo
are linearly remapped so their offsets stay within H3's native maximum RoPE
offsets, independently for height and width. This lets each video query tile
use one standard joint-attention call with a single query rotation. Temporal
coordinates and text/audio key coordinates remain unchanged; video-query
positions shift away from the tile center, so their attention to text/audio is
not exactly the original H3 geometry. Text/audio queries retain baseline H3
attention. The single-process path supports CPU offloading on one GPU, or a
two-GPU component split with Qwen text conditioning on the second visible GPU
and the H3 denoiser/VAE on the first. The torchrun path shards transformer
weights with tensor parallelism; it does not shard the video-token sequence or
tiled-attention activations. Neither path has been validated on the full
checkpoint in this checkout.

To sweep 1080p through 4K with a JSON file containing a `prompts` list, first
run `run_baseline_resolutions.sh` at its default `1344*768` start resolution.
The CineScale sweep reuses each prompt's `1344x768_0001.mp4` baseline video
from `BASELINE_ROOT` (default: `MiniMax-H3/baseline_outputs`) as its input, so
it does not generate the native base video again. Set `BASELINE_ROOT` if the
baseline videos were written elsewhere. The baseline prompt snapshot must
match the CineScale prompt list.

```bash
GPU_IDS=0,1 NPROC_PER_NODE=2 \
CKPT_DIR="$HOME/MiniMax-H3-weights" \
PROMPTS_JSON="$HOME/CineScale/Wan2.2/prompts_10.json" \
OUTPUT_ROOT="$HOME/CineScale/h3_baseline_output" \
BASE_SEED=42 SKIP_EXISTING=true \
bash MiniMax-H3/run_baseline_resolutions.sh
```

Then run the CineScale sweep:

```bash
GPU_IDS=0 NPROC_PER_NODE=1 \
CKPT_DIR="$HOME/MiniMax-H3-weights" \
PROMPTS_JSON="$HOME/CineScale/Wan2.2/prompts_10.json" \
OUTPUT_ROOT="$HOME/CineScale/h3_cinescale_output" \
BASELINE_ROOT="$HOME/CineScale/h3_baseline_output" \
BASE_SEED=42 SKIP_EXISTING=true \
bash MiniMax-H3/run_cinescale_resolutions.sh
```

Use `--prompt 'text'` instead of `PROMPTS_JSON` for one prompt. Set
`START_RESOLUTION='2560*1440'` to resume the sweep at 1440p. With
`GPU_IDS=0,1 NPROC_PER_NODE=1`, the single process places whole components on
separate GPUs. To shard denoiser weights across two GPUs, first install the
newer Diffusers revision, then launch two ranks:

```bash
pip install -r MiniMax-H3/requirements-tp.txt
GPU_IDS=0,1 NPROC_PER_NODE=2 \
CKPT_DIR="$HOME/MiniMax-H3-weights" \
PROMPTS_JSON="$HOME/CineScale/Wan2.2/prompts_10.json" \
OUTPUT_ROOT="$HOME/CineScale/h3_tp_output" \
BASE_SEED=42 SKIP_EXISTING=true \
bash MiniMax-H3/run_cinescale_resolutions.sh
```

The same launcher accepts four GPUs with `GPU_IDS=0,1,2,3
NPROC_PER_NODE=4`. All ranks run the same prompt and each holds a shard of the
transformer. Only rank 0 writes the video. The text conditioner is loaded and
released before the sharded transformer loads. Tiled attention still retains
the full packed sequence on every rank, so high-resolution activation memory
can still limit the run.
