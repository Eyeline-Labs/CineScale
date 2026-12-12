# Direct MiniMax-H3 baseline

`run_baseline_resolutions.sh` uses the same prompt JSON, high-resolution targets,
output filenames, and GPU settings as the CineScale sweep. It begins with H3's
native 1344×768 canvas, analogous to Wan's native 1280×720 baseline. Each video
is generated directly at its target resolution with H3's original full self-attention and
spatial RoPE. It does not generate a 768p base or run CineScale refinement.

```bash
GPU_IDS=0,1 \
NPROC_PER_NODE=2 \
CKPT_DIR="$HOME/MiniMax-H3" \
PROMPTS_JSON="$HOME/CineScale/Wan2.2/prompts_10.json" \
OUTPUT_ROOT="$HOME/CineScale/h3_baseline_output" \
BASE_SEED=42 \
SKIP_EXISTING=true \
bash MiniMax-H3/run_baseline_resolutions.sh
```

Set `START_RESOLUTION='3840*2160'` to start at 4K, or pass `--prompt 'text'`
for one prompt. By default each video has 124 frames at 24 fps and uses the
50-point H3 scheduler. The launcher saves `prompts.json`, per-prompt JSON files
under `prompt_inputs/`, and MP4 files named `WIDTHxHEIGHT_0001.mp4`.

Direct full attention at 4K may need considerably more GPU memory than
CineScale. Weight sharding across GPUs does not shard the video-token sequence.
