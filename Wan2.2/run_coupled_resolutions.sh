#!/usr/bin/env bash
set -euo pipefail

# Generate the same prompt at 720p, 1080p, 1440p, 1800p, and 4K. Every run
# derives its initial latent noise from the same seeded 4K Gaussian field.
# Override any setting by exporting it before running this script.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CKPT_DIR="${CKPT_DIR:-Wan2.2-T2V-A14B}"
PROMPTS_JSON="${PROMPTS_JSON:-${SCRIPT_DIR}/prompts.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/coupled_resolution_outputs}"
BASE_SEED="${BASE_SEED:-42}"
FRAME_NUM="${FRAME_NUM:-41}"
SAMPLE_STEPS="${SAMPLE_STEPS:-40}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-5}"
NOISE_REFERENCE_SIZE="3840*2160"

RESOLUTIONS=(
  "1280*720"
  "1920*1080"
  "2560*1440"
  "3200*1800"
  "3840*2160"
)

for resolution in "${RESOLUTIONS[@]}"; do
  label="${resolution//\*/x}"
  echo "Generating ${label} with 4K-coupled Gaussian noise"

  CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
    "${SCRIPT_DIR}/cinescale.py" \
    --prompts_json "${PROMPTS_JSON}" \
    --output_dir "${OUTPUT_ROOT}/${label}" \
    --ckpt_dir "${CKPT_DIR}" \
    --model_variant t2v-A14B \
    --size "${resolution}" \
    --noise_reference_size "${NOISE_REFERENCE_SIZE}" \
    --base_seed "${BASE_SEED}" \
    --frame_num "${FRAME_NUM}" \
    --sample_steps "${SAMPLE_STEPS}" \
    --round_noise_steps "${SAMPLE_STEPS}" \
    --ulysses_size "${NPROC_PER_NODE}" \
    --dit_fsdp \
    --t5_cpu \
    --offload_model true
done
