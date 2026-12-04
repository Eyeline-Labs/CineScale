#!/usr/bin/env bash
set -euo pipefail

# Run base Wan2.2 T2V at 720p, 1080p, 1440p, 1800p, and 4K. Every run derives
# its initial latent noise from the same seeded 4K Gaussian field.
# Override any setting by exporting it before running this script.
# Additional generate.py arguments can be placed after the script name.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CKPT_DIR="${CKPT_DIR:-Wan2.2-T2V-A14B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/coupled_resolution_outputs}"
BASE_SEED="${BASE_SEED:-42}"
FRAME_NUM="${FRAME_NUM:-41}"
SAMPLE_STEPS="${SAMPLE_STEPS:-40}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-5}"
NOISE_REFERENCE_SIZE="3840*2160"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
START_RESOLUTION="${START_RESOLUTION:-}"
DECODE_GPU_ID="${DECODE_GPU_ID:-${GPU_IDS%%,*}}"
VAE_DECODE_DTYPE="${VAE_DECODE_DTYPE:-fp32}"
VAE_DECODE_TILE_HEIGHT="${VAE_DECODE_TILE_HEIGHT:-}"
VAE_DECODE_TILE_WIDTH="${VAE_DECODE_TILE_WIDTH:-128}"
EXTRA_ARGS=("$@")

VAE_DECODE_ARGS=(--vae_decode_tile_width "${VAE_DECODE_TILE_WIDTH}")
if [[ -n "${VAE_DECODE_TILE_HEIGHT}" ]]; then
  VAE_DECODE_ARGS+=(--vae_decode_tile_height "${VAE_DECODE_TILE_HEIGHT}")
fi

mkdir -p "${OUTPUT_ROOT}"

RESOLUTIONS=(
  "1280*720"
  "1920*1080"
  "2560*1440"
  "3200*1800"
  "3840*2160"
)

if [[ -n "${START_RESOLUTION}" ]]; then
  normalized_start="${START_RESOLUTION//x/*}"
  start_index=-1
  for index in "${!RESOLUTIONS[@]}"; do
    if [[ "${RESOLUTIONS[index]}" == "${normalized_start}" ]]; then
      start_index="${index}"
      break
    fi
  done
  if (( start_index < 0 )); then
    echo "Invalid START_RESOLUTION: ${START_RESOLUTION}" >&2
    echo "Choose one of: ${RESOLUTIONS[*]}" >&2
    exit 2
  fi
  RESOLUTIONS=("${RESOLUTIONS[@]:start_index}")
fi

for resolution in "${RESOLUTIONS[@]}"; do
  label="${resolution//\*/x}"
  output_file="${OUTPUT_ROOT}/${label}.mp4"
  latent_file="${OUTPUT_ROOT}/${label}.pt"
  if [[ "${SKIP_EXISTING}" == "true" && -s "${output_file}" ]]; then
    echo "Skipping ${label}; output already exists: ${output_file}"
    continue
  fi
  if [[ "${SKIP_EXISTING}" != "true" || ! -s "${latent_file}" ]]; then
    echo "Generating ${label} latent with 4K-coupled Gaussian noise"
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" \
      "${SCRIPT_DIR}/generate.py" \
      --task t2v-A14B \
      --ckpt_dir "${CKPT_DIR}" \
      --size "${resolution}" \
      --noise_reference_size "${NOISE_REFERENCE_SIZE}" \
      --save_file "${output_file}" \
      --save_latent_only \
      --base_seed "${BASE_SEED}" \
      --frame_num "${FRAME_NUM}" \
      --sample_steps "${SAMPLE_STEPS}" \
      --ulysses_size "${NPROC_PER_NODE}" \
      --dit_fsdp \
      --t5_cpu \
      --offload_model false \
      "${EXTRA_ARGS[@]}"
  else
    echo "Reusing existing latent for ${label}: ${latent_file}"
  fi

  echo "Decoding ${label} with spatial VAE tiles"
  CUDA_VISIBLE_DEVICES="${DECODE_GPU_ID}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python "${SCRIPT_DIR}/cinescale.py" \
    --decode_latent "${latent_file}" \
    --decode_latent_key final_latent \
    --ckpt_dir "${CKPT_DIR}" \
    --model_variant t2v-A14B \
    --vae_dtype "${VAE_DECODE_DTYPE}" \
    "${VAE_DECODE_ARGS[@]}"
done
