#!/usr/bin/env bash
set -euo pipefail

# Sweep CineScale from 1080p through 4K, generating then decoding each prompt.
# The same seed/base resolution is used for every target resolution. Refinement
# noise is resolution-specific.
# Configure via environment variables; trailing arguments go to cinescale.py.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${CKPT_DIR:-Wan2.2-T2V-A14B}"
MODEL_VARIANT="${MODEL_VARIANT:-t2v-A14B}"
PROMPTS_JSON="${PROMPTS_JSON:-${SCRIPT_DIR}/prompts.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/cinescale_resolution_outputs}"
BASE_SEED="${BASE_SEED:-42}"
FRAME_NUM="${FRAME_NUM:-41}"
SAMPLE_STEPS="${SAMPLE_STEPS:-40}"
ROUND_NOISE_STEPS="${ROUND_NOISE_STEPS:-25}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-5}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
START_RESOLUTION="${START_RESOLUTION:-1920*1080}"
DECODE_GPU_ID="${DECODE_GPU_ID:-${GPU_IDS%%,*}}"
VAE_DECODE_DTYPE="${VAE_DECODE_DTYPE:-fp32}"
VAE_DECODE_TILE_HEIGHT="${VAE_DECODE_TILE_HEIGHT:-}"
VAE_DECODE_TILE_WIDTH="${VAE_DECODE_TILE_WIDTH:-}"
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DIRECT_PROMPT=""
HAS_DIRECT_PROMPT=0
EXTRA_ARGS=()
while (( $# )); do
  case "$1" in
    --prompt)
      if (( $# < 2 )); then
        echo '--prompt requires a quoted text argument.' >&2
        exit 2
      fi
      DIRECT_PROMPT="$2"
      HAS_DIRECT_PROMPT=1
      shift 2
      ;;
    --prompt=*)
      DIRECT_PROMPT="${1#--prompt=}"
      HAS_DIRECT_PROMPT=1
      shift
      ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
VAE_DECODE_ARGS=()
if [[ -n "${VAE_DECODE_TILE_HEIGHT}" ]]; then
  VAE_DECODE_ARGS+=(--vae_decode_tile_height "${VAE_DECODE_TILE_HEIGHT}")
fi
if [[ -n "${VAE_DECODE_TILE_WIDTH}" ]]; then
  VAE_DECODE_ARGS+=(--vae_decode_tile_width "${VAE_DECODE_TILE_WIDTH}")
fi

RESOLUTIONS=("1920*1080" "2560*1440" "3200*1800" "3840*2160")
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
if ! [[ "${SAMPLE_STEPS}" =~ ^[1-9][0-9]*$ && "${ROUND_NOISE_STEPS}" =~ ^[1-9][0-9]*$ ]] ||
   (( ROUND_NOISE_STEPS >= SAMPLE_STEPS )); then
  echo "Require 0 < ROUND_NOISE_STEPS < SAMPLE_STEPS to retain the prompt base." >&2
  exit 2
fi
if ! [[ "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer." >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}"
# Freeze the prompt list for safe resumption; each prompt is a separate job.
"${PYTHON}" - "${PROMPTS_JSON}" "${OUTPUT_ROOT}" "${HAS_DIRECT_PROMPT}" "${DIRECT_PROMPT}" <<'PY'
import json
import sys
from pathlib import Path
source, root = Path(sys.argv[1]), Path(sys.argv[2])
if sys.argv[3] == '1':
    prompts = [sys.argv[4]]
else:
    data = json.loads(source.read_text())
    prompts = data.get('prompts') if isinstance(data, dict) else None
if not isinstance(prompts, list) or not prompts or not all(
        isinstance(p, str) and p.strip() for p in prompts):
    raise SystemExit("Provide nonempty prompt text or a PROMPTS_JSON containing a nonempty list of nonempty prompts.")
snapshot = root / 'prompts.json'
if snapshot.exists() and json.loads(snapshot.read_text()) != {'prompts': prompts}:
    raise SystemExit("Prompt list changed; choose a new OUTPUT_ROOT to avoid reusing unrelated outputs.")
snapshot.write_text(json.dumps({'prompts': prompts}, indent=2) + '\n')
inputs = root / 'prompt_inputs'
inputs.mkdir(exist_ok=True)
for i, prompt in enumerate(prompts, 1):
    (inputs / f'{i:04d}.json').write_text(json.dumps({'prompts': [prompt]}) + '\n')
PY

shopt -s nullglob
prompt_files=("${OUTPUT_ROOT}"/prompt_inputs/*.json)
for resolution in "${RESOLUTIONS[@]}"; do
  label="${resolution//\*/x}"
  for prompt_file in "${prompt_files[@]}"; do
    prompt_id="${prompt_file##*/}"
    prompt_id="${prompt_id%.json}"
    output_stem="${label}"
    if (( ${#prompt_files[@]} > 1 )); then
      output_stem="${label}_${prompt_id}"
    fi
    latent_file="${OUTPUT_ROOT}/${output_stem}.pt"
    output_file="${OUTPUT_ROOT}/${output_stem}.mp4"
    if [[ "${SKIP_EXISTING}" == "true" && -s "${output_file}" ]]; then
      echo "Skipping completed video: ${output_file}"
      continue
    fi
    # CineScale emits prompt-named latents; stage them before renaming.
    output_dir="${OUTPUT_ROOT}/.latent_work/${label}/${prompt_id}"
    if [[ "${SKIP_EXISTING}" != "true" || ! -s "${latent_file}" ]]; then
      mkdir -p "${output_dir}"
      echo "Generating CineScale ${label}, prompt ${prompt_id}"
      LAUNCH=("${PYTHON}")
      DISTRIBUTED_ARGS=()
      if (( NPROC_PER_NODE > 1 )); then
        LAUNCH=("${TORCHRUN}" --standalone --nproc_per_node="${NPROC_PER_NODE}")
        DISTRIBUTED_ARGS=(--dit_fsdp)
      fi
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${LAUNCH[@]}" "${SCRIPT_DIR}/cinescale.py" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        --prompts_json "${prompt_file}" \
        --output_dir "${output_dir}" \
        --ckpt_dir "${CKPT_DIR}" \
        --model_variant "${MODEL_VARIANT}" \
        --size "${resolution}" \
        --base_seed "${BASE_SEED}" \
        --frame_num "${FRAME_NUM}" \
        --sample_steps "${SAMPLE_STEPS}" \
        --round_noise_steps "${ROUND_NOISE_STEPS}" \
        --ulysses_size "${NPROC_PER_NODE}" \
        ${DISTRIBUTED_ARGS[@]+"${DISTRIBUTED_ARGS[@]}"} \
        --t5_cpu --offload_model false
      latents=("${output_dir}"/*.pt)
      if (( ${#latents[@]} != 1 )) || [[ ! -s "${latents[0]}" ]]; then
        echo "Generation did not produce one nonempty latent in ${output_dir}." >&2
        exit 1
      fi
      mv -f -- "${latents[0]}" "${latent_file}"
      # The newly generated latent requires a fresh decode, even if an older
      # MP4 exists when SKIP_EXISTING=false.
    else
      echo "Reusing existing latent: ${latent_file}"
    fi
    echo "Decoding ${label}, prompt ${prompt_id}"
    CUDA_VISIBLE_DEVICES="${DECODE_GPU_ID}" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${PYTHON}" "${SCRIPT_DIR}/cinescale.py" \
      --decode_latent "${latent_file}" \
      --decode_latent_key final_latent \
      --ckpt_dir "${CKPT_DIR}" \
      --model_variant "${MODEL_VARIANT}" \
      --vae_dtype "${VAE_DECODE_DTYPE}" \
      ${VAE_DECODE_ARGS[@]+"${VAE_DECODE_ARGS[@]}"}
    if [[ ! -s "${output_file}" ]]; then
      echo "Decoding did not produce ${output_file}." >&2
      exit 1
    fi
  done
done
