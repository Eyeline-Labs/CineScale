#!/usr/bin/env bash
set -euo pipefail

# Run direct Wan2.2 T2V at 720p through 4K. Supports one --prompt or a JSON
# prompt list; each target resolution samples its own Gaussian noise.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${CKPT_DIR:-Wan2.2-T2V-A14B}"
PROMPTS_JSON="${PROMPTS_JSON:-${SCRIPT_DIR}/prompts.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/coupled_resolution_outputs}"
BASE_SEED="${BASE_SEED:-42}"
FRAME_NUM="${FRAME_NUM:-41}"
SAMPLE_STEPS="${SAMPLE_STEPS:-40}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4}"
NPROC_PER_NODE="${NPROC_PER_NODE:-5}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
START_RESOLUTION="${START_RESOLUTION:-}"
START_PROMPT_INDEX="${START_PROMPT_INDEX:-1}"
DECODE_GPU_ID="${DECODE_GPU_ID:-${GPU_IDS%%,*}}"
VAE_DECODE_DTYPE="${VAE_DECODE_DTYPE:-fp32}"
VAE_DECODE_TILE_WIDTH="${VAE_DECODE_TILE_WIDTH:-128}"
PYTHON="${PYTHON:-python}"
DIRECT_PROMPT=""
HAS_DIRECT_PROMPT=0
EXTRA_ARGS=()
while (( $# )); do
  case "$1" in
    --prompt) (( $# >= 2 )) || { echo '--prompt requires text.' >&2; exit 2; }; DIRECT_PROMPT="$2"; HAS_DIRECT_PROMPT=1; shift 2 ;;
    --prompt=*) DIRECT_PROMPT="${1#--prompt=}"; HAS_DIRECT_PROMPT=1; shift ;;
    --start-prompt) (( $# >= 2 )) || { echo '--start-prompt requires a 1-based prompt number.' >&2; exit 2; }; START_PROMPT_INDEX="$2"; shift 2 ;;
    --start-prompt=*) START_PROMPT_INDEX="${1#--start-prompt=}"; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done
[[ "${START_PROMPT_INDEX}" =~ ^[1-9][0-9]*$ ]] || {
  echo 'START_PROMPT_INDEX must be a positive, 1-based prompt number.' >&2
  exit 2
}
VAE_DECODE_ARGS=(--vae_decode_tile_width "${VAE_DECODE_TILE_WIDTH}")

RESOLUTIONS=("1280*720" "1920*1080" "2560*1440" "3200*1800" "3840*2160")
if [[ -n "${START_RESOLUTION}" ]]; then
  normalized_start="${START_RESOLUTION//x/*}"; start_index=-1
  for index in "${!RESOLUTIONS[@]}"; do
    [[ "${RESOLUTIONS[index]}" == "${normalized_start}" ]] && start_index="$index" && break
  done
  (( start_index >= 0 )) || { echo "Invalid START_RESOLUTION: ${START_RESOLUTION}" >&2; exit 2; }
  RESOLUTIONS=("${RESOLUTIONS[@]:start_index}")
fi

mkdir -p "${OUTPUT_ROOT}"
"${PYTHON}" - "${PROMPTS_JSON}" "${OUTPUT_ROOT}" "${HAS_DIRECT_PROMPT}" "${DIRECT_PROMPT}" <<'PY'
import json, sys
from pathlib import Path
source, root = Path(sys.argv[1]), Path(sys.argv[2])
if sys.argv[3] == '1': prompts = [sys.argv[4]]
else:
    data = json.loads(source.read_text(encoding='utf-8'))
    prompts = data.get('prompts') if isinstance(data, dict) else None
if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
    raise SystemExit('Provide a nonempty prompt or PROMPTS_JSON with a nonempty prompts list.')
expected = {'prompts': prompts}; snapshot = root / 'prompts.json'
if snapshot.exists() and json.loads(snapshot.read_text(encoding='utf-8')) != expected:
    raise SystemExit('Prompt list changed; choose a new OUTPUT_ROOT to avoid mixing outputs.')
snapshot.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
inputs = root / 'prompt_inputs'; inputs.mkdir(exist_ok=True)
for index, prompt in enumerate(prompts, 1):
    (inputs / f'{index:04d}.json').write_text(json.dumps({'prompts': [prompt]}) + '\n', encoding='utf-8')
PY

shopt -s nullglob
PROMPT_FILES=("${OUTPUT_ROOT}"/prompt_inputs/*.json)
TOTAL_PROMPT_COUNT="${#PROMPT_FILES[@]}"
if (( START_PROMPT_INDEX > TOTAL_PROMPT_COUNT )); then
  echo "START_PROMPT_INDEX=${START_PROMPT_INDEX} exceeds the ${TOTAL_PROMPT_COUNT} prompts." >&2
  exit 2
fi
PROMPT_FILES=("${PROMPT_FILES[@]:START_PROMPT_INDEX-1}")
for resolution in "${RESOLUTIONS[@]}"; do
  label="${resolution//\*/x}"
  for prompt_file in "${PROMPT_FILES[@]}"; do
    prompt_id="${prompt_file##*/}"; prompt_id="${prompt_id%.json}"
    output_stem="${label}"; (( TOTAL_PROMPT_COUNT > 1 )) && output_stem="${label}_${prompt_id}"
    output_file="${OUTPUT_ROOT}/${output_stem}.mp4"; latent_file="${OUTPUT_ROOT}/${output_stem}.pt"
    if [[ "${SKIP_EXISTING}" == "true" && -s "${output_file}" ]]; then echo "Skipping ${output_stem}"; continue; fi
    if [[ "${SKIP_EXISTING}" != "true" || ! -s "${latent_file}" ]]; then
      echo "Generating ${output_stem} with target-resolution Gaussian noise"
      prompt_text="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["prompts"][0])' "${prompt_file}")"
      CUDA_VISIBLE_DEVICES="${GPU_IDS}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" "${SCRIPT_DIR}/generate.py" \
        --task t2v-A14B --ckpt_dir "${CKPT_DIR}" --size "${resolution}" --save_file "${output_file}" \
        --save_latent_only --prompt "${prompt_text}" --base_seed "${BASE_SEED}" --frame_num "${FRAME_NUM}" \
        --sample_steps "${SAMPLE_STEPS}" --ulysses_size "${NPROC_PER_NODE}" --dit_fsdp --t5_cpu \
        --offload_model false --block_tiled_self_attn true "${EXTRA_ARGS[@]}"
    else echo "Reusing existing latent for ${output_stem}: ${latent_file}"; fi
    [[ -s "${latent_file}" ]] || { echo "Generation did not produce ${latent_file}." >&2; exit 1; }
    echo "Decoding ${output_stem} with spatial VAE tiles"
    CUDA_VISIBLE_DEVICES="${DECODE_GPU_ID}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "${PYTHON}" "${SCRIPT_DIR}/cinescale.py" --decode_latent "${latent_file}" --decode_latent_key final_latent \
      --ckpt_dir "${CKPT_DIR}" --model_variant t2v-A14B --vae_dtype "${VAE_DECODE_DTYPE}" "${VAE_DECODE_ARGS[@]}"
    output_file="${latent_file%.pt}.mp4"; [[ -s "${output_file}" ]] || { echo "Decoding failed: ${output_file}" >&2; exit 1; }
  done
done
