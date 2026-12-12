#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${CKPT_DIR:-${SCRIPT_DIR}}"
PROMPTS_JSON="${PROMPTS_JSON:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/cinescale_outputs}"
BASELINE_ROOT="${BASELINE_ROOT:-${SCRIPT_DIR}/baseline_outputs}"
BASE_SEED="${BASE_SEED:-42}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
START_RESOLUTION="${START_RESOLUTION:-1920*1080}"
GPU_IDS="${GPU_IDS:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PYTHON="${PYTHON:-python}"
TORCHRUN="${TORCHRUN:-torchrun}"
DIRECT_PROMPT=""
HAS_DIRECT_PROMPT=0
EXTRA_ARGS=()

while (( $# )); do
  case "$1" in
    --prompt)
      (( $# >= 2 )) || { echo '--prompt requires text' >&2; exit 2; }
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

IFS=, read -r -a GPU_ID_LIST <<< "${GPU_IDS}"
if (( ${#GPU_ID_LIST[@]} < 1 )) ||
   [[ "${GPU_IDS}" == ,* || "${GPU_IDS}" == *, || "${GPU_IDS}" == *,,* ]]; then
  echo 'Set GPU_IDS to comma-separated GPU IDs, e.g. 0,1.' >&2
  exit 2
fi
NUM_GPUS="${#GPU_ID_LIST[@]}"
LAUNCH=("${PYTHON}")
SHARD_ARGS=()
if (( NPROC_PER_NODE > 1 )); then
  if (( NPROC_PER_NODE != NUM_GPUS )); then
    echo 'For sharded H3, NPROC_PER_NODE must equal the number of GPU_IDS.' >&2
    exit 2
  fi
  if (( 56 % NPROC_PER_NODE != 0 )); then
    echo 'H3 has 56 attention heads; NPROC_PER_NODE must divide 56.' >&2
    exit 2
  fi
  LAUNCH=("${TORCHRUN}" --standalone --nproc_per_node="${NPROC_PER_NODE}")
  SHARD_ARGS=(--shard_weights)
elif (( NUM_GPUS > 2 )); then
  echo 'Use NPROC_PER_NODE equal to the GPU count to shard weights across more than two GPUs.' >&2
  exit 2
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

mkdir -p "${OUTPUT_ROOT}"
"${PYTHON}" - "${PROMPTS_JSON}" "${OUTPUT_ROOT}" "${HAS_DIRECT_PROMPT}" "${DIRECT_PROMPT}" <<'PY'
import json
import sys
from pathlib import Path

source, root = Path(sys.argv[1]), Path(sys.argv[2])
if sys.argv[3] == "1":
    prompts = [sys.argv[4]]
else:
    if not sys.argv[1]:
        raise SystemExit("Set PROMPTS_JSON or pass --prompt 'text'.")
    data = json.loads(source.read_text())
    prompts = data.get("prompts") if isinstance(data, dict) else None
if not isinstance(prompts, list) or not prompts or not all(
    isinstance(prompt, str) and prompt.strip() for prompt in prompts
):
    raise SystemExit("Expected a nonempty prompts list of nonempty strings.")
snapshot = root / "prompts.json"
if snapshot.exists() and json.loads(snapshot.read_text()) != {"prompts": prompts}:
    raise SystemExit("Prompt list changed; use a new OUTPUT_ROOT.")
snapshot.write_text(json.dumps({"prompts": prompts}, indent=2) + "\n")
inputs = root / "prompt_inputs"
inputs.mkdir(exist_ok=True)
for index, prompt in enumerate(prompts, 1):
    (inputs / f"{index:04d}.json").write_text(
        json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n"
    )
PY

shopt -s nullglob
prompt_files=("${OUTPUT_ROOT}"/prompt_inputs/*.json)
"${PYTHON}" - "${BASELINE_ROOT}" "${OUTPUT_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

baseline_root, output_root = map(Path, sys.argv[1:])
baseline_prompts = baseline_root / "prompts.json"
current_prompts = output_root / "prompts.json"
if not baseline_prompts.is_file():
    raise SystemExit(
        f"Missing {baseline_prompts}; run run_baseline_resolutions.sh "
        "with the same prompts first, or set BASELINE_ROOT."
    )
if json.loads(baseline_prompts.read_text()) != json.loads(current_prompts.read_text()):
    raise SystemExit(
        f"Prompt list in {baseline_prompts} does not match {current_prompts}."
    )
PY

for prompt_file in "${prompt_files[@]}"; do
  prompt_id="${prompt_file##*/}"
  prompt_id="${prompt_id%.json}"
  base_video="${BASELINE_ROOT}/1344x768_${prompt_id}.mp4"
  if [[ ! -s "${base_video}" ]]; then
    echo "Missing native H3 baseline video: ${base_video}" >&2
    echo "Run MiniMax-H3/run_baseline_resolutions.sh from 1344*768 first, or set BASELINE_ROOT." >&2
    exit 1
  fi
done

for resolution in "${RESOLUTIONS[@]:start_index}"; do
  label="${resolution//\*/x}"
  for prompt_file in "${prompt_files[@]}"; do
    prompt_id="${prompt_file##*/}"
    prompt_id="${prompt_id%.json}"
    output_file="${OUTPUT_ROOT}/${label}_${prompt_id}.mp4"
    if [[ "${SKIP_EXISTING}" == "true" && -s "${output_file}" ]]; then
      echo "Skipping completed video: ${output_file}"
      continue
    fi
    prompt="$("${PYTHON}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt"])' "${prompt_file}")"
    echo "Generating MiniMax-H3 CineScale ${label}, prompt ${prompt_id}"
    CUDA_VISIBLE_DEVICES="${GPU_IDS}" "${LAUNCH[@]}" "${SCRIPT_DIR}/cinescale.py" \
      --ckpt_dir "${CKPT_DIR}" \
      --prompt "${prompt}" \
      --input_video "${BASELINE_ROOT}/1344x768_${prompt_id}.mp4" \
      --size "${resolution}" \
      --seed "${BASE_SEED}" \
      --num_gpus "${NUM_GPUS}" \
      "${SHARD_ARGS[@]}" \
      --output "${output_file}" \
      "${EXTRA_ARGS[@]}"
    if [[ ! -s "${output_file}" ]]; then
      echo "Generation did not produce ${output_file}" >&2
      exit 1
    fi
  done
done
