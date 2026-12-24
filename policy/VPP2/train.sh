#!/usr/bin/env bash
# Validate and launch the registry-pinned VPP2 setup from this checkout.
set -euo pipefail

directory="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
repo="$(cd "$directory/../.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
native="$directory/runtime/VPP2"

NATIVE_PYTHON="${NATIVE_PYTHON:-$directory/.venv/bin/python}"
case "${1:-}" in
  convert) shift; exec "$NATIVE_PYTHON" "$directory/prepare.py" "$@" ;;
  optimize) shift ;;
esac

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'USAGE'
Usage: policy/VPP2/train.sh [optimize] [--plan|--execute]
       policy/VPP2/train.sh convert --train-root DIR --manifest SELECTION --output DIR
Defaults: NATIVE_PYTHON=policy/VPP2/.venv/bin/python, SELECTION=work_dirs/selection.json
Required environment: DATASET, RUN_DIR, WAN_ROOT,
  VIDEO_WEIGHTS, ACTION_WEIGHTS, WEIGHTS_ID, TRAIN_GPUS.
For multi-node: TRAIN_NODES, TRAIN_NODE_RANK, TRAIN_MASTER_ADDR, TRAIN_MASTER_PORT.
VPP2_INITIAL_STATE selects a full native resume checkpoint.
VPP2_REAL_INIT selects optional parameter-only ARX X5 initialization weights.
USAGE
  exit 0
fi
mode="${1:---plan}"
if [[ "$mode" != --plan && "$mode" != --execute ]] || (( $# > 1 )); then
  echo 'Select --plan or --execute. Use --help for input paths.' >&2
  exit 2
fi

SELECTION="${SELECTION:-$repo/work_dirs/selection.json}"
: "${DATASET:?set DATASET to the prepared VPP2 EE16 video dataset}"
: "${RUN_DIR:?set RUN_DIR to a new shared run directory}"
: "${WAN_ROOT:?set WAN_ROOT to the Wan2.1 tokenizer and model assets}"
: "${VIDEO_WEIGHTS:?set VIDEO_WEIGHTS to the native video initializer}"
: "${ACTION_WEIGHTS:?set ACTION_WEIGHTS to the native action initializer}"
: "${WEIGHTS_ID:?set WEIGHTS_ID to the immutable initializer pair identity}"
: "${TRAIN_GPUS:?set TRAIN_GPUS to comma-separated visible physical GPU IDs}"
export PYTHON_BIN="$(realpath -s -- "$NATIVE_PYTHON")"
launch_python="$EMBODIGRADE_PYTHON"
[[ "$launch_python" == /* ]] || launch_python="$(realpath -s -- "$launch_python")"
recipe="$directory/recipe.json"
resume_args=()
if [[ -n "${VPP2_INITIAL_STATE:-}" && -n "${VPP2_REAL_INIT:-}" ]]; then
  echo "Select either full resume or ARX weight initialization." >&2
  exit 2
fi
if [[ -n "${VPP2_INITIAL_STATE:-}${VPP2_REAL_INIT:-}" ]]; then
  if [[ -n "${VPP2_REAL_INIT:-}" ]]; then
    state="$(realpath -e -- "$VPP2_REAL_INIT")"
    test -s "$state" && test -f "$state" || { echo "Invalid ARX weight file" >&2; exit 2; }
    key=resume_ckpt
  else
    state="$(realpath -e -- "$VPP2_INITIAL_STATE")"
    test -f "$state/trainer_state.json"
    key=resume
  fi
  continuation="$(mktemp)"
  trap 'rm -f -- "$continuation"' EXIT
  "$launch_python" - "$recipe" "$continuation" "$key" "$SELECTION" <<'PYTHON'
import json
import sys
from pathlib import Path

recipe = json.loads(Path(sys.argv[1]).read_text())
key = sys.argv[3]
if key == "resume_ckpt" and json.loads(Path(sys.argv[4]).read_text())["dataset_version"] != "arx-x5-real":
    raise SystemExit("VPP2_REAL_INIT requires an ARX X5 training selection")
recipe["argv"].append(key + "={initial_state}")
Path(sys.argv[2]).write_text(json.dumps(recipe) + "\n")
PYTHON
  recipe="$continuation"
  resume_args=(--bind "initial_state=$state")
fi
if [[ "$mode" == --execute ]]; then
  "$launch_python" - "$DATASET" <<'PYTHON'
import json
import sys
from pathlib import Path

dataset = Path(sys.argv[1]).resolve(strict=True)
prompts = json.loads((dataset / "prompts.json").read_text())
if not isinstance(prompts, dict) or not prompts:
    raise SystemExit("Expected the converter's nonempty prompts.json")
for path in prompts.values():
    cached = (dataset / path).resolve()
    if not cached.is_relative_to(dataset) or not cached.is_file() or not cached.stat().st_size:
        raise SystemExit(f"Missing prepared VPP2 text cache: {cached}")
PYTHON
fi
args=(--model VPP2 --recipe "$recipe" "${resume_args[@]}"
  --native-root "$native" --native-python "$PYTHON_BIN"
  --weights-id "$WEIGHTS_ID" --manifest "$SELECTION"
  --dataset-receipt "$DATASET/dataset-receipt.json" --run-dir "$RUN_DIR"
  --bind "config=$directory/sim.yaml" --bind "dataset=$DATASET"
  --bind "metadata=$DATASET/train.csv" --bind "normalization=$DATASET/dataset_stats.json"
  --bind "weights=$VIDEO_WEIGHTS" --bind "action_init=$ACTION_WEIGHTS"
  --bind "wan=$WAN_ROOT"
  --bind "accelerate_config=$native/configs/robodojo/accelerate.yaml"
  --gpus "$TRAIN_GPUS" --nodes "${TRAIN_NODES:-1}" --node-rank "${TRAIN_NODE_RANK:-0}"
  --master-port "${TRAIN_MASTER_PORT:-29500}")
if [[ -n "${TRAIN_MASTER_ADDR:-}" ]]; then args+=(--master-addr "$TRAIN_MASTER_ADDR"); fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${continuation:-}" ]]; then
  "$launch_python" -m policy.common.native "$mode" "${args[@]}"
else
  exec "$launch_python" -m policy.common.native "$mode" "${args[@]}"
fi
