#!/usr/bin/env bash
set -euo pipefail
model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$root/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$root/.venv/bin/python"
fi
python="$EMBODIGRADE_PYTHON"
native="$model/runtime/OpenWAM"
native_python="${OPENWAM_PYTHON:-$model/.venv/bin/python}"
train_script="$model/runtime/XPolicyLab/policy/OpenWAM/sft"
export PYTHONPATH="$root:$model/runtime:$native"
cd "$root"
case "${1:-}" in
  -h|--help) printf 'Usage: %s {convert|prepare-targets|optimize} [options]\n' "$0"; exit 0 ;;
  convert)
    shift
    export OPENWAM_DUAL_YAM_REAL=1 OPENWAM_IDENTITY_MODE=metadata
    export XPOLICYLAB_V12_DATA_REVISION=promptfix_20261101
    exec "$native_python" "$train_script/dual_yam_convert.py" \
      --split train --dataset-contract dual_yam_sim_v1_2 --native-source-root "$native" "$@"
    ;;
  prepare-targets)
    shift
    export OPENWAM_DUAL_YAM_REAL=1 OPENWAM_IDENTITY_MODE=metadata
    export XPOLICYLAB_V12_DATA_REVISION=promptfix_20261101
    exec "$native_python" "$train_script/full_command_targets.py" \
      --native-source-root "$native" --full-command-target dual_yam_full_command_v1 "$@"
    ;;
  optimize)
    shift
    if [[ -z "${OPENWAM_KERNEL_CACHE_ROOT:-}" ]]; then
      OPENWAM_KERNEL_CACHE_ROOT="$(mktemp -d /tmp/embodigrade_openwam_command_XXXXXXXX)"
    fi
    export OPENWAM_KERNEL_CACHE_ROOT
    exec "$python" -m policy.common.native --model OpenWAM --recipe "$model/recipe.json" \
      --native-root "$model/runtime" --native-python "$native_python" \
      --bind "config=$model/config.yaml" \
      --bind "source=$native" "$@"
    ;;
  *)
    printf 'Usage: %s {convert|prepare-targets|optimize} [options]\n' "$0" >&2
    exit 2
    ;;
esac
