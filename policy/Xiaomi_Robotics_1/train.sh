#!/usr/bin/env bash
set -euo pipefail

entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$entry_dir/../.." && pwd)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl=$(cd -- "$entry_dir/runtime/XPolicyLab" && pwd)
xr1="$xpl/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"
control_python=$EMBODIGRADE_PYTHON
default_python="$entry_dir/.venv/bin/python"
if [[ ! -x "$default_python" && -x "$xr1/.venv/bin/python" ]]; then
  default_python="$xr1/.venv/bin/python"
fi
native_python=${XIAOMI_PYTHON:-"$default_python"}

# Translate the public validation limit at the boundary with the native trainer.
if [[ -n "${EMBODIGRADE_STOP_AFTER_UPDATES:-}" ]]; then
  if [[ ! "$EMBODIGRADE_STOP_AFTER_UPDATES" =~ ^[1-9][0-9]*$ ]]; then
    echo 'EMBODIGRADE_STOP_AFTER_UPDATES must be a positive integer.' >&2
    exit 2
  fi
  export MIBOT_V12_VALIDATION_STOP_AFTER="$EMBODIGRADE_STOP_AFTER_UPDATES"
fi

cd -- "$repo"
exec "$control_python" -m policy.common.native --recipe "$entry_dir/recipe.json" "$@" \
  --model Xiaomi_Robotics_1 --native-root "$xr1" --native-python "$native_python"
