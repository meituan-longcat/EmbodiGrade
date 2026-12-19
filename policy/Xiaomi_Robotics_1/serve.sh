#!/usr/bin/env bash
set -euo pipefail

entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$entry_dir/../.." && pwd)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 Xiaomi_Robotics_1 "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/Xiaomi_Robotics_1/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

xpl=$(cd -- "$entry_dir/runtime/XPolicyLab" && pwd)
xr1="$xpl/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"
control_python=$EMBODIGRADE_PYTHON
default_python="$entry_dir/.venv/bin/python"
if [[ ! -x "$default_python" && -x "$xr1/.venv/bin/python" ]]; then
  default_python="$xr1/.venv/bin/python"
fi
native_python=${XIAOMI_PYTHON:-"$default_python"}

cd -- "$repo"
exec "$control_python" -m policy.models Xiaomi_Robotics_1 "$@" \
  --xpl-root "$xpl" --native-python "$native_python"
