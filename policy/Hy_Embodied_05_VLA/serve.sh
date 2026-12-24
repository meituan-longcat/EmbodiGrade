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
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 Hy_Embodied_05_VLA "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/Hy_Embodied_05_VLA/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

xpl=$(cd -- "$entry_dir/runtime/XPolicyLab" && pwd)
native="$xpl/policy/Hy_Embodied_05_VLA/native_hy"
control_python=$EMBODIGRADE_PYTHON
default_native_python="$entry_dir/.venv/bin/python"
if [[ ! -x "$default_native_python" ]]; then
    default_native_python="$native/.venv/bin/python"
fi
native_python=${HY_PYTHON:-"$default_native_python"}

cd -- "$repo"
exec "$control_python" -m policy.models Hy_Embodied_05_VLA "$@" \
  --xpl-root "$xpl" --native-python "$native_python" --set "hy_root=$native"
