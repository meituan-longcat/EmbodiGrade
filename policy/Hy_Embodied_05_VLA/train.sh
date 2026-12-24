#!/usr/bin/env bash
set -euo pipefail

entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$entry_dir/../.." && pwd)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl=$(cd -- "$entry_dir/runtime/XPolicyLab" && pwd)
native="$xpl/policy/Hy_Embodied_05_VLA/native_hy"
control_python=$EMBODIGRADE_PYTHON
default_native_python="$entry_dir/.venv/bin/python"
if [[ ! -x "$default_native_python" ]]; then
    default_native_python="$native/.venv/bin/python"
fi
native_python=${HY_PYTHON:-"$default_native_python"}
config=${HY_TRAIN_CONFIG:-"$native/hy_vla/config/base.yaml"}

cd -- "$repo"
case "${1:-}" in
    convert) shift; exec "$native_python" "$entry_dir/convert.py" "$@" ;;
    optimize) shift ;;
esac
exec "$control_python" -m policy.common.native --recipe "$entry_dir/recipe.json" \
  --bind "config=$config" "$@" --model Hy_Embodied_05_VLA --native-root "$native" \
  --native-python "$native_python"
