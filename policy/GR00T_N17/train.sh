#!/usr/bin/env bash
set -euo pipefail

entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$entry_dir/../.." && pwd)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl=$(cd -- "$entry_dir/runtime/XPolicyLab" && pwd)
policy="$xpl/policy/GR00T_N17"
native="$policy/gr00t_n17"
control_python=$EMBODIGRADE_PYTHON
default_native_python="$entry_dir/.venv/bin/python"
if [[ ! -x "$default_native_python" ]]; then
    default_native_python="$native/.venv/bin/python"
fi
native_python=${GR00T_PYTHON:-"$default_native_python"}

cd -- "$repo"
exec "$control_python" -m policy.common.native --recipe "$entry_dir/recipe.json" \
  --bind "config=$policy/configs/dual_yam_config.py" "$@" --model GR00T_N17 \
  --native-root "$native" --native-python "$native_python"
