#!/usr/bin/env bash
set -euo pipefail
model_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model_root/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl="$model_root/runtime/XPolicyLab"
native="$xpl/policy/LingBot_VLA/lingbot_vla"

export PYTHONPATH="$repo:$native:$model_root/runtime/LeRobot${PYTHONPATH:+:$PYTHONPATH}"
exec "$EMBODIGRADE_PYTHON" -m policy.common.native \
    --native-python "$model_root/.venv/bin/python" "$@" --model LingBot_VLA --native-root "$native"
