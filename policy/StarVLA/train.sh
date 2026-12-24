#!/usr/bin/env bash
set -euo pipefail
model_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model_root/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl="$model_root/runtime/XPolicyLab"
native="$xpl/policy/starVLA/source_starvla"

export PYTHONPATH="$repo:$native${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    convert) shift; exec "$EMBODIGRADE_PYTHON" -m policy.StarVLA.prepare "$@" ;;
    optimize) shift ;;
esac
exec "$EMBODIGRADE_PYTHON" -m policy.common.native \
    --native-python "$model_root/.venv/bin/python" "$@" --model StarVLA --native-root "$native"
