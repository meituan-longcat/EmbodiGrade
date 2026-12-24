#!/usr/bin/env bash
set -euo pipefail
model=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 InternVLA_A1_5 "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/InternVLA_A1_5/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

xpl="$model/runtime/XPolicyLab"
native="$xpl/policy/InternVLA_A1_5/internvla_a1_5"
native_python="${INTERNVLA_NATIVE_PYTHON:-$model/.venv/bin/python}"

export LEROBOT_SRC_PATH="$native/src"
export PYTHONPATH="$repo:$native/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$EMBODIGRADE_PYTHON" -m policy.models InternVLA_A1_5 \
    --native-python "$native_python" "$@" \
    --xpl-root "$xpl"
