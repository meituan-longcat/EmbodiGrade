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
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 Pi_0 "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/Pi_0/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

xpl="$model/runtime/XPolicyLab"
native_python="${PI0_NATIVE_PYTHON:-$model/.venv/bin/python}"
legacy_python="$xpl/policy/Pi_0/openpi/.venv/bin/python"
if [[ -z "${PI0_NATIVE_PYTHON:-}" && ! -x "$native_python" && -x "$legacy_python" ]]; then
    native_python="$legacy_python"
fi
export PYTHONPATH="$repo:$xpl/policy/Pi_0/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$EMBODIGRADE_PYTHON" -m policy.models Pi_0 \
    --native-python "$native_python" "$@" \
    --xpl-root "$xpl"
