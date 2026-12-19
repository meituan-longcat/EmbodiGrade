#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$root/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$root/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 Pi_05 "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/Pi_05/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

python="$EMBODIGRADE_PYTHON"
cd "$root"
exec "$python" -m policy.models Pi_05 "$@"
