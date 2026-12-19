#!/usr/bin/env bash
# Evaluate a policy service on an EmbodiGrade task. See eval/evaluation/eval.py --help.
# Usage: eval/close_loop.sh --task sim --action-space joint [--policy host:port]
set -euo pipefail
SIM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$SIM_ROOT/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$SIM_ROOT/.venv/bin/python"
fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONPATH="$SIM_ROOT"
export JAX_PLATFORMS=cpu
exec "$EMBODIGRADE_PYTHON" -m eval.evaluation.eval "$@"
