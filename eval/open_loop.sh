#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$root/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$root/.venv/bin/python"
fi
export PYTHONPATH="$root"

# Policy servers on the evaluator host should use a direct WebSocket connection.
proxy_exclusions="${no_proxy-${NO_PROXY-}}"
export no_proxy="${proxy_exclusions:+$proxy_exclusions,}localhost,127.0.0.1,::1"
export NO_PROXY="$no_proxy"
exec "$EMBODIGRADE_PYTHON" -m eval.evaluation.open_loop "$@"
