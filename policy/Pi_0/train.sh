#!/usr/bin/env bash
set -euo pipefail
model=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
python="$EMBODIGRADE_PYTHON"
case "${1:-}" in
    install)
        shift
        exec env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --project "$model" --locked --python 3.11 "$@"
        ;;
    -h|--help) printf 'Usage: %s {install|select|convert|optimize} [options]\n' "$0"; exit 0 ;;
    select) shift; exec "$python" -m policy.common.prepare_data "$@" ;;
    convert|optimize) exec "$python" -m policy.Pi_0.workflow "$@" ;;
    *) printf 'Usage: %s {install|select|convert|optimize} [options]\n' "$0" >&2; exit 2 ;;
esac
