#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$root/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$root/.venv/bin/python"
fi
python="$EMBODIGRADE_PYTHON"
cd "$root"
case "${1:-}" in
  install)
    shift
    exec env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --project "$root/policy/Pi_05" --locked --python 3.11 "$@"
    ;;
  -h|--help) printf 'Usage: %s {install|select|convert|optimize} [options]\n' "$0"; exit 0 ;;
  select) module=policy.common.prepare_data ;;
  convert) module=policy.Pi_05.convert ;;
  optimize) module=policy.Pi_05.optimize ;;
  *) printf 'Usage: %s {install|select|convert|optimize} [options]\n' "$0" >&2; exit 2 ;;
esac
shift
exec "$python" -m "$module" "$@"
