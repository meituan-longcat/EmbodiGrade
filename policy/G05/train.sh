#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    cat <<'USAGE'
Usage: policy/G05/train.sh --assets DIR --data DIR --raw DIR --output DIR
       --profile {h20-native16|h800-micro4ga4} [--config-only FILE]
G05_PYTHON defaults to the Python interpreter in policy/G05/.venv.
See policy/G05/README.md for installation and training examples.
USAGE
    exit 0
fi

model=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
launcher="$model/launch.py"
native="$model/runtime/G05"
native_python="${G05_PYTHON:-$model/.venv/bin/python}"
legacy_python="$native/.venv/bin/python"
if [[ -z "${G05_PYTHON:-}" && ! -x "$native_python" && -x "$legacy_python" ]]; then
    native_python="$legacy_python"
fi
if [[ ! -f "$launcher" || ! -f "$native/scripts/finetune.py" ]]; then
    printf 'G05 training files missing from %s. Check your EmbodiGrade checkout.\n' "$model" >&2
    exit 2
fi

exec "$native_python" "$launcher" "$@"
