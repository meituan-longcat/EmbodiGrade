#!/usr/bin/env bash
set -euo pipefail
model_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model_root/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 LingBot_VLA "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/LingBot_VLA/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

python="$EMBODIGRADE_PYTHON"
mode="${1:-}"

case "$mode" in
    open|closed|closed-legacy)
        shift
        native="$model_root/runtime/RobotwinLingBot"
        export PYTHONPATH="$repo:$model_root/runtime:$native${PYTHONPATH:+:$PYTHONPATH}"
        exec "$python" -m XPolicyLab.policy.LingBot_VLA.open_artifacts --mode "$mode" "$@"
        ;;
    *)
        printf 'Usage: %s {open|closed|closed-legacy} --native-python PYTHON --checkpoint PATH --checkpoint-id ID [SERVER OPTIONS]\n' "$0"
        if [[ "$mode" == --help || "$mode" == -h ]]; then exit 0; fi
        exit 2
        ;;
esac
