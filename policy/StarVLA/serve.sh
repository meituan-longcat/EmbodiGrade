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
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 StarVLA "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Reference bundle: bash policy/StarVLA/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

if [[ "${1:-}" == sidecar ]]; then
    shift
    if [[ $# -lt 2 || "${1:-}" == --help || "${1:-}" == -h ]]; then
        printf 'Usage: %s sidecar NATIVE_PYTHON CHECKPOINT [--port PORT] [--host HOST]\n' "$0"
        if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then exit 0; fi
        exit 2
    fi
    python=$1
    checkpoint=$2
    shift 2
    if [[ ! -x "$python" || ! -f "$checkpoint" ]]; then
        echo "Provide the native Python executable and an existing StarVLA checkpoint file." >&2
        exit 2
    fi
    native="$model_root/runtime/XPolicyLab/policy/starVLA/source_starvla"

    unset DEBUG
    export PYTHONPATH="$native${PYTHONPATH:+:$PYTHONPATH}"
    exec "$python" -B -m deployment.model_server.server_policy \
        --use_bf16 "$@" --ckpt_path "$(realpath -s -- "$checkpoint")"
fi
xpl="$model_root/runtime/XPolicyLab"

export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "$EMBODIGRADE_PYTHON" -m policy.models StarVLA \
    "$@" --xpl-root "$xpl"
