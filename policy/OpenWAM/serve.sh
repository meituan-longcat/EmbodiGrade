#!/usr/bin/env bash
set -euo pipefail
model="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$model/../.." && pwd -P)"
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$root/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$root/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 OpenWAM "$@"
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo 'Check bundle on CPU: bash policy/OpenWAM/serve.sh --verify-bundle BUNDLE_DIR'
    echo 'Reference bundle: bash policy/OpenWAM/serve.sh --e3 --mode {open,closed} --gpu N [--dry-run]'
    echo 'Use --e3 --identity to print the model, checkpoint and normalization options.'
fi

python="$EMBODIGRADE_PYTHON"
native_python="${OPENWAM_PYTHON:-$model/.venv/bin/python}"
if [[ "${1:-}" == --verify-bundle ]]; then
    if [[ $# -ne 2 ]]; then
        echo 'Usage: bash policy/OpenWAM/serve.sh --verify-bundle BUNDLE_DIR' >&2
        exit 2
    fi
    export PYTHONPATH="$model/runtime${PYTHONPATH:+:$PYTHONPATH}"
    exec "$native_python" -m XPolicyLab.policy.OpenWAM.portable_promptfix "$2" \
        --source-root "$model/runtime/OpenWAM" --summary
fi
export OPENWAM_IDENTITY_MODE=metadata
cd "$root"
exec "$python" -m policy.models OpenWAM --dedicated-endpoint \
  --xpl-root "$model/runtime/XPolicyLab" --native-python "$native_python" \
  --set "source_root=$model/runtime/OpenWAM" "$@"
