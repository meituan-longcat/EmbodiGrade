#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    cat <<'USAGE'
Usage: policy/G05/serve.sh --e3 --mode {open|closed} --gpu N [--dry-run]
       policy/G05/serve.sh --mode {open|closed} --checkpoint FILE
       --checkpoint-id ID [--gpu N] [--port N] [--dry-run]
Set G05_PROCESSOR, G05_TOKENIZER and G05_STATISTICS to the matching artifacts.
G05_PYTHON defaults to the Python interpreter in policy/G05/.venv.
See policy/G05/README.md for installation, serving and evaluation examples.
USAGE
    exit 0
fi

model=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi

if [[ "${1:-}" == --e3 ]]; then
    shift
    export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
    exec "$EMBODIGRADE_PYTHON" -m policy.common.e3 G05 "$@"
fi

native="$model/runtime/G05"
native_python="${G05_PYTHON:-$model/.venv/bin/python}"
legacy_python="$native/.venv/bin/python"
if [[ -z "${G05_PYTHON:-}" && ! -x "$native_python" && -x "$legacy_python" ]]; then
    native_python="$legacy_python"
fi
xpl="$model/runtime/XPolicyLab"
if [[ ! -f "$native/scripts/serve_policy.py" || ! -f "$xpl/policy/G05/model.py" ]]; then
    printf 'G05 serving files missing from %s. Check your EmbodiGrade checkout.\n' "$model" >&2
    exit 2
fi

control_python=$EMBODIGRADE_PYTHON
assets=$("$control_python" - "${G05_PROCESSOR:?set G05_PROCESSOR}" \
    "${G05_TOKENIZER:?set G05_TOKENIZER}" "${G05_STATISTICS:?set G05_STATISTICS}" <<'PYTHON'
import json
import sys
from pathlib import Path

processor, tokenizer, statistics = (Path(value).resolve(strict=True) for value in sys.argv[1:])
if not processor.is_dir() or not tokenizer.is_file() or not statistics.is_file():
    raise SystemExit("Expected a processor directory, tokenizer file and statistics file")

overrides = {
    "model.model_arch.hf_processor_path": processor,
    "model.processor.tokenizer_params.pretrained_model_name_or_path": processor,
    "tokenizer.vq_config.ckpt_dir": tokenizer,
    "model.tokenizer.vq_config.ckpt_dir": tokenizer,
    "model.model_arch.AT_CONFIG.ckpt_dir": tokenizer,
    "datastatics_path": statistics,
}
print(json.dumps([f"{key}={json.dumps(str(value))}" for key, value in overrides.items()]))
PYTHON
)

# Keep caller-relative checkpoint, Python and configuration paths intact.
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "$control_python" -P -m policy.models G05 "$@" \
    --xpl-root "$xpl" --native-python "$native_python" \
    --set "g05_root=$native" --set "hydra_overrides=$assets"
