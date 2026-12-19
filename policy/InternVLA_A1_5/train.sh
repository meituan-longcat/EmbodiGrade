#!/usr/bin/env bash
set -euo pipefail
model=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(cd -- "$model/../.." && pwd -P)
if [[ -z "${EMBODIGRADE_PYTHON:-}" ]]; then
    EMBODIGRADE_PYTHON="$repo/.venv-few-shot/bin/python"
    [[ -x "$EMBODIGRADE_PYTHON" ]] || EMBODIGRADE_PYTHON="$repo/.venv/bin/python"
fi
xpl="$model/runtime/XPolicyLab"
native="$xpl/policy/InternVLA_A1_5/internvla_a1_5"
if [[ "${1:-}" == install ]]; then
    python="$model/.venv/bin/python"
    env -u UV_DEFAULT_INDEX -u UV_INDEX_URL UV_PROJECT_ENVIRONMENT="$model/.venv" uv sync --locked --project "$model" --python 3.11

    "$python" - "$native" <<'PY'
from pathlib import Path
from shutil import copytree
import sys

import transformers

package = Path(transformers.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("Transformers must belong to the isolated InternVLA environment")
policies = Path(sys.argv[1]) / "src/lerobot/policies"
for family in ("pi0", "pi05", "internvla_a1_5"):
    overlay = policies / family / "transformers_replace/models"
    copytree(overlay, package / "models", dirs_exist_ok=True)
PY
    exit 0
fi
native_python="${INTERNVLA_NATIVE_PYTHON:-$model/.venv/bin/python}"

# The launcher imports the repository's policy package from its working
# directory. The native training process needs XPolicyLab's policy package.
cd -- "$repo"
export PYTHONPATH="$native/src:$xpl:$repo${PYTHONPATH:+:$PYTHONPATH}"
unset INTERNVLA_CONFIG_PREFLIGHT_PATH INTERNVLA_LOCAL_FIXED_BATCH
unset INTERNVLA_RESUME_CONFIG_PATH INTERNVLA_RESUME_FROM_STEP INTERNVLA_V12_MEMORY_PROFILE
if [[ -n "${INTERNVLA_CUDA_HOME:-}" ]]; then
    export CUDA_HOME="$INTERNVLA_CUDA_HOME"
fi
if [[ -n "${INTERNVLA_FFMPEG_ROOT:-}" ]]; then
    export PATH="$INTERNVLA_FFMPEG_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$INTERNVLA_FFMPEG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
python="$EMBODIGRADE_PYTHON"
case "${1:-}" in
    select) shift; exec "$python" -m policy.common.prepare_data "$@" ;;
    convert)
        shift
        exec "$python" -m policy.InternVLA_A1_5.prepare --native-python "$native_python" "$@"
        ;;
esac
exec "$python" -m policy.common.native \
    --native-python "$native_python" "$@" --model InternVLA_A1_5 \
    --native-root "$native" \
    --recipe "$model/recipe.json" --bind "config=$model/benchmark.json"
