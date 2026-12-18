#!/usr/bin/env bash
# Install the simulator's engine: sync the checkout's .venv with uv and apply the engine patch.
#
# Purpose:
# - pyproject.toml pins direct dependencies with `==` or, for Git dependencies, a commit.
# - uv.lock is the sole lock file and records the complete resolution, including transitive dependencies.
#
# How it works:
# - From the repository root, run `uv sync --locked --no-install-project` using pyproject.toml and uv.lock.
#   uv syncs the project's dependencies and default dev group into .venv and removes packages
#   outside that resolution. Set UV_PROJECT_ENVIRONMENT to use a track-specific environment.
#   Callers run the project with PYTHONPATH set to the checkout.
# - Apply tools/installation/engine.patch to the environment's site-packages with `patch -p1`.
#   A reverse dry run checks an ordinary repeated install. With --previous-patch, check the
#   transition in isolation, including changes that a rollback removes.
#
# The pinned patch includes Newton and MuJoCo Warp fixes for contacts, flexible
# objects, robot dynamics, CPU staging buffers and scene import. Apply it only
# inside this project's environment. See engine.patch for the exact changes.
#
# Dependencies include uv (on PATH or provided via UV) and patch.
#
# Usage:
#   bash tools/installation/install.sh [--previous-patch /path/to/previous-engine.patch]
#   For an environment carrying the previous patch, stage the transition off-line and update
#   only files that differ between the two fully applied patches.
set -euo pipefail
previous=""
if (( $# )); then
    if [[ $# != 2 || $1 != --previous-patch || ! -f $2 ]]; then
        echo "Usage: $0 [--previous-patch FILE]" >&2
        exit 2
    fi
    previous=$(realpath "$2")
fi
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

"${UV:-uv}" sync --locked --no-install-project

site="$("${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
engine=$(realpath tools/installation/engine.patch)
applied=false
if patch -d "$site" -p1 --reverse --dry-run --force --fuzz=0 --silent < "$engine" > /dev/null; then
    applied=true
    if [[ -z "$previous" ]] || cmp -s "$previous" "$engine"; then
        echo "tools/installation/engine.patch is already applied"
        exit 0
    fi
fi

apply_revision() {
    local directory=$1 old=$2 new=$3
    patch -d "$directory" -p1 --reverse --force --fuzz=0 --no-backup-if-mismatch < "$old" &&
        patch -d "$directory" -p1 --forward --batch --fuzz=0 --no-backup-if-mismatch < "$new"
}

apply="$engine"
if [[ -n "$previous" ]]; then
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    mkdir "$scratch/a" "$scratch/b"
    # Preserve files created or removed by either revision as well as modified files.
    sed -nE 's@^(--- a/|\+\+\+ b/)([^[:space:]]+).*@\2@p' "$previous" "$engine" | sort -u |
        while IFS= read -r path; do
            if [[ -f "$site/$path" ]]; then
                (cd "$site" && cp --parents "$path" "$scratch/a/")
            fi
        done
    cp -a "$scratch/a/." "$scratch/b/"
    if ! apply_revision "$scratch/b" "$previous" "$engine" > "$scratch/transition.log" 2>&1; then
        # A target patch can reverse successfully while a superset is still applied.
        # Check that the installed tree can make the opposite transition as well.
        if [[ "$applied" == true ]]; then
            mkdir "$scratch/check"
            cp -a "$scratch/a/." "$scratch/check/"
            if apply_revision "$scratch/check" "$engine" "$previous" > "$scratch/check.log" 2>&1; then
                echo "tools/installation/engine.patch is already applied"
                exit 0
            fi
            cat "$scratch/check.log" >&2
        fi
        cat "$scratch/transition.log" >&2
        exit 1
    fi
    cat "$scratch/transition.log"
    # Generate a patch relative to site-packages, including creations and deletions.
    (cd "$scratch" && { diff -urN a b || [[ $? == 1 ]]; }) > "$scratch/update.patch"
    apply="$scratch/update.patch"
fi
patch -d "$site" -p1 --forward --batch --fuzz=0 --dry-run < "$apply"
patch -d "$site" -p1 --forward --batch --fuzz=0 --no-backup-if-mismatch < "$apply"
patch -d "$site" -p1 --reverse --dry-run --force --fuzz=0 --silent < "$engine"
