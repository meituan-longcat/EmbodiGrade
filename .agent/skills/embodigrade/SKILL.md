---
name: embodigrade
description: Work on EmbodiGrade. Identify the correct track and checkout, prepare data and runtimes, run Zero-Shot benchmarks, train Few-Shot policies, and run, resume, or compare open-loop and closed-loop evaluations.
---

# EmbodiGrade agent runbook

## 1. Choose a workflow and check the branch

| User request | Track | Sections to use |
| --- | --- | --- |
| Evaluate a model, SDK agent, or policy on Basic Skills 60 or Real TableTop manipulation 50 | Zero-Shot on `master`, using Newton | Zero-Shot evaluation |
| Select demonstrations or fine-tune a policy | Few-Shot on `few-shot` | Few-Shot SFT |
| Evaluate a trained policy against expert actions or in simulation | Few-Shot on `few-shot` | Few-Shot evaluation |
| Inspect, compare, or resume an existing run | Use the run's own track and revision | The matching workflow and its result checks |

Use the inputs, resources, and scope the user supplied. For an existing run, start with its output and saved manifest. For a new run, resolve the suite or data split, policy or model, GPU allocation when required, seed and output path. Use a separate, unused output path for a setup check. Use the separate `.venv-zeroshot` and `.venv-few-shot` environments when switching branches in a shared checkout.

Set `TRACK` from the request. Run this block inside the candidate checkout before a workflow command.

```bash
TRACK=zero-shot  # Set to few-shot for Few-Shot training or evaluation.
bash -s -- "$TRACK" <<'CHECK_TRACK'
set -euo pipefail
track=$1
root=$(git rev-parse --show-toplevel)
cd "$root"
branch=$(git branch --show-current)
case "$track" in
  zero-shot)
    expected=master
    required=(tools/eval/__main__.py tools/eval/cli.py sim bench/core/task.py bench/core/behavior.sha256)
    other=eva_sim
    ;;
  few-shot)
    expected=few-shot
    required=(eval/open_loop.sh eval/close_loop.sh policy/configs/sim_sft_models.json policy/uv.lock configs/eval/sim.yaml.gz eva_sim)
    other=tools/eval/cli.py
    ;;
  *) printf 'Unknown track: %s\n' "$track" >&2; exit 2 ;;
esac
if [[ ( "$branch" == master || "$branch" == few-shot ) && "$branch" != "$expected" ]] ||
   git cat-file -e "HEAD:$other" 2>/dev/null; then
  printf 'Use a %s worktree for %s. Current branch: %s\n' "$expected" "$track" "${branch:-detached HEAD}" >&2
  exit 1
fi
for path in "${required[@]}"; do
  if [[ ! -e "$path" ]] || ! git cat-file -e "HEAD:$path" 2>/dev/null; then
    printf 'Wrong worktree for %s: missing %s. Check the %s revision.\n' "$track" "$path" "$expected" >&2
    exit 1
  fi
done
printf '%s | %s | %s | %s\n' "$track" "${branch:-detached HEAD}" "$(git rev-parse --short HEAD)" "$root"
CHECK_TRACK
```

If the checkout is on the other branch, check `git status --short` and preserve local changes before switching. Use the requested track in a separate worktree when a switch would overwrite work. Fetch its published ref explicitly if needed for a single-branch clone.

```bash
case "$TRACK" in
  zero-shot) TARGET=master ;;
  few-shot) TARGET=few-shot ;;
  *) printf 'Unknown track: %s\n' "$TRACK" >&2; exit 2 ;;
esac
if git show-ref --verify --quiet "refs/heads/$TARGET"; then
  git switch "$TARGET"
else
  REF="refs/remotes/origin/$TARGET"
  git fetch origin "refs/heads/$TARGET:$REF"
  git switch --track "$REF"
fi
```

Rerun the track check from the checkout root. Check the resource paths in the selected checkout and activate the environment for that branch.

## 2. Locate code and inputs before making a change

- **Zero-Shot.** `tools/eval/__main__.py` exposes the CLI, `tools/eval/run/` schedules and scores episodes, `tools/agent/` routes agent and provider requests, `bench/suites/` holds the installed task packages, and `sim/` owns the Newton runtime. Change a provider route in its local provider config or agent integration. Change a task in its authored package and verify it still loads with the public suite command.
- **Few-Shot.** `policy/` owns selection, native conversion and launch. `eval/evaluation/` owns the evaluators. `eva_sim/` owns the simulator and policy transport. Start model-specific work with `policy/configs/sim_sft_models.json` and `policy/configs/models.json`. Check the model's training and serving revisions separately, and exercise the corresponding launcher with a plan preview.
- **External inputs.** Check for installed resources first. The [Hugging Face dataset](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade) provides Zero-Shot suites, Few-Shot recordings and simulation assets. Download only the required packages outside the checkout and follow the branch guide to install them without overwriting documentation. Obtain model weights separately or use a trained export. Never assume a reference E3 checkpoint is available. Read `bench/suites/README.md` on `master` or `datasets/README.md` on `few-shot` for the release layout. Preserve release licenses and checkpoint manifests. Keep downloaded contents, credentials, checkpoints and generated logs out of Git.

## Zero-Shot evaluation

Use the `master` workflow and run these Bash blocks from the checkout root after the track check. Start at **Inspect and resume** for an existing run. For a new run, resolve the requested suite, tested model or WebSocket endpoint, harness if applicable, assigned GPUs, seed, and scope. An installation check uses one task on one assigned GPU. The full suite uses the same workflow with all task indices selected.

### Set up Newton and load the task catalog

Use Linux x86-64, Python 3.12, `uv`, `patch`, and a compatible NVIDIA driver for simulation. The installer syncs the lockfile and applies the Newton engine patch.

Install the trusted task release directly in `bench/suites/`. Both suite directories must sit immediately under it. Each of the 110 packages contains its scene, robot and object assets. Keep `LICENSE`, `DATA_LICENSE.md` and `LICENSES/` with the suites. The simulator checks embedded behavior scripts against `bench/core/behavior.sha256`. If a check fails, restore matching code and release revisions without changing the reviewed hashes.

```bash
UV_PROJECT_ENVIRONMENT=.venv-zeroshot bash tools/installation/install.sh  # Run on a fresh checkout.
PY=.venv-zeroshot/bin/python
"$PY" -m tools.eval --help
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

Use `SUITE=basic_skills_60` for Basic Skills 60 or `SUITE=real_tabletop_manipulation_50` for Real TableTop manipulation 50. Discovery loads the task’s `tests/rubrics.py` as Python code. Only use trusted bundles. The catalog check loads local task packages and rubrics without starting simulation. Expect 60 or 50 items for a complete suite. Use its zero-based indices for `TASK_ITEMS`. Zero-Shot IDs start at `01` in each suite. The following example selects `60_unscrew_cup_lid` at index 59. Report results by suite and `task_item_id`. For a full suite set `TASK_ITEMS=all`; for a subset use a list such as `0-4,12`. `GPU_IDS` is a comma-separated list of physical indices, and `WORKERS` is concurrency across those GPUs. An explicit model request rate belongs in the provider or proxy configuration.

```bash
SUITE=basic_skills_60
"$PY" -m tools.eval tasks --task "$SUITE" --split eval | "$PY" -c '
import json
import sys
for item in json.load(sys.stdin)["items"]:
    print(item["task_item_index"], item["task_item_id"])
'
TASK_ITEMS=59
GPU_IDS=0
WORKERS=1
SEED=0
OUTPUT="logs/eval/$SUITE/my-run"
selection=()
if [[ "$TASK_ITEMS" != all ]]; then selection=(--task-items "$TASK_ITEMS"); fi
launch=(--task "$SUITE" --split eval "${selection[@]}" --gpus "$GPU_IDS"
        --parallel "$WORKERS" --simulation-seed "$SEED" --output "$OUTPUT")
```

Choose one launch mode below. A fresh run needs an unused `OUTPUT`. Retain the actual command and outputs to resume. If a required asset bundle, credential route, policy service, or reference is unavailable, report which input is missing and what setup checks succeeded.

### WebSocket policy

Set `POLICY` to the running policy service implementing `sim.tools/1`. Supply one URL for all workers or one URL per listed GPU in order. Set a stable `--policy-id` in the initial run if the same policy may change URLs before resume.

```bash
POLICY=ws://127.0.0.1:8000
run=("$PY" -m tools.eval run --policy "$POLICY" "${launch[@]}")
"${run[@]}"
```

### SDK agent

Choose `HARNESS=codex`, `claudecode`, `dsh`, or `antigravity`. Pass `--source "$HARNESS_ROOT"` to `prepare-harness` if the pinned CLI is already staged in that runtime root. SDK mode uses Linux namespaces to launch the episode sandbox. Use the matching `MODEL` key in the `models` map of `tools/agent/api/$PROVIDER.json`. The provider name is the filename stem. For a new route, copy `tools/agent/api/provider.example.json` to `tools/agent/api/$PROVIDER.json` with `install -m 600`. Fill in the real endpoint, authentication, and model entry before running. Keep the regular file owned by the evaluator with mode `600`. Protocol keys are `responses` for Codex, `anthropic` for Claude Code, `chat` for DSH, and `gemini` when configured or `chat` for Antigravity.

```bash
HARNESS=codex
PROVIDER=example
MODEL=your-model-id
harness_source=()
if [[ -n "${HARNESS_ROOT:-}" ]]; then harness_source=(--source "$HARNESS_ROOT"); fi
"$PY" -m tools.eval prepare-harness "$HARNESS" "${harness_source[@]}"
agent=(--harness "$HARNESS" --provider "$PROVIDER" --model "$MODEL")
if [[ -n "${EFFORT:-}" ]]; then agent+=(--effort "$EFFORT"); fi
if [[ "${CHECK_PROVIDER:-0}" == 1 ]]; then
  "$PY" -m tools.eval run "${agent[@]}" --check-provider --output logs/provider-probes
else
  run=("$PY" -m tools.eval run "${agent[@]}" "${launch[@]}" --no-auto-agent-review)
  "${run[@]}"
fi
```

Set `CHECK_PROVIDER=1` only for a requested single-turn live probe. Set `EFFORT` to the requested effort or leave it unset to use the provider default. Use the recorded `agent` settings in `run.json` to verify the effective harness and effort. The Claude Code harness records its requested context in `agent.settings.harness.context_window_tokens`. Confirm actual route support separately. Automatic review is off. When the user requests a second model review and authorizes sending prompts, images and trajectory excerpts to that provider, replace `--no-auto-agent-review` with `--auto-agent-review --review-provider "$REVIEW_PROVIDER" --review-model "$REVIEW_MODEL"`. It needs a multimodal streaming Chat route. Report `review_status.json` and review costs separately from the benchmark status. Unknown cost is not zero.

### Replay one reference

Choose an exact task package and its matching external reference trajectory. Replay isolates simulator setup and scoring from the SDK and provider. For a JSON reference, omitting the simulation seed lets the evaluator use the reference's recorded binding.

```bash
TASK_TOML=bench/suites/basic_skills_60/30_close_dish_cabinet_door/task.toml
REFERENCE=/path/to/matching-trajectory.json
OUTPUT=logs/eval/basic_skills_60/replay-smoke
run=("$PY" -m tools.eval run --harness replay --task "$TASK_TOML" --replay-commands "$REFERENCE"
     --gpus "$GPU_IDS" --parallel 1 --output "$OUTPUT")
"${run[@]}"
```

### Inspect and resume

Set `OUTPUT` to the existing run directory when opening a new shell.

```bash
PY=.venv-zeroshot/bin/python
"$PY" -m tools.eval status "$OUTPUT"
```

Read `run.json` for the run ID, selected trials, seed, and policy or agent settings, `progress.json` for phase and worker activity, and `summary.json` for planned, recorded, scored, successes, and error counts. In `meta/episode.jsonl`, use the latest row per `episode_index`. A reward-valid row contributes its normalized score, and `success: false` on a valid row is a scored model failure. Invalid rows are recorded and unscored. Missing rows are pending. Read `error_type` and follow `attempt_paths` for the exact worker, recording, or provider failure. This checkout treats `provider_content_filter` as unscored. Report the run ID and paths with coverage and errors.

Resume with the original command and output, preserving the suite, split, task and trial selection, seed, robot tools, render profile, and tested identity. Compare `skipped`, task configuration and rubric digests, scoring source, provider, model, effective effort, CLI and replay SHA-256 if applicable. Use a fresh output if these differ or a legacy run lacks the fields. Ordinary resume retains recorded invalid rows. For a requested retry of recorded errors, append `--filter-error-type ERROR` once for each requested error class. Use the original `run` array or reconstruct it from the saved launch.

```bash
# Choose one of these commands.
"${run[@]}" --resume
# Targeted alternative, after availability recovers and these retries are requested.
"${run[@]}" --resume --filter-error-type api_rate_limit --filter-error-type worker_timeout
```

For an interrupted Zero-Shot episode, preserve the entire private output directory. Check `attempts/episode_*/recording_*/checkpoints/latest.json` in the latest attempt. Supported scenes save the last two snapshots after accepted commands that advance the simulation. Use the same CLI environment for Codex or Claude Code session recovery. Check for a `resume` event, restored frame, counters and budget. Report any restart at frame zero. Replay, unsupported scenes and missing or incompatible snapshots require a restart. Never combine scores from different release predicates or rubric revisions.

For evaluator code changes, load both suite catalogs and check the affected task by its index. A prepared one-task reference replay checks the GPU, simulation and recording path. Verify its scored episode and saved recording before reporting an end-to-end smoke.

## Few-Shot SFT

Use the `few-shot` checkout for data preparation and training. Set `MODEL`, `RUN_DIR` and the GPU list from the request. The repository's Python 3.12.12 interpreter runs the commands below. For a fresh CPU tools setup with Python 3.12.12 installed, run `python3.12 -m venv .venv-few-shot` and `.venv-few-shot/bin/python -m pip install -r requirements.txt`. The shared lock is `policy/uv.lock`. Install the selected model's separate `policy/<model>/uv.lock` using its README, then use that package's `train.sh` and `serve.sh`. Start with that model’s README for its environment, source identity and weights. The historical registry also has profiles that need their archived runtime inputs.

### Preflight and select demonstrations

Choose the robot before conversion. For ARX X5 training, set `TRAIN_ROOT=datasets/real/train`, `EVAL_ROOT=datasets/real/eval`, `SHOTS=5` and `SELECTION=work_dirs/arx-x5/selection.json`. Use a fresh run directory. Keep all four evaluation categories under that root for the leakage check. Expect 210 training episodes, 42 tasks and 77,231 frames. For evaluation only, choose one held-out category. The defaults below select Dual-YAM simulation.

```bash
PY=.venv-few-shot/bin/python
TRAIN_ROOT=${TRAIN_ROOT:-datasets/sim/train}
EVAL_ROOT=${EVAL_ROOT:-datasets/sim/eval}
SHOTS=${SHOTS:-10}
SAMPLING_SEED=${SAMPLING_SEED:-0}
SELECTION=${SELECTION:-work_dirs/selection.json}
SELECTION_CONFIG=${SELECTION_CONFIG:-policy/configs/dual_yam_selection.toml}
SFT_CONFIG=${SFT_CONFIG:-policy/Pi_05/config.toml}
"$PY" -m policy.common.native --model "$MODEL" --describe
```

Extract the recording release directly in `datasets/` with its `LICENSE`, `DATA_LICENSE.md` and `LICENSES/`. To use an existing copy, set `TRAIN_ROOT` and `EVAL_ROOT` to the full split paths. Use complete 30 FPS LeRobot v2.1 exports. Check that the roots differ and each recording directory has `meta/info.json`, `meta/episodes.jsonl`, `meta/tasks.jsonl`, the 14D joint state/action Parquet data and high, left-wrist and right-wrist videos. Keep original metadata and directory layout. The selector checks source IDs and canonical joint trajectory hashes across both complete exports before sampling. Fix leakage or insufficient demonstrations at the source. For reindexed exports with a lineage manifest, provide both JSONL files, covering every prepared episode with `episode_index` and an original `source_id` from the same namespace. An optional canonical `task_id` shares a quota across prompt variants.

```bash
lineage_args=()
if [[ -n ${TRAIN_LINEAGE:-} || -n ${EVAL_LINEAGE:-} ]]; then
  lineage_args=(--train-lineage "${TRAIN_LINEAGE:?set paired lineage files}"
                --eval-lineage "${EVAL_LINEAGE:?set paired lineage files}")
fi
"$PY" -m policy.common.prepare_data --config "$SELECTION_CONFIG" \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" "${lineage_args[@]}" \
  --shots "$SHOTS" --sampling-seed "$SAMPLING_SEED" --output "$SELECTION"
```

Review `selected_tasks`, `selected_episodes`, `selected_frames`, `shots_per_task` and the manifest hash. The Dual-YAM K=10 selection has 950 training episodes across 95 tasks. Sampling seed, optimizer seed in the training config, policy action horizon and evaluator request intervals are separate inputs.

### Pi05 conversion and optimizer

For `Pi_05`, run `bash policy/Pi_05/train.sh install` to install its locked runtime. The train entry uses the bundled XPolicyLab, OpenPI and LeRobot source. Verify the selected videos and `meta/episodes_stats.jsonl`. Use a run directory without existing `dataset/` or `normalization/` outputs and with space for the native conversion.

```bash
bash policy/Pi_05/train.sh convert --config "$SFT_CONFIG" --train-root "$TRAIN_ROOT" \
  --manifest "$SELECTION" --run-dir "$RUN_DIR"
```

The converter checks original episode IDs and prompts and computes normalization on all selected training frames, including the final partial batch. Verify `conversion.json`, `dataset/meta/source_episodes.jsonl`, `normalization/dual_yam/normalization_manifest.json` and `normalization/dual_yam/norm_stats.json` in the run directory.

Set `OPENPI_ASSETS` to the cache root with `big_vision/paligemma_tokenizer.model`, `INITIAL_WEIGHTS` to the actual initial parameters, `INITIAL_WEIGHTS_ID` to their immutable artifact ID or digest, and `TRAIN_GPUS` to comma-separated physical GPU IDs. Pass the same `SFT_CONFIG` through selection, conversion and training.

```bash
pi05_train=(bash policy/Pi_05/train.sh optimize --config "$SFT_CONFIG" --manifest "$SELECTION"
  --run-dir "$RUN_DIR"
  --openpi-assets "$OPENPI_ASSETS" --initial-weights "$INITIAL_WEIGHTS"
  --initial-weights-id "$INITIAL_WEIGHTS_ID" --gpus "$TRAIN_GPUS")
"${pi05_train[@]}" --plan
```

Check the plan's selection, native revision, normalization hash, weights identity, seed, GPUs and update budget. The default Pi05 config uses eight GPUs, global batch 256 and 24,510 optimizer updates. A smaller validation uses its own config and run directory. Match GPU count to data-parallel replicas × FSDP devices, and global batch to micro batch × replicas × accumulation. This Pi05 profile uses accumulation 1.

- **New run.** After preflight, run `"${pi05_train[@]}"` for requested optimization.
- **One-update smoke.** Preview with `"${pi05_train[@]}" --stop-after-updates 1 --plan`, then run `"${pi05_train[@]}" --stop-after-updates 1`. Use the intended optimizer schedule and a separate run directory.
- **Resume.** Require `exact_resume_sampler` in `training_plan.json`, the matching `training_config.json` and restorable checkpoint. Start a new run for an older plan. Reuse the original run directory, selection, normalization, config, devices, weights and smoke limit if one was set. Recreate the same command and run `"${pi05_train[@]}" --resume`.
- **Verify.** Check the native process exit status and a numeric directory under `checkpoints/` containing `params/`. An optimizer smoke writes `training_validation_<step>.json` with `is_final: false`. A complete configured run writes `training_complete.json` and saves the final configured step.

### Other registered native trainers

Use `--describe` for the training entry point, data format, action representation, world size and `launch_route`. Add `--native-details` to inspect the original configuration names, hashes and source provenance. Use its native converter and calculate statistics from the selected training data. Preserve native action coordinates and gripper representation. The actual conversion pipeline must provide a receipt with `schema: embodigrade-native-training-data/1`, exact `model`, immutable `dataset_id`, `dataset_path` relative to the receipt, `selection_sha256`, `episodes` and `frames` measured from the source selection.

Use `policy/<model>/train.sh` and its model README. The model environment resolves the local packages under `runtime/`. Source revisions are recorded under `sources` in `policy/configs/models.json`. Give the bundled launchers their data and initial weights. The launcher derives the training revision. External training code needs an explicit matching runtime ID.

- **G05** verifies the full 950-episode release with the original base snapshot. In the G05 environment, run `policy/G05/.venv/bin/python policy/G05/prepare.py --train-root "$TRAIN_ROOT" --assets "$G05_SNAPSHOT" --output "$PREPARED"`. Follow the G05 guide to check the resulting raw, converted and initializer inputs with `--config-only` before launching.
- **StarVLA** uses `"$PY" -m policy.StarVLA.prepare --train-root "$TRAIN_ROOT" --manifest "$SELECTION" --output "$PREPARED"` and `policy/StarVLA/train.yaml`. Provide local Qwen3-VL base weights.
- **LingBot RGB** needs the train-closed extra for conversion and training, and a separate open-loop environment for the reference service. For both LingBot and StarVLA add `--copy-videos` to create independent exports.
- **VPP2** requires the selected EE16 source, Wan model assets, video and action initializers and a text cache. Check the model guide for the matching continuation state. Verify that prompts, lengths and trajectory digests match the selection.
- **Pi0, GR00T, Hy, InternVLA, OpenWAM and Xiaomi** have native preparation and launch instructions in their individual model directories. Follow the registered action representation and optimizer schedule. External base weights, tokenizers and any auxiliary models are separate inputs.

For example, set `BASE_WEIGHTS`, `INITIAL_WEIGHTS_ID` and `TOKENIZER` for LingBot as described in its model README. Use an empty preparation directory outside the training run directory.

```bash
LING=policy/LingBot_VLA
"$LING/.venv/bin/python" -m policy.LingBot_VLA.prepare \
  --train-root "$TRAIN_ROOT" --manifest "$SELECTION" --output "$PREPARED"
native_train=(bash "$LING/train.sh"
  --manifest "$SELECTION" --dataset-receipt "$PREPARED/native_dataset.json"
  --weights-id "$INITIAL_WEIGHTS_ID"
  --bind "config=$LING/rgb-train.yaml" --bind "dataset=$PREPARED/dataset"
  --bind "weights=$BASE_WEIGHTS" --bind "tokenizer=$TOKENIZER"
  --bind "robot_config=$LING/runtime/RobotwinLingBot/configs/robot_configs"
  --bind "normalization=$PREPARED/train_norm_stats.json"
  --gpus "$TRAIN_GPUS" --run-dir "$RUN_DIR")
"${native_train[@]}" --plan
```

Match the registered world size. For a multi-node run, plan each rank with the shared run directory and `--nodes`, `--node-rank`, `--master-addr` and `--master-port`. Check the expanded command, bindings, data receipt and rank placements, then run `"${native_train[@]}" --execute` with the planned rank flags for the requested launch. Resume with `--execute --resume` only when the recipe has native `resume_argv` and the saved per-rank plan matches. The `.launch/run.json` and rank receipts identify the launch. Verify native trainer output under `$RUN_DIR/output`, the process exit status and actual checkpoint metadata before reporting a trained checkpoint.

### Hand off the trained policy

Report the selection hash and counts, runtime and weights IDs, actual saved step, checkpoint path, action representation, and training-only statistics. Distinguish a launch plan, an optimizer update, and a restored update. To verify a training run end to end, deploy the new checkpoint and its statistics, then score a held-out recording from the same robot. Report any evaluation with an older checkpoint separately. Keep OpenPI's exact step with `params/` and matching `assets/dual_yam/norm_stats.json` together in the serving export. Use the model's compatible serving runtime and an immutable checkpoint ID for the open- or closed-loop commands below. Keep held-out evaluation outputs separate from training and setup checks. Use the recorded E3 artifact for the historical three-seed closed-loop comparison. Keep its normalization and deployment files with the exact step. Resolve base weights separately for a new SFT run.

## Few-Shot evaluation

Work from the checked Few-Shot root. Open loop replays held-out observations and can run its evaluator on CPU. Closed loop runs live PhysX on an assigned NVIDIA RTX GPU with a compatible driver. The policy server has its own environment and compute allocation. Both evaluator wrappers use the worktree's `.venv-few-shot/bin/python` on Linux x86-64.

### Install and check the inputs

For a fresh open-loop-only environment, use Python 3.12.12 and install the lightweight dependencies. Point `EVAL_ROOT` to the authorized held-out Dual-YAM LeRobot v2.1 export, usually `datasets/sim/eval`. Preserve its `meta/info.json` and `meta/episodes.jsonl` plus the referenced Parquet and synchronized camera files.

```bash
EVAL_ROOT=${EVAL_ROOT:-datasets/sim/eval}
python3.12 -m venv .venv-few-shot
.venv-few-shot/bin/python -m pip install -r requirements.txt
test -r "$EVAL_ROOT/meta/info.json" && test -r "$EVAL_ROOT/meta/episodes.jsonl"
```

For closed loop, install the pinned native environment and place the authorized scene pack under `assets/environments/`, `assets/objects/`, and `assets/robots/`. Keep `assets/DATA_LICENSE.md` and `assets/LICENSES/` with these files. Use the closed-loop installation for both modes if they share a worktree. Have the operator accept the NVIDIA terms before enabling acceptance in the evaluation shell. [NVIDIA license acceptance](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html#running-isaac-sim)

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive -- third_party
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL UV_PROJECT_ENVIRONMENT="$PWD/.venv-few-shot" \
  uv sync --project policy --locked --python 3.12.12
nvidia-smi --query-gpu=index,name,memory.free --format=csv
export OMNI_KIT_ACCEPT_EULA=Y  # Run after the operator has accepted the terms.
```

Check the public CLI with `bash eval/open_loop.sh --help` and `bash eval/close_loop.sh --help`. Choose an unused port and a new output path. Use the selected policy for an initial bounded run. The evaluator connects to a separately launched server.

### Match and serve the policy

Get the selected profile with `.venv-few-shot/bin/python -m policy.models`. Check `action`, `closed`, `open` and `steps`. Use `.venv-few-shot/bin/python -m policy.models --native-details` to inspect the exact adapter settings. Use the requested artifact rather than an inferred epoch. Match the exact checkpoint file or step directory, normalization statistics, native adapter revision and deployment config. Record an immutable checkpoint ID. When using an existing endpoint, verify its mode and identity with its owner or serving record.

For a trained or independently obtained checkpoint, use the explicit serving example below. Only use the following reference commands if the user already has the exact E3 bundle. Place the complete checkpoint in `models/$MODEL/e3/` or pass `--models-root DIR`. Keep the accompanying model terms with the files. The resolver checks the pinned manifest, sizes, full digests for small files and sampled windows for large files when specified by the manifest. It does not hash every byte of the larger files. For a non-reference checkpoint, use the native arguments below. Check the model guide for auxiliary processor, tokenizer and sidecar requirements.

```bash
server=(bash "policy/$MODEL/serve.sh" --e3)
ids=$("${server[@]}" --identity) || exit 1
read -r -a identity <<< "$ids"
serve=("${server[@]}" --mode "$MODE" --gpu "$POLICY_GPU" --port "$PORT")
"${serve[@]}" --dry-run
```

Run `"${serve[@]}"` in the serving shell. In the evaluator shell reconstruct `identity` from the same bundle. For a custom policy, use `identity=(--model "$MODEL" --checkpoint-id "$CHECKPOINT_ID" --normalization-id "$NORMALIZATION_ID")`. Provide a digest or immutable statistics ID. Use `none` only when the model has no normalization. These fields are declarations. Confirm every endpoint's serving record before starting an evaluation.

The explicit Pi05 example uses the policy server bundled with the model package. Install its runtime as above, set `OPENPI_DATA_HOME` to the tokenizer asset root, set `MODE` to `open` or `closed`, and set `CHECKPOINT` to the actual saved step. Set `STEP` to that step, `CHECKPOINT_ID` to its immutable artifact ID or verified digest, `POLICY_GPU` to its assigned physical GPU, and `PORT` to an unused port. Choose a `SERVING_PLAN` file outside the still-unused evaluator output directory.

```bash
if [[ ! -d "$CHECKPOINT/params" || ! -r "$CHECKPOINT/assets/dual_yam/norm_stats.json" ]]; then
  printf 'Missing Pi05 params/ or normalization file under %s\n' "$CHECKPOINT" >&2
  exit 1
fi
serve=(bash policy/Pi_05/serve.sh --mode "$MODE"
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" --step "$STEP"
  --gpu "$POLICY_GPU" --host 127.0.0.1 --port "$PORT")
mkdir -p "$(dirname "$SERVING_PLAN")"
"${serve[@]}" --dry-run > "$SERVING_PLAN"
```

Inspect the preview for the revision, checkpoint, expected action shape, GPU and endpoint. Launch with `"${serve[@]}"` in the serving shell after the checks pass, and keep the plan with the result. Use an evaluator-reachable host when serving remotely. For other profiles, use the registry and the model-specific runtime bindings in `eval/README.md` under **Native resources by model**. Supply matching native YAML with `--deploy-config` and any required extra settings using `--set NAME=VALUE`. For OpenWAM or VPP2 closed loop, start the bundled model runner with `serve.sh --mode closed` using that model’s guide. Use `--exclusive-runtime` and `--exclusive-plan` when reproducing an archived isolated endpoint. Start the matching StarVLA closed-loop sidecar with `bash policy/StarVLA/serve.sh sidecar "$STARVLA_PYTHON" "$CHECKPOINT" --port 18001`. For Xiaomi EE closed loop, run `export EVA_CLIENT_EXTRA_STATE=left_arm_joint_state:0:6,right_arm_joint_state:7:13` in that evaluation shell.

The evaluator takes a bare `host:port` in `POLICY_ENDPOINT`, for example `127.0.0.1:$PORT`, and `POLICY_TYPE` must match the server's wire protocol. Use `xpolicylab` for the native Pi05 server above, or `openpi` for a server speaking OpenPI. Observations include the prompt, robot state and `cam_high`, `cam_left_wrist` and `cam_right_wrist` RGB frames. Set `ACTION_SPACE=joint` for a finite `[T,14]` chunk with six joint angles in radians and one gripper value per arm, or `ACTION_SPACE=ee` for `[T,16]` with XYZ meters, WXYZ quaternion and one gripper value per arm. Left arm precedes right. For Dual-YAM, EE uses the TCP in each arm's base frame. Each episode resets policy state. For a stateful OpenPI server, verify that metadata advertises `supports_reset`.

### ARX X5 recordings

For offline real-robot evaluation, use `few-shot` and follow `eval/README.md` under **ARX X5 open loop**. Select one category under `datasets/real/eval/` and verify `robot_type=arx_x5` in `meta/info.json`. The Dual-YAM SFT and `--e3` presets are for simulation. Require an ARX-trained checkpoint and matching training statistics. Do not infer a training step from simulation metadata. No robot or simulator is needed.

Use the policy's open-mode command with `--robot arx_x5`, explicit checkpoint and identity. Preview with `--dry-run`, then start the service. Match the action space to the model. Add `--vpp2-dense-history` for VPP2. Set `EVAL_ROOT` to a single category and use the open-loop command below with a fresh output. To reproduce the example, select `datasets/real/eval/action_leftright` and replace `--max-episodes 1` with `--episode-index 737`. Verify `robot_type=arx_x5` and `eef_link=link6` in `run.json` and inspect `episodes.csv` and `scores.csv`. Real runs use all selected episodes. Compare only matching robots and recordings. Report saved-action replay separately from live policy inference and training.

### Open loop

Replay every tenth expert observation and consume up to ten actions per response, including the shorter tail. Use the matching serving mode. Start with one episode in a fresh directory, then remove `--max-episodes` for an authorized full run. Supply one comma-separated endpoint per parallel worker.

```bash
EVAL_ROOT=${EVAL_ROOT:-datasets/sim/eval}
OPEN_OUTPUT=${OPEN_OUTPUT:-work_dirs/open-smoke-$(date -u +%Y%m%dT%H%M%SZ)}
bash eval/open_loop.sh "${identity[@]}" --dataset "$EVAL_ROOT" --policy "$POLICY_ENDPOINT" \
  --policy-type "$POLICY_TYPE" --action-space "$ACTION_SPACE" \
  --max-episodes 1 --output "$OPEN_OUTPUT"
```

Verify episode coverage in `episodes.csv` and read `scores.csv` for the paper’s MAE (`ade_cm`) and IWDE (`iwde_cm`) in centimeter-equivalent units. Smaller is better for both. The full reference export covers 740 layouts. When present, `demonstrated_tasks.csv` reports the demonstrated subset, which covers 665 layouts in the full reference. Retry a failed open-loop run in a fresh directory. Frame mismatches, short chunks and missing outputs are failed checks.

```bash
bash eval/open_loop.sh --rank "$RUN_A" "$RUN_B"
```

Ranking prints the task count and mean per-task MAE (`ade_mean_rank`) and IWDE (`iwde_mean_rank`) ranks for each completed output. Lower ranks are better. It excludes action-transfer layouts. It checks matching layouts, tasks and scored chunk-arm counts. Also verify matching episode identities and scoring revision. This evaluator combines position, orientation and grip, so use a matching revision when comparing with historical results.

### Closed loop

Select zero-based item indices and expand them into layouts from the frozen `sim` catalog. With the pinned native environment installed, use the catalog reader to inspect indices and skip entries with blockers without launching PhysX.

```bash
.venv-few-shot/bin/python -c 'from eval.evaluation.task_config import task_catalog; [print(item["task_item_index"], item["task_item_id"], item["layout_count"]) for item in task_catalog()["items"] if not item.get("evaluation_blockers")]'
```

Set `SIM_GPUS` to the allocated physical GPU indices, `HORIZON` to the profile's `closed` execution steps (50 for Pi05), `TASK_ITEM` to the selected item, and `SEED` to the requested simulation seed. The evaluator passes a fresh simulated observation after each executed chunk. Choose a fresh `CLOSED_OUTPUT` per seed. For the bounded check, use one GPU and one trial.

```bash
BASE_PORT=${BASE_PORT:-20000}
CLOSED_OUTPUT=${CLOSED_OUTPUT:-work_dirs/closed-smoke-$(date -u +%Y%m%dT%H%M%SZ)}
bash eval/close_loop.sh "${identity[@]}" --task sim --policy "$POLICY_ENDPOINT" \
  --policy-type "$POLICY_TYPE" --action-space "$ACTION_SPACE" --horizon "$HORIZON" \
  --gpus "$SIM_GPUS" --simulation-seed "$SEED" --task-items "$TASK_ITEM" \
  --max-trials 1 --base-port "$BASE_PORT" --output "$CLOSED_OUTPUT"
```

Each listed GPU creates one simulator slot. Pass dedicated `host:port` values in GPU order for concurrent stateful policies. For simultaneous jobs, reserve disjoint port ranges. Slot k uses ports at `BASE_PORT + 10*k + 1`, `+2`, and `+4`. The CLI requires `BASE_PORT + 10*number_of_slots < 32768`. Capacity depends on free simulator and serving resources. Expand from the single-trial check using the allocated resources and measured progress.

For the full Few-Shot evaluation, omit `--task-items` and `--max-trials`. The default catalog contains the paper’s 2,421 layouts, including the 75 new actions. Run seeds 0, 1 and 2 in separate output directories with the same render profile for 7,263 trials per policy. Verify 2,421 planned trials per seed. Resume only with the original catalog revision.

Inspect `progress.json`, `summary.json`, `run.json` and `meta/episode.jsonl`, plus the recorded trajectories and camera videos. Reconcile planned, recorded, completed, scored and infrastructure-failed counts even after a clean exit. A completed trial with `success: false` is scored. An infrastructure failure or a trial with no record needs separate reporting. Inspect the row's error and its worker logs under `groups/group_*/workers/worker_*/logs/` or the corresponding resume attempt. Check simulator startup, assets, endpoint reset and action shape before retrying.

For closed-loop resume, require the same model, checkpoint and normalization identifiers in the initial `run.json`. A new port is allowed for the same deployment. Anonymous or legacy outputs need a new run. To resume, add `--resume` to the original command and reuse its output directory. Preserve the checkpoint identity, task and layout selection, seed, action space, protocol, extra state, horizon and render profile. The evaluator validates the saved manifest, retains completed episodes with saved, present recordings, and retries remaining trials. Use a fresh output when the checkpoint or evaluation contract changes. For either mode, report the evaluator revision, checkpoint and normalization identity, data or asset version, coverage, and observed outcome.

## Verify project changes and hand off results

Read the active worktree's `AGENTS.md`. Validate through the public entry point that calls the changed code. Use the same checkout interpreter as the workflow.

In Zero-Shot, check the CLI in the Newton environment.

```bash
.venv-zeroshot/bin/python -m tools.eval --help
```

In Few-Shot, check the evaluator and training entry points.

```bash
bash eval/open_loop.sh --help
bash eval/close_loop.sh --help
bash policy/Pi_05/train.sh optimize --help
```

For a runtime change, use the bounded replay or example in the matching section. For policy changes, inspect the serving plan and run a bounded evaluation with the actual checkpoint when requested. Report launch previews, real inference and scored rollouts separately.

When reporting, include branch and commit, input and checkpoint identity where applicable, actual command, seed and selection, output directory, and verification result. For evaluation progress, report planned, recorded, valid/scored, failed and pending counts using the available ledger. For an incomplete run, identify the affected cases from their recorded error types and distinguish model failures from infrastructure or provider errors.
