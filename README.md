<p align="center">
  <img src="https://pub-f668514292e448cd991d8b223aa87d26.r2.dev/assets/embodigrade.webp?v=261c6bce" width="100%" alt="EmbodiGrade. Before embodied AI gets to work, give it a GRADE! Benchmarking Embodied Generalization from Lab Skills to Real-World Works. GRADE stands for Generalization Readiness Assessment for Deployable Embodied Intelligence.">
</p>

<p align="center">
  <a href="https://meituan-longcat.github.io/EmbodiGrade/"><img src="assets/images/embodigrade-mark.svg" width="18" height="18" alt="">&nbsp;<strong>Website</strong></a> ·
  <a href="https://arxiv.org/abs/2612.34004"><strong>📄&nbsp;Paper</strong></a> ·
  <a href="https://huggingface.co/datasets/meituan-longcat/EmbodiGrade"><strong>🤗&nbsp;Hugging&nbsp;Face</strong></a> ·
  <a href="https://meituan-longcat.github.io/EmbodiGrade/leaderboard.html"><strong>🏆&nbsp;Leaderboard</strong></a>
</p>

**If a robot can pick up a cup, can it serve tea and cake for two?** EmbodiGrade tests whether robots can graduate from lab skills to real work. Here, that means pouring the tea, setting out the cake and serving both guests without spilling.

![EmbodiGrade tasks, generalization dimensions and results for both evaluation tracks](https://pub-f668514292e448cd991d8b223aa87d26.r2.dev/assets/teaser.webp?v=be946f6b)

<p align="center"><a href="#quick-start">🚀&nbsp;Quick&nbsp;Start</a> · <a href="#download">📦&nbsp;Download</a> · <a href="#evaluation">📊&nbsp;Evaluation</a> · <a href="#roadmap">🗺️&nbsp;Roadmap</a> · <a href="#citation">📝&nbsp;Citation</a></p>

<a id="benchmark"></a>

## 🤖 Benchmark

| Track | What the Model Gets | Task Coverage |
| --- | --- | --- |
| [Zero-Shot](https://github.com/meituan-longcat/EmbodiGrade/tree/master) | An instruction, sometimes with a reference image. No demonstrations or fine-tuning. | **110 of 160 tasks** are available (60 lab skills and 50 tabletop tasks). The remaining 50 [mobile manipulation tasks](#roadmap) are in progress. |
| [Few-Shot](https://github.com/meituan-longcat/EmbodiGrade/tree/few-shot) | Ten demonstrations per training task in simulation. | **578 tasks** in simulation (95 with demonstrations, 408 with new objects and 75 with new actions). |
| In-Context Learning | A human or robot demonstration at test time, with weights fixed. | Coming Soon |

### Zero-Shot

Each task includes an instruction, a self-contained USDZ scene, a scoring rubric and any reference images. The agent can inspect camera views, query kinematics and plan while simulation is paused. Each accepted `move` advances the simulation and uses one move from the budget.

| Task Group | Tasks | Move Budget | Suite |
| --- | ---: | ---: | --- |
| Basic Skills | 60 | 100 | [Basic skills 60](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/bench/suites/basic_skills_60) |
| Real TableTop Manipulation | 50 | 300 | [Real tabletop manipulation 50](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/bench/suites/real_tabletop_manipulation_50) |
| Mobile Manipulation | 50 | — | Coming soon |

The lab tasks test individual skills such as passing a plate between grippers. Tabletop tasks combine them into jobs such as packing an order. Mobile tasks add travel between workstations. [Browse task examples](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/.card/tasks.jpg) or [follow a single grasp](https://github.com/meituan-longcat/EmbodiGrade/blob/master/assets/images/zero-shot-harness.png).

### Few-Shot

A robot learns to place a blue bowl on a green plate. To test transfer to a new object, change the tableware. To test a new action, ask the robot to turn the bowl upside down before placing it. [Explore the task variations](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/.card/trials.jpg).

The 95 demonstrated tasks include 85 short-horizon tasks and 10 real-world tasks. A task can have several layouts that test different conditions. In simulation, the paper evaluates **578 tasks** across ten generalization dimensions.

| Simulation stage | Protocol used in the paper |
| --- | --- |
| Training | 95 tasks × 10 demonstrations = **950 episodes** |
| Open loop | **740 held-out episodes** (665 for the demonstrated tasks and 75 for new actions) |
| Closed loop | [**2,421 layouts**](#closed-loop-evaluation) × 3 seeds = **7,263 trials** per policy |

<details>
<summary>Ten generalization dimensions</summary>

<a id="ten-generalization-dimensions"></a>

| Group | What changes | Example |
| --- | --- | --- |
| Scene | Position, object | Move a cup or replace it with one of a different shape. |
| Instruction | Instruction | Refer to the same cup by its position or color. |
| Visual | Background, appearance, camera | Change the lighting, add distractors or move a camera. |
| Embodiment | Cross-embodiment, initial state, proprioceptive noise | Switch from YAM to ARX X5 arms or perturb joint readings. |
| Action | New action | Ask the robot to turn a bowl upside down before placing it. |

</details>

<details>
<summary>How the benchmark turns a request into a scored task</summary>

The RoboSyth pipeline builds a scene and scoring graph from a request, records a solution, then replays the controls from the initial state. Reviewers check that the scene is stable and that the rubric rewards the intended behavior. [View the construction pipeline](https://github.com/meituan-longcat/EmbodiGrade/blob/master/assets/images/benchmark-pipeline.png).

</details>

<a id="installation"></a>

## ⚙️ Installation

Choose a branch before running commands. Use Bash on Linux x86-64 with `uv`. Run each example from the root of its own checkout. The [project skill](https://github.com/meituan-longcat/EmbodiGrade/blob/master/.agent/skills/embodigrade/SKILL.md) helps coding agents check the branch and follow either workflow.

| Workflow | Git branch | Environment | Guide |
| --- | --- | --- | --- |
| Zero-Shot | [`master`](https://github.com/meituan-longcat/EmbodiGrade/tree/master) | `.venv-zeroshot` | [Evaluator](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md) |
| Few-Shot | [`few-shot`](https://github.com/meituan-longcat/EmbodiGrade/tree/few-shot) | `.venv-few-shot` | [Training](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/README.md) · [Deployment](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/README.md) |

If you use both tracks, clone them into separate directories. In an existing clean checkout you can switch branches with `git switch master` or `git switch few-shot`.

<details>
<summary>Zero-Shot installation · master</summary>

Zero-Shot evaluation uses Newton. Use Python 3.12, `patch` and an NVIDIA GPU with a CUDA 13-compatible driver. The installer syncs the [locked environment](https://github.com/meituan-longcat/EmbodiGrade/blob/master/uv.lock) and applies the [simulation engine patch](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/installation/engine.patch).

```bash
git clone --branch master https://github.com/meituan-longcat/EmbodiGrade.git
cd EmbodiGrade
UV_PROJECT_ENVIRONMENT=.venv-zeroshot bash tools/installation/install.sh
.venv-zeroshot/bin/python -m tools.eval --help
```

Resume with the original revision. The evaluator checks the scoring code against the digest recorded at launch. For SDK agents, also check the Linux namespace and provider requirements in the [SDK setup guide](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md#run-an-sdk-agent).

</details>

<details>
<summary>Few-Shot installation · few-shot</summary>

```bash
git clone --branch few-shot https://github.com/meituan-longcat/EmbodiGrade.git EmbodiGrade-few-shot
cd EmbodiGrade-few-shot
```

The [shared Python environment](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/pyproject.toml) runs data preparation, evaluation and the policy launchers. Install the chosen model's environment separately.

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive -- third_party
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL UV_PROJECT_ENVIRONMENT="$PWD/.venv-few-shot" \
  uv sync --project policy --locked --python 3.12.12
.venv-few-shot/bin/python -m policy.models
```

The entry scripts use `.venv-few-shot/bin/python` by default. Set `EMBODIGRADE_PYTHON` to the shared interpreter path to override it. Use the original Git revision, environment and output directory when resuming a run. For new runs, regenerate selection manifests and training receipts with the current tools.

If you only need a CPU client for open-loop evaluation against a running server, you can use this lightweight setup in a fresh checkout. Skip the shared environment installation above in this case.

```bash
python3.12 -m venv .venv-few-shot
.venv-few-shot/bin/python -m pip install -r requirements.txt
```

Closed-loop evaluation uses PhysX and requires an NVIDIA RTX GPU and compatible drivers. Review the [Isaac Sim installation terms](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html) and set `OMNI_KIT_ACCEPT_EULA=Y` in the headless simulator shell after accepting them.

</details>

<a id="data-and-weight-downloads"></a>
<a id="download"></a>

## 📦 Download

Choose the packages you need from [Hugging Face](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade). Follow the installation guide for each package to copy its contents into the correct checkout. Download outside the code directory to preserve documentation and images. **Model checkpoints are separate.**

| Package guide | Download pattern | Size |
| --- | --- | ---: |
| [Zero-Shot tasks](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/bench/suites/README.md) | `"bench/suites/*"` | 23.62 GB |
| [Few-Shot recordings](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/datasets/README.md) | `"datasets/*"` | 78.48 GB |
| [Simulation assets](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/assets/README.md) | `"assets/*"` | 7.75 GB |

Install `huggingface_hub` and run this example outside the code checkout. It downloads the Zero-Shot suites. To get a different package, use its pattern from the table. Omit `allow_patterns` to download everything.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="meituan-longcat/EmbodiGrade",
    repo_type="dataset",
    local_dir="EmbodiGrade-data",
    allow_patterns=["bench/suites/*"],
)
```

Set `HF_ROOT` to the absolute path of the downloaded `EmbodiGrade-data` directory. Copy only the required directories into the matching code checkout. Keep the directory hierarchy and the accompanying notices intact. Record the dataset revision and the code commit when reporting results.

### Task packages

Install the [Zero-Shot suites](https://github.com/meituan-longcat/EmbodiGrade/blob/master/bench/suites/README.md#download-and-install) in `bench/suites/` on `master`. Use trusted packages because discovery executes the task rubrics. Each scene includes its own robot and objects. The loader checks behavior scripts against `bench/core/behavior.sha256`. Use matching code and data revisions if this check fails.

### Data and checkpoints

The [Few-Shot LeRobot recordings](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/datasets/README.md#download-and-install) pair actions and robot states with three synchronized camera views. Install them in `datasets/` on `few-shot`. Closed-loop simulation also needs the [scene assets](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/datasets/README.md#scene-assets-and-checkpoints) under `assets/`.

| Robot | Training | Evaluation | Total |
| --- | ---: | ---: | ---: |
| [Dual YAM · simulation](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/datasets/sim) | 950 | 740 | 1,690 |
| [Dual ARX X5 · real robot](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/tree/main/datasets/real) | 210 | 620 | 830 |
| **Total** | **1,160** | **1,360** | **2,520** |

Watch the same moment in real-robot episode 737 from [overhead](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/resolve/main/datasets/real/eval/action_leftright/videos/chunk-000/observation.images.cam_high/episode_000737.mp4), the [left wrist](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/resolve/main/datasets/real/eval/action_leftright/videos/chunk-000/observation.images.cam_left_wrist/episode_000737.mp4) or the [right wrist](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/resolve/main/datasets/real/eval/action_leftright/videos/chunk-000/observation.images.cam_right_wrist/episode_000737.mp4).

The Few-Shot branch supports [11 policies](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/README.md#model-packages). Each has a training script, a serving script and a locked environment. Obtain the required base model and tokenizer for training. For evaluation, [start the policy](#deploy-a-policy) with `policy/<model>/serve.sh`. Supply your checkpoint path and the matching normalization files.

<a id="quick-start"></a>

## 🚀 Quick Start

Complete [installation](#installation) and [download](#download) for your track first.

| Goal | Start here |
| --- | --- |
| Test an agent without demonstrations | [Check task discovery](#check-task-discovery) on `master` |
| Fine-tune a policy from demonstrations | [Training](#training) on `few-shot` |
| Evaluate a trained policy | [Deploy a policy](#deploy-a-policy), then choose [open loop](#open-loop-evaluation) or [closed loop](#closed-loop-evaluation) on `few-shot` |

### Check task discovery

On `master`, list both suites without calling a model. Expect 60 lab skills and 50 tabletop tasks.

```bash
.venv-zeroshot/bin/python -m tools.eval tasks --task basic_skills_60 --split eval
.venv-zeroshot/bin/python -m tools.eval tasks --task real_tabletop_manipulation_50 --split eval
```

#### Choose an agent or policy

- **SDK agent.** Follow the [SDK example](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md#run-an-sdk-agent) for Codex, Claude Code, DeepSeek Harness or Antigravity. Save a private copy of the [template](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/agent/api/provider.example.json) as `example.json` with mode `600`. Set `EMBODIGRADE_API_DIR` to its directory or use the documented local default. Keep credentials out of Git.
- **WebSocket policy.** Use the example below with a running policy service.

#### Run one episode

Start a service that implements [`sim.tools/1`](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md#websocket-protocol) on port 8000. It must reply with one advertised tool call per turn. Use an available GPU and a fresh output directory. The example selects `30_close_dish_cabinet_door`. Task names start at `01` in each suite, and `--task-items` counts from zero.

```bash
OUTPUT=logs/eval/basic_skills_60/first-run
.venv-zeroshot/bin/python -m tools.eval run \
  --policy ws://127.0.0.1:8000 --task basic_skills_60 --task-items 29 \
  --gpus 0 --parallel 1 --simulation-seed 0 --output "$OUTPUT"
.venv-zeroshot/bin/python -m tools.eval status "$OUTPUT"
```

### Deploy a policy

On `few-shot`, this example serves a [Pi05](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/Pi_05/README.md) checkpoint you supply. Use a saved optimizer step containing `params/` and `assets/dual_yam/norm_stats.json`. To fine-tune a base model, go to [Training](#training).

<details>
<summary>Serve Pi05 and set the checkpoint identity in two terminals</summary>

In the **server terminal**, point `OPENPI_ASSETS` to the data root containing `big_vision/paligemma_tokenizer.model`. Replace the sample step and checkpoint ID with the values for your export.

```bash
bash policy/Pi_05/train.sh install
OPENPI_ASSETS=/path/to/openpi-assets
export OPENPI_DATA_HOME="$OPENPI_ASSETS"
STEP=7353
CHECKPOINT="/path/to/run/checkpoints/$STEP"
CHECKPOINT_ID=my-pi05-run-7353
serve=(bash policy/Pi_05/serve.sh --checkpoint "$CHECKPOINT"
       --checkpoint-id "$CHECKPOINT_ID" --step "$STEP" --gpu 0 --port 19000)
"${serve[@]}" --mode open --dry-run
```

Check the endpoint and action shape, then start the server with `"${serve[@]}" --mode open`. Leave it running.

In the **evaluation terminal**, set the same checkpoint path and ID. The evaluator records the identifiers you supply. Match them to the running server before [scoring one episode](#open-loop-evaluation).

```bash
CHECKPOINT=/path/to/run/checkpoints/7353
CHECKPOINT_ID=my-pi05-run-7353
stats="$CHECKPOINT/assets/dual_yam/norm_stats.json"
digest=$(sha256sum "$stats") || exit 1
identity=(--model Pi_05 --checkpoint-id "$CHECKPOINT_ID" --normalization-id "sha256-${digest%% *}")
```

</details>

<a id="training"></a>

## 🏋️ Training

On `few-shot`, choose the training split that matches your robot. Dual-YAM uses 10 demonstrations per task in simulation. ARX X5 uses 5 recorded demonstrations per task. Both workflows select, convert and train offline.

<details>
<summary>Fine-tune Pi05 on simulated or real-robot demonstrations</summary>

Install the Pi05 runtime with `bash policy/Pi_05/train.sh install`. Set `OPENPI_ASSETS`, `INITIAL_WEIGHTS` and `INITIAL_WEIGHTS_ID` to the tokenizer root, base parameter directory and immutable weight identifier. The reference plan uses eight GPUs.

```bash
SPLIT=sim  # Dual-YAM simulation
RUN_DIR="work_dirs/pi05-$SPLIT"
SELECTION="$RUN_DIR/selection.json"
TRAIN_ROOT="datasets/$SPLIT/train"

bash policy/Pi_05/train.sh select --train-root "$TRAIN_ROOT" \
  --eval-root "datasets/$SPLIT/eval" --output "$SELECTION"
bash policy/Pi_05/train.sh convert --train-root "$TRAIN_ROOT" \
  --manifest "$SELECTION" --run-dir "$RUN_DIR"
bash policy/Pi_05/train.sh optimize --manifest "$SELECTION" \
  --run-dir "$RUN_DIR" --openpi-assets "$OPENPI_ASSETS" \
  --initial-weights "$INITIAL_WEIGHTS" --initial-weights-id "$INITIAL_WEIGHTS_ID" \
  --gpus 0,1,2,3,4,5,6,7 --plan
```

The selector checks for overlap with all held-out episodes. Conversion computes normalization statistics from the selected training frames. Inspect the plan and remove `--plan` to train. To resume, add `--resume` with the same inputs and run directory.

For [Dual-YAM deployment](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/Pi_05/README.md), serve the saved checkpoint with the statistics computed during conversion. To train on **ARX X5 recordings**, change the first line to `SPLIT=real` and rerun the selection, conversion and training steps in the new run directory. Use that checkpoint and its own statistics for [ARX X5 open-loop evaluation](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/README.md#arx-x5-open-loop). The [training guide](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/policy/README.md#select-the-demonstrations) covers other policies and robot-specific settings.

</details>

<a id="evaluation"></a>

## 📊 Evaluation

<a id="zero-shot-evaluation-with-newton"></a>

### Zero-Shot evaluation

On `master`, keep the rates and limits in each task’s `task.toml` when comparing models.

Run each complete suite in its own directory. The following example uses the same WebSocket endpoint and simulation seed for both suites.

```bash
for suite in basic_skills_60 real_tabletop_manipulation_50; do
  .venv-zeroshot/bin/python -m tools.eval run \
    --policy ws://127.0.0.1:8000 --task "$suite" \
    --gpus 0 --parallel 1 --simulation-seed 0 --output "logs/eval/$suite/full"
done
```

- **Resume** with the original arguments and `--resume`. Preserve the task selection, seed, policy identity and scoring revision. Use a fresh directory when they change. Keep the full output so an interrupted episode can [resume from a saved move](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md#resume-an-interrupted-episode).
- **Inspect errors** in the episode ledger. An ordinary resume retains recorded errors. The [evaluation guide](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md) explains how to retry selected error types.
- **Review trajectories** only when needed. [Optional SDK review](https://github.com/meituan-longcat/EmbodiGrade/blob/master/tools/eval/README.md#optional-trajectory-review) sends additional data to a reviewer and may incur charges. It is disabled by default.

<a id="few-shot-training-and-evaluation"></a>

### Few-Shot evaluation

On `few-shot`, use the two terminals from [Deploy a policy](#deploy-a-policy). The [deployment guide](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/README.md#model-protocols) lists each model's protocol, action space and horizon. Pi05 returns 50 joint actions per request. Each action contains six joint angles and a gripper value per arm, left arm first.

#### Open-loop evaluation

Replay one held-out episode against the open-mode server. The evaluator requests a new prediction every ten frames and uses the next recorded observation. No simulator is needed.

```bash
bash eval/open_loop.sh "${identity[@]}" --dataset datasets/sim/eval \
  --policy-type xpolicylab --policy 127.0.0.1:19000 --action-space joint \
  --max-episodes 1 --output work_dirs/pi05-open-first
```

Remove `--max-episodes 1` and use a fresh output directory for the full split. The command above targets Dual-YAM simulation recordings.

**Real-robot recordings.** To [score an ARX X5 episode](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/README.md#arx-x5-open-loop), start a compatible policy with `--robot arx_x5` and supply one `datasets/real/eval/<category>` directory. The evaluator reads the robot type from the recording and applies the matching kinematics. This runs offline. The SFT example above trains on Dual-YAM simulation data. ARX X5 evaluation requires a separately trained checkpoint.

In this [pouring demonstration](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/assets/images/iwde.png), the purple curve measures how far expert motion departs from constant velocity. IWDE gives prediction errors more weight at transitions such as grasp and release.

#### Closed-loop evaluation

Stop the open-mode server and restart it in the **server terminal** with `"${serve[@]}" --mode closed`. In the **evaluation terminal**, run a single trial on an available simulation GPU. The zero-based index `1057` selects `V15-M061-EVAL-POS-01` in this revision.

```bash
bash eval/close_loop.sh "${identity[@]}" --task sim \
  --policy-type xpolicylab --policy 127.0.0.1:19000 --action-space joint \
  --horizon 50 --gpus 0 --simulation-seed 0 --task-items 1057 --max-trials 1 \
  --output work_dirs/pi05-closed-first
```

The [default catalog](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/configs/eval/sim.yaml.gz) contains all **2,421 layouts** in the paper. To evaluate them all, omit `--task-items` and `--max-trials`. Run seeds 0, 1 and 2 in separate output directories for **7,263 trials** per policy.

<details>
<summary>Run all layouts with the three simulation seeds</summary>

Use the same server and evaluation terminal as in the single-trial example. This command runs the seeds sequentially.

```bash
for seed in 0 1 2; do
  bash eval/close_loop.sh "${identity[@]}" --task sim \
    --policy-type xpolicylab --policy 127.0.0.1:19000 --action-space joint \
    --horizon 50 --gpus 0 --simulation-seed "$seed" \
    --output "work_dirs/pi05-closed-seed-$seed"
done
```

</details>

Give each stateful worker a dedicated endpoint and simultaneous evaluator jobs distinct `--base-port` ranges. To resume, repeat the original command with `--resume` and the same output, checkpoint identity, normalization, catalog revision, task selection, seed and evaluation settings. Start a new output directory if the catalog changes.

### Evaluation metrics

**Closed-loop evaluation** measures what happens when the robot acts. In the tea task, setting out both trays earns partial credit. Forgetting a spoon means the task fails. A spill can lower the safety score even if the robot serves both guests. Report these scores separately.

| Metric | Applies to | What it measures |
| --- | --- | --- |
| **Success Rate (SR) ↑** | Zero-Shot and Few-Shot | Share of episodes in which the robot finishes the task. |
| **Progress Score (PS) ↑** | Zero-Shot | Credit for completed steps and goals that still hold at the end. |
| **Mean normalized score ↑** | Few-Shot | Credit for each milestone and for final success, weighted equally. |
| **Safety Score ↑** | Zero-Shot | Average score out of 100 after penalties for incidents. Failed episodes count too. [Scoring code coming soon](#roadmap). |

<details>
<summary><strong>Safety Score</strong> · How the paper scores incidents</summary>

Each episode starts at 100 points and can fall to zero. If one incident escalates for the same object, count only the highest penalty. Count independent incidents separately.

| Severity and penalty | Incident type |
| --- | --- |
| L1 · Severe · −50 | Major spill · Hazardous arm motion or collision |
| L2 · Moderate · −20 | Fall or ejection · Object moved out of reach · Unintended device activation |
| L3 · Minor · −10 | Tip-over · Accidental release · Unrestored scene state · Minor spill |

A robot that never moves can score 100 for safety and still fail the task.

</details>

**Open-loop evaluation** compares a Few-Shot policy’s predictions with expert actions recorded in simulation or on a real robot. Lower errors mean a closer match. They do not tell you whether the robot would finish the task.

- **Mean Absolute Error (MAE) ↓** gives each motion segment equal weight.
- **Inertia-Weighted Displacement Error (IWDE) ↓** gives more weight to segments where the expert changes speed or direction, such as stopping to grasp a cup or tilting it to pour.

<a id="benchmark-results"></a>

## 🏆 Benchmark Results

### Zero-Shot results

The paper compares 11 models on 110 Zero-Shot tasks. Report success rate and progress score for each suite. To reproduce the paper's overall result, combine **30% of the lab score and 70% of the tabletop score** for each metric. The evaluator writes one summary per run. The paper applies the same weights to time, token usage and cost.

<details>
<summary>Read a Zero-Shot summary and inspect individual episodes</summary>

To inspect your first run, use `.venv-zeroshot/bin/python -m json.tool "$OUTPUT/summary.json"`.

| Question | Artifact | Fields to report |
| --- | --- | --- |
| How many episodes were scored? | `summary.json` | `valid_episodes` out of `planned`, plus `invalid_episodes` and `error_counts` |
| How often did the policy succeed? | `summary.json` | `success_rate` over valid episodes |
| How much partial credit did it earn? | `summary.json` | `average_normalized_score` over valid episodes |
| What happened on an individual task? | `meta/episode.jsonl` | `reward_valid`, `success`, `normalized_score` and any error |

**Progress score.** The [rubric](https://github.com/meituan-longcat/EmbodiGrade/blob/master/bench/core/verify.py) gives equal weight to each step and goal. Completed steps retain their credit. A goal must still hold at the final check to earn full credit.

**Success rate.** A successful episode completes every required step, satisfies all final goals after one second of simulated settling and violates no task constraints. A failed episode can retain partial credit. Report the number of valid episodes because the aggregate metrics exclude invalid ones.

If a task requires release, even one finger pushing above the release limit (typically 1 N) can invalidate the placement. Compare the same tasks with matching simulator and task revisions. Record the Git revision, model, harness settings, seed and task IDs. Report infrastructure failures separately.

</details>

### Few-Shot results

The paper reports a Pearson correlation of **0.90** between open-loop IWDE rank and closed-loop success across ten policies in simulation, and **0.97** across eight policies on real robots. The simulation comparison uses the 95 demonstrated tasks. The evaluator supports open-loop scoring on both sources and closed-loop evaluation in simulation.

<details>
<summary>Read Few-Shot scores and compare runs</summary>

| Evaluation | Metrics | Files |
| --- | --- | --- |
| Open loop | MAE and IWDE in centimeter-equivalent units, lower is better | `scores.csv`, `episodes.csv` and `demonstrated_tasks.csv` for the demonstrated subset |
| Closed loop | Success rate and mean normalized score over completed trials, higher is better | `summary.json` and `meta/episode.jsonl` |

**Open loop.** The [scorer](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/evaluation/open_loop.py) combines position, orientation and gripper error. In `scores.csv`, `ade_cm` reports the paper’s MAE and `iwde_cm` reports IWDE. MAE weights motion segments equally. IWDE weights them by motion difficulty. Both metrics average across tasks. Compare runs using the same scorer revision because earlier versions used position alone.

To compare two full simulation runs, set `RUN_A` and `RUN_B` to their output directories and run `bash eval/open_loop.sh --rank "$RUN_A" "$RUN_B"`. Ranking uses matching layouts from the 665 demonstrated-task episodes and excludes 75 new-action episodes.

**Closed loop.** The [scorer](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/eval/evaluation/runtime.py) awards one point for each completed milestone and one for final success, then divides by the number of available points. A task with no milestones receives only its final success score.

Report the Git revision, training selection hash, checkpoint and normalization IDs, action space, horizon, seeds and coverage. Include infrastructure failures separately from task failures.

</details>

<a id="roadmap"></a>

## 🗺️ Roadmap

- [ ] Repeat Zero-Shot trials. Run each model on each task independently several times. Report single-trial success and `pass@k`, the probability of at least one success in *k* attempts.
- [ ] Open-source the 50 Mobile Manipulation tasks. Publish the scenes, instructions and scoring rubrics.
- [ ] Evaluate more models. Compare additional vision-language agents and robot policies under the same protocols.
- [ ] Release the Zero-Shot safety scoring code. Publish the evaluator for the nine incident types used in the paper.
- [ ] Publish the in-context learning (ICL) leaderboard.

<a id="citation"></a>

## 📝 Citation

If you use EmbodiGrade, please cite the manuscript below. The [citation file](https://github.com/meituan-longcat/EmbodiGrade/blob/master/CITATION.cff) includes the same authors in paper order. Report the branch, Git revision and resource release used in your experiments.

```bibtex
@misc{yang2026embodigrade,
  title  = {{EmbodiGrade}: Benchmarking Embodied Generalization from Lab Skills to Real-World Works},
  author = {Heqing Yang and Yang Yi and Zitong Bai and Xuanyu Yin and
            Fengjiao Chen and Zhe Tang and Qi Lv and Minzhe Niu and
            Ziwen Wang and Xuezhi Cao and Linjiang Huang and Si Liu},
  year          = {2026},
  eprint        = {2612.34004},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.34004},
  note   = {Heqing Yang, Yang Yi, Zitong Bai, and Xuanyu Yin contributed equally}
}
```

<a id="license"></a>
<a id="licenses-and-credits"></a>

## 📄 License

The [MIT License](https://github.com/meituan-longcat/EmbodiGrade/blob/master/LICENSE) covers original EmbodiGrade code. Third-party components retain their own terms. See the [Zero-Shot notices](https://github.com/meituan-longcat/EmbodiGrade/blob/master/THIRD_PARTY_NOTICES.md) and [Few-Shot notices](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/THIRD_PARTY_NOTICES.md), including restrictions on some policy packages. Obtain checkpoints, tokenizers and backbones under their respective licenses.

The [task suites](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/bench/suites/DATA_LICENSE.md), [recordings](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/datasets/DATA_LICENSE.md) and [simulation assets](https://huggingface.co/datasets/meituan-longcat/EmbodiGrade/blob/main/assets/DATA_LICENSE.md) include separate terms and attribution files. Keep these with the corresponding packages.

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

We thank the task authors, demonstration operators, reviewers and policy teams, together with the I2RT Robotics, Newton, Warp, MuJoCo, OpenUSD, Isaac Lab, XPolicyLab and LeRobot communities. See the [Zero-Shot credits](https://github.com/meituan-longcat/EmbodiGrade/blob/master/ACKNOWLEDGEMENTS.md) and [Few-Shot credits](https://github.com/meituan-longcat/EmbodiGrade/blob/few-shot/ACKNOWLEDGEMENTS.md) for individual contributions.
