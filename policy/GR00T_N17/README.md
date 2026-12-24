# GR00T N1.7

This package runs the original NVIDIA GR00T trainer and its XPolicyLab adapter with the Dual-YAM and ARX X5 14D joint layouts. The registered training preset uses one eight-GPU x86-64 Linux machine, CUDA 12.8-compatible drivers, model horizon 40 and training windows of 16 actions.

## Install

Set up the EmbodiGrade Python 3.12 environment in the Few-Shot README. The native GR00T runtime uses its own Python 3.10 environment.

```bash
MODEL="$PWD/policy/GR00T_N17"
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project "$MODEL" --python 3.10
```

The model uses a local GR00T N1.7 base checkpoint and its matching local Cosmos Reason2-2B processor and backbone. Set `GR00T_PYTHON` only if using a matching prebuilt environment.

## Train

Use the shared leakage-checked selection tool from the repository root. The model converter preserves the camera recordings, maps the 14D state and actions to the native LeRobot schema, and computes statistics from the selected training split.

```bash
TRAIN_ROOT=datasets/sim/train
EVAL_ROOT=datasets/sim/eval
MANIFEST="$PWD/work_dirs/gr00t-selection.json"
DATASET="$PWD/work_dirs/gr00t-native-data"

.venv-few-shot/bin/python -m policy.common.prepare_data --train-root "$TRAIN_ROOT" \
  --eval-root "$EVAL_ROOT" --sampling-seed 0 --output "$MANIFEST"
.venv-few-shot/bin/python "$MODEL/convert.py" --train-root "$TRAIN_ROOT" \
  --manifest "$MANIFEST" --output "$DATASET"
```

The simulation recipe uses 950 episodes and 613,452 valid action windows. For ARX X5, set `TRAIN_ROOT=datasets/real/train` and `EVAL_ROOT=datasets/real/eval`. Its 210 episodes yield 74,081 windows and 116 updates per epoch. Set `INITIAL_ID` to the immutable ID or digest of the actual initial GR00T checkpoint.

```bash
INITIAL=/path/to/gr00t-n17-base
COSMOS=/path/to/cosmos-reason2-2b
RUN_DIR="$PWD/work_dirs/gr00t-run"
args=(
  --manifest "$MANIFEST" --dataset-receipt "$DATASET/native_dataset.json"
  --run-dir "$RUN_DIR" --gpus 0,1,2,3,4,5,6,7 --weights-id "$INITIAL_ID"
  --bind "dataset=$DATASET" --bind "weights=$INITIAL" --bind "cosmos=$COSMOS"
)
bash "$MODEL/train.sh" --plan "${args[@]}"
bash "$MODEL/train.sh" --execute "${args[@]}"
```

The simulation schedule is 9,590 updates, 640 global samples per update and one checkpoint every 959 updates. The historical E3 package uses `checkpoint-2877/`. Keep the processor and experiment configuration files with the weights.

To resume, repeat the execution command with `--resume --bind "resume_state=$CHECKPOINT"`. Point `CHECKPOINT` to the native `checkpoint-N/` directory containing the model and training state.

## Serve

Use the exact saved checkpoint directory and its immutable identity.

```bash
bash "$MODEL/serve.sh" --mode closed --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --set "cosmos_model_path=$COSMOS" \
  --gpu 0 --host 127.0.0.1 --port 18000
```

Append `--dry-run` to inspect the command. Open and closed modes both use the XPolicyLab protocol and the native 16-action joint chunk.

## Source

The included XPolicyLab protocol and policy adapter use revision `2a604da9c8098038c5b4cfc571cef3a97a0ec2b9` ([Apache-2.0](runtime/XPolicyLab/LICENSE)). The native GR00T trainer with exact-epoch dataset support, Dual-YAM modality registration and conversion logic comes from XPolicyLab's archived working source `6e7ee814dab00f148f0d0baff5b9ba0d39eb7f4c`. The packaged native project omits the upstream local ARM wheel paths and targets Linux x86-64. It retains the [NVIDIA source license](runtime/XPolicyLab/policy/GR00T_N17/gr00t_n17/LICENSE) and [upstream attributions](runtime/XPolicyLab/policy/GR00T_N17/gr00t_n17/ATTRIBUTIONS.md).
