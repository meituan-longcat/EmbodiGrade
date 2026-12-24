# LingBot-VLA

This model package includes the LingBot trainer, the native Robotwin adapter for both E3 evaluation modes, and the legacy adapter for earlier exports. XPolicyLab revision `0d2fc91aaf6fee6566caf3eaabd5006bb0105661` supplies [the adapter and server](runtime/XPolicyLab/LICENSE) and [the copied training source](runtime/XPolicyLab/policy/LingBot_VLA/lingbot_vla/LICENSE). The bundled [Robotwin inference source](runtime/RobotwinLingBot/LICENSE) is based on upstream revision `ec2ac2ec9dd3aa8a8be9312040d472b08a7dd9c1`. The bundled legacy [LeRobot compatibility source](runtime/LeRobot/LICENSE) is revision `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`.

The E3 uses the Robotwin backend recorded in the historical closed-loop run. The
bundled server was evaluated in both modes with that checkpoint. A separate
eight-GPU SFT run saved a native DCP at update 2 and restored it in a fresh
process for one further update on real Dual-YAM demonstrations.

## Environment

Prepare the shared EmbodiGrade environment and separate LingBot training and Robotwin serving environments. The single LingBot `uv.lock` defines two mutually exclusive extras. Both native environments use Python 3.12, Torch 2.8, torchvision 0.23, torchcodec 0.6 and the CUDA 12.8-compatible FlashAttention 2.8.3 wheel.

Install the `train-closed` extra for training or legacy serving from the repository root.

```bash
MODEL="$PWD/policy/LingBot_VLA"
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project "$MODEL" --python 3.12 --extra train-closed
LINGBOT_PYTHON="$MODEL/.venv/bin/python"
```

Use the unmodified RGB training settings for a checkpoint from the historical RGB recipe. A native depth-aligned training recipe also requires the matching MoGe and LingBot-Depth source or installed packages and weights.

## Prepare RGB training data

Run [demonstration selection](../README.md#select-the-demonstrations) on the separate training and evaluation exports. Use the resulting `SELECTION`, the same `TRAIN_ROOT` and an unused output directory. Run this step with the **train-closed** interpreter to use LingBot’s own running statistics.

```bash
PREPARED="$PWD/work_dirs/lingbot-data"
"$LINGBOT_PYTHON" -m policy.LingBot_VLA.prepare \
  --train-root "$TRAIN_ROOT" --manifest "$SELECTION" --output "$PREPARED"

DATASET_RECEIPT="$PREPARED/native_dataset.json"
DATA_ROOT="$PREPARED/dataset"
NORM_STATS="$PREPARED/train_norm_stats.json"
ROBOT_CONFIG="$MODEL/runtime/RobotwinLingBot/configs/robot_configs"
TRAIN_CONFIG="$MODEL/rgb-train.yaml"
```

The converter verifies the selected prompts and joint trajectories, compacts episode indices, and adds the native `observation.state` and `action` aliases. It computes `bounds_99` statistics on every selected frame, splitting each 14D signal into 12 arm joints and two grippers. The receipt identifies the selection, converted Parquet, metadata, normalization and all three camera streams. Keep the training videos available at their original paths, or pass `--copy-videos` to prepare a standalone copy. For simulation, check that the receipt covers 950 episodes and 627,702 frames. For ARX X5, use `datasets/real/train` and the matching five-shot selection. The converter computes statistics from all 77,231 training frames. The recipe uses 3,010 updates.

## Train

Set `BASE_WEIGHTS` to a local snapshot of [robbyant/lingbot-vla-4b](https://huggingface.co/robbyant/lingbot-vla-4b/tree/87712223fb463f0f6a6565f8feba64c35418e393) and `TOKENIZER` to the [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) processor directory. The RGB base weights and tokenizer are separate downloads. The bundled [portable training configuration](rgb-train.yaml) preserves the RGB-v4b settings with the full 75-channel padded loss slice specified explicitly. Use a new `RUN_DIR`.

```bash
BASE_WEIGHTS_ID=robbyant/lingbot-vla-4b@87712223fb463f0f6a6565f8feba64c35418e393
RUN_DIR="$PWD/work_dirs/lingbot-train"
bash policy/LingBot_VLA/train.sh --plan \
  --native-python "$LINGBOT_PYTHON" --gpus 0,1,2,3,4,5,6,7 \
  --manifest "$SELECTION" --dataset-receipt "$DATASET_RECEIPT" \
  --bind "config=$TRAIN_CONFIG" --bind "dataset=$DATA_ROOT" \
  --bind "weights=$BASE_WEIGHTS" --weights-id "$BASE_WEIGHTS_ID" \
  --bind "tokenizer=$TOKENIZER" --bind "robot_config=$ROBOT_CONFIG" \
  --bind "normalization=$NORM_STATS" --run-dir "$RUN_DIR"
```

Compare the plan to the historical recipe and runtime before changing `--plan` to `--execute`. The simulation E3 is optimizer update 7,353.

To resume a native training run, use the same command and run directory with
`--resume --bind "resume_state=$RUN_DIR/output/checkpoints/global_step_N"`.
The checkpoint directory contains DCP model and optimizer shards plus trainer
state for every rank. The trainer restores the scheduler and resumes the data
loader at the saved in-epoch position.

## Open-loop evaluation of a new ARX X5 checkpoint

Use the `train-closed` interpreter and the bundled trainer's LeRobot backend. Keep the Qwen2.5-VL processor and normalization at the paths recorded in the training YAML. Set `STEP` to the saved update and choose a unique `CHECKPOINT_ID`. The first full ARX epoch ends at update 301.

```bash
STEP=301
HF_CKPT="$RUN_DIR/output/checkpoints/global_step_$STEP/hf_ckpt"
cp "$RUN_DIR/output/lingbotvla_cli.yaml" "$HF_CKPT/"
bash policy/LingBot_VLA/serve.sh open --robot arx_x5 \
  --native-python "$LINGBOT_PYTHON" --set native_backend=legacy_20261023 \
  --checkpoint "$HF_CKPT" --checkpoint-id "$CHECKPOINT_ID" \
  --set "qwen_path=$TOKENIZER" --set "norm_stats_file=$NORM_STATS" \
  --gpu "$SERVE_GPU" --port 19000
```

Follow the [ARX X5 replay guide](../../eval/README.md#arx-x5-open-loop) using `--model LingBot_VLA --action-space joint`.

## E3 serving

Install the `open-loop` extra for Robotwin serving in either mode. It uses the bundled RGB adapter and LeRobot 0.4.2 with the versions recorded in the historical runtime. The lock explicitly overrides the LeRobot metadata bounds for Torch, torchvision, TorchCodec and datasets to match that environment, with a NumPy 1.26-compatible Rerun package for LeRobot’s visualization dependency. Depth-enabled recipes require additional depth-model components.

```bash
MODEL="$PWD/policy/LingBot_VLA"
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL UV_PROJECT_ENVIRONMENT="$MODEL/.venv-open" uv sync --locked --project "$MODEL" --python 3.12 --extra open-loop
LINGBOT_SERVE_PYTHON="$MODEL/.venv-open/bin/python"
```

Use the exact `hf_ckpt/` export at optimizer step 7,353, the paired Qwen2.5-VL processor and the original training normalization. Their locations can change when the files match the [E3 artifact record](runtime/XPolicyLab/policy/LingBot_VLA/e3-open-artifact.json).

```bash
BUNDLE=/path/to/models/LingBot_VLA/e3
MODE=closed  # Use open for held-out observation replay.

bash policy/LingBot_VLA/serve.sh "$MODE" \
  --native-python "$LINGBOT_SERVE_PYTHON" \
  --checkpoint "$BUNDLE/checkpoints/global_step_7353/hf_ckpt" \
  --checkpoint-id "$CHECKPOINT_ID" \
  --set "qwen_path=$BUNDLE/runtime/qwen_processor" \
  --set "norm_stats_file=$BUNDLE/runtime/train_norm_stats.json" \
  --gpu "$SERVE_GPU" --port 18000 --dry-run
```

Remove `--dry-run` to start the policy. The Robotwin adapter produces a 50 × 14 joint action chunk using 10 denoising steps. Connect the evaluator using `--policy-type xpolicylab --action-space joint`. Closed loop uses `--horizon 50`. Open loop consumes at most 10 actions at each replay step. See the [Few-Shot deployment guide](../../eval/README.md).

### Legacy serving

Use `serve.sh closed-legacy` for an export compatible with the bundled legacy LeRobot. The adapter first reads `lingbotvla_cli.yaml` from the original training run root and can also read a copy inside `hf_ckpt/`. Set `QWEN25_PATH` for a Qwen export or `PALIGEMMA_PATH` for a Pi0 export. Use `--set norm_stats_file=FILE` to supply the matching normalization at its relocated path.

```bash
bash policy/LingBot_VLA/serve.sh closed-legacy \
  --native-python "$LINGBOT_PYTHON" --checkpoint "$LEGACY_CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --gpu "$SERVE_GPU" --port 18000
```
