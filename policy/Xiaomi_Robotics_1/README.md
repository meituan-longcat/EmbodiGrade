# Xiaomi Robotics 1

This package runs the native XR1 MiBot trainer and policy adapter with the Dual-YAM or ARX X5 EE16 layout. The historical preset uses one eight-GPU machine, bf16, DeepSpeed and the identity EEF reframe.

## Install

Prepare the shared Few-Shot environment and install the bundled XR1
[native lockfile](uv.lock). It selects Python 3.12 and CUDA 12.8 PyTorch
wheels for Linux x86-64. The launcher loads the bundled XPolicyLab adapter
from source and uses the OpenCV distribution required by MMEngine.

```bash
MODEL="$PWD/policy/Xiaomi_Robotics_1"
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project "$MODEL" --python 3.12
```

Install a CUDA 12.8 toolkit and a compatible C++ compiler for DeepSpeed fused optimizer builds. Set `CUDA_HOME`, `CC` and `CXX` if they use nondefault locations. Set `XIAOMI_PYTHON` when using a matching prebuilt environment.

## Train

Place the official Xiaomi-Robotics-1-5B local initializer snapshot under `native_hf_pretrain/`, with `model_states.pt` and the Hugging Face download metadata for revision `ee21d524b5c52ac961d941e1bc7d6d92836c3d5e`. Keep a local Qwen3-VL-4B-Instruct processor snapshot. The trainer checks the file size, revision and recorded ETag. Download the file with its metadata and keep the hidden `.cache/huggingface/` directory when moving it.

```bash
hf download XiaomiRobotics/Xiaomi-Robotics-1-5B model_states.pt \
  --revision ee21d524b5c52ac961d941e1bc7d6d92836c3d5e \
  --local-dir "$PWD/native_hf_pretrain"
```

Select the demonstrations with the shared leakage-checked command. The conversion retains the original RGB videos by path, pairs measured state and commanded EEF at the same timestamp, and computes native XR1 normalization exclusively from the selection.

```bash
TRAIN_ROOT=datasets/sim/train
EVAL_ROOT=datasets/sim/eval
MANIFEST="$PWD/work_dirs/xiaomi-selection.json"
DATASET="$PWD/work_dirs/xiaomi-native-data"
.venv-few-shot/bin/python -m policy.common.prepare_data --train-root "$TRAIN_ROOT" \
  --eval-root "$EVAL_ROOT" --sampling-seed 0 --output "$MANIFEST"
"$MODEL/.venv/bin/python" "$MODEL/convert.py" --train-root "$TRAIN_ROOT" \
  --manifest "$MANIFEST" --output "$DATASET"
```

The simulation run uses 950 episodes and 627,702 frames. Use absolute paths to the initial weight file and processor. The launch preserves the historical scheduler and the full 24,519 updates plus the final 156-sample tail update.

```bash
INITIAL="$PWD/native_hf_pretrain/model_states.pt"
QWEN=/path/to/qwen3-vl-4b-instruct
RUN_DIR="$PWD/work_dirs/xiaomi-run"

args=(
  --manifest "$MANIFEST" --dataset-receipt "$DATASET/native_dataset.json"
  --run-dir "$RUN_DIR" --gpus 0,1,2,3,4,5,6,7
  --weights-id "XiaomiRobotics/Xiaomi-Robotics-1-5B@ee21d524b5c52ac961d941e1bc7d6d92836c3d5e"
  --bind "dataset=$DATASET" --bind "config=$DATASET/config/data/dual_yam_sim_train.yaml"
  --bind "weights=$INITIAL" --bind "qwen=$QWEN"
)
bash "$MODEL/train.sh" --plan "${args[@]}"
bash "$MODEL/train.sh" --execute "${args[@]}"
```

For ARX X5, set `TRAIN_ROOT=datasets/real/train` and `EVAL_ROOT=datasets/real/eval` before selecting. Bind `config=$DATASET/config/data/arx_x5_train.yaml` in the launch command. This schedule uses 3,016 full updates and a final batch of 214 samples.

Resume from the latest durable epoch or the saved full-phase bridge with the same command and `--resume`. Match the original inputs and run directory. The simulation E3 checkpoint is `$RUN_DIR/output/project_xr1/dual_yam/epoch_03_step_00007356.ckpt`.

Set a fresh run directory in `args` before running a short training job and restarting from its saved state.

```bash
EMBODIGRADE_STOP_AFTER_UPDATES=2 bash "$MODEL/train.sh" --execute "${args[@]}"
EMBODIGRADE_STOP_AFTER_UPDATES=3 bash "$MODEL/train.sh" --execute --resume "${args[@]}"
```

Both commands use the formal eight-GPU training configuration and stop at the specified optimizer update. This run directory is reserved for validation checkpoints.

## Serve

Keep the exact epoch directory inside its run hierarchy, together with `config.py`, `config.yaml` and the original training contract JSON at the run root. Keep the checkpoint's own `xpolicy_exact_checkpoint.json` and rank-0 model state shard. Use the exact saved epoch directory with the matching step and an immutable checkpoint ID.

```bash
bash "$MODEL/serve.sh" --mode closed --epoch 3 --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --set "vlm_processor_path=$QWEN" \
  --gpu 0 --host 127.0.0.1 --port 18000
```

Use `--dry-run` to inspect the serving plan. Both modes use XPolicyLab, EE16 and a 30-action chunk. For closed-loop evaluation supply the auxiliary joints from the environment.

```bash
export EVA_CLIENT_EXTRA_STATE=left_arm_joint_state:0:6,right_arm_joint_state:7:13
```

## Source

The bundled XPolicyLab server and Xiaomi serving adapter come from revision `2a604da9c8098038c5b4cfc571cef3a97a0ec2b9`, under the [XPolicyLab Apache-2.0 license](runtime/XPolicyLab/LICENSE). The original exact-epoch trainer, conversion, and normalization math come from archive `6e7ee814dab00f148f0d0baff5b9ba0d39eb7f4c`. The [XR1 source license](runtime/XPolicyLab/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/LICENSE) is retained. The training entry resolves repository-local sources and accepts EmbodiGrade selection receipts.
