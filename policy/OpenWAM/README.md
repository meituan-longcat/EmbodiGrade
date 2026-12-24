# OpenWAM

The package contains the Apache-2.0 [OpenWAM source](runtime/OpenWAM/),
the [XPolicyLab policy adapter](runtime/XPolicyLab/), and the archived
Dual-YAM full-command conversion and training adapter. The runtime directories
record their source revisions. The training configuration uses the recorded
8-GPU, effective batch 256 setup. Archive-specific recovery receipts and
scheduler state are needed to resume an old failed run at its original cursor.

Install the model environment after preparing the project data tools. The
[native lockfile](uv.lock) selects Python 3.10 and CUDA 12.8 PyTorch wheels
for Linux x86-64. Use a compatible NVIDIA driver and CUDA toolkit if
DeepSpeed needs to compile fused kernels.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/OpenWAM --python 3.10
```

## Train

Use the published Dual-YAM or ARX X5 training split and keep the converted
formats in the run directory. Set `TRAIN_ROOT`, `EVAL_ROOT`, `RUN_DIR`,
`INITIAL_WEIGHTS`, `INITIAL_WEIGHTS_ID` and `TRAIN_GPUS`. The source
checks bind the published TRAIN metadata and keep it separate from the
held-out set. The first conversion preserves measured robot state and RGB
frames. The second binds the native full-command targets and normalization.
For ARX X5, use the real train and evaluation roots and replace `dual_yam` with
`arx_x5` in the normalization filename below.

```bash
.venv-few-shot/bin/python -m policy.common.prepare_data \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" \
  --output "$RUN_DIR/selection.json"
bash policy/OpenWAM/train.sh convert \
  --train-root "$TRAIN_ROOT" --manifest "$RUN_DIR/selection.json" --output "$RUN_DIR/native"
bash policy/OpenWAM/train.sh prepare-targets \
  --source-dataset "$RUN_DIR/native" --output-dataset "$RUN_DIR/full"
NORMALIZATION="$RUN_DIR/full/meta/robodojo_real_dual_yam_full_command_v1_normalization_stats.npy"
.venv-few-shot/bin/python -m policy.OpenWAM.receipt \
  --dataset "$RUN_DIR/full" --manifest "$RUN_DIR/selection.json" \
  --output "$RUN_DIR/receipt.json"
bash policy/OpenWAM/train.sh optimize --plan \
  --manifest "$RUN_DIR/selection.json" --dataset-receipt "$RUN_DIR/receipt.json" \
  --bind "dataset=$RUN_DIR/full" --bind "normalization=$NORMALIZATION" \
  --bind "weights=$INITIAL_WEIGHTS" --weights-id "$INITIAL_WEIGHTS_ID" \
  --gpus "$TRAIN_GPUS" --run-dir "$RUN_DIR/train"
```

Replace `--plan` with `--execute` for training. Keep the
configured schedule, data and weight identities for a resume. Add `--resume`
and `--bind "resume_state=$NATIVE_RUN"`. The native run directory holds
`config.yaml` and its completed `accel_state_step_*` subdirectories.

For a short validation, set `OPENWAM_LOCAL_VALIDATION_STOP_AFTER_UPDATES=2`
on the initial launch. Restart with `--resume`, the same training inputs
and `OPENWAM_LOCAL_VALIDATION_STOP_AFTER_UPDATES=3`. The native run's
`local_validation.json` records the new optimizer update and the checkpoint
update the restarted process restored.

For a shorter data conversion, add `--manifest-limit 8` to `convert` and
build the selection manifest and native receipt for those same TRAIN
episodes. Set `OPENWAM_LOCAL_VALIDATION_SUBSET=1` in both bounded launches.
Both launches use the same converted targets, normalization and effective
batch size. The subset must cover the validation updates within its first
loader epoch.

## Serve

### ARX X5 training checkpoints

Set `NATIVE_RUN` to the timestamped directory under `$RUN_DIR/train/output`.
Keep its configuration, tokenizer, trainer state and normalization together
with the original `$RUN_DIR/full` training data at the recorded paths.
Match the weights file's microstep to the optimizer update in
`optimizer_metrics.csv`. The first full ARX X5 epoch uses microstep 2,407
and optimizer update 301.

```bash
CHECKPOINT="$NATIVE_RUN/checkpoint_step_2407.safetensors"
NATIVE_STATS="$NATIVE_RUN/normalization_stats.npy"
bash policy/OpenWAM/serve.sh --mode open --robot arx_x5 \
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" --step 301 \
  --set "normalization_stats_path=$NATIVE_STATS" --gpu "$POLICY_GPU"
```

### Dual-YAM E3

Use the portable Dual-YAM E3 bundle. Its root contains
`checkpoint_step_58758.safetensors`, `config.yaml`, `normalization_stats.npy`,
`tokenizer/`, `run_config.json`, `trainer_state.json`, and the transfer
`artifact-manifest.json`. The optimizer step is 7,347 and the native
microstep is 58,758. Keep the artifact directory intact when relocating it.

Validate the real checkpoint header, run and optimizer metadata, normalization,
and tokenizer on CPU before starting a server. The selector reads the 2,089
BF16 tensor declarations and the recorded weight sample windows. The transfer
manifest identifies the full hashes of the smaller files. This validates the
inference bundle without opening archived raw/converted training roots or
replaying their separate prompt-revision audit.

```bash
BUNDLE=/path/to/models/OpenWAM/e3
bash policy/OpenWAM/serve.sh --verify-bundle "$BUNDLE"
CHECKPOINT="$BUNDLE/checkpoint_step_58758.safetensors"
NATIVE_STATS="$BUNDLE/normalization_stats.npy"
```

```bash
bash policy/OpenWAM/serve.sh --mode open \
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" --epoch 3 \
  --set "normalization_stats_path=$NATIVE_STATS" --gpu "$POLICY_GPU" --dry-run
```

Remove `--dry-run` to start the server. For closed loop, set
`--mode closed` and start a dedicated server process for each worker.
The evaluator uses `xpolicylab`, `ee` and a 32-step horizon. Reproducing
historical results from the isolated serving environment requires the
matching archived runtime and endpoint plan.
