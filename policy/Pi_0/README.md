# Pi0

The packaged runtime includes the benchmark's Pi0 converter, normalization
code, native OpenPI optimizer, and XPolicyLab policy adapter. The native
training and serving pins are recorded separately in [the runtime](runtime/XPolicyLab).
Keep the [XPolicyLab license](runtime/XPolicyLab/LICENSE), the
[OpenPI license](runtime/XPolicyLab/policy/Pi_0/openpi/LICENSE), and applicable
Gemma and LeRobot notices with this source.

## Prepare and train

Set up the EmbodiGrade data environment as described in the [training guide](../README.md).
Install the model's Python 3.11 environment from the repository root. The model
lock includes the bundled OpenPI, OpenPI client and LeRobot sources for training
and serving. The environment is created at `policy/Pi_0/.venv/`.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/Pi_0 --python 3.11
```

`bash policy/Pi_0/train.sh install` uses the same lockfile. To select another
native interpreter, pass `--native-python` to the training commands or set
`PI0_NATIVE_PYTHON` for serving.

Provide matching Dual-YAM or ARX X5 training and held-out datasets, the native Pi0 initial
`params/` directory, and an OpenPI data root containing
`big_vision/paligemma_tokenizer.model`. Set `TRAIN_ROOT`, `EVAL_ROOT`, `RUN_DIR`,
`OPENPI_ASSETS`, `INITIAL_WEIGHTS`, and `INITIAL_WEIGHTS_ID` to those inputs.

For recorded ARX X5 demonstrations, set `TRAIN_ROOT=datasets/real/train` and
`EVAL_ROOT=datasets/real/eval`. The selector reads the robot from the training
metadata. Its default uses five demonstrations per task. The selection manifest
chooses the ARX X5 conversion and training schedule, with 301 warmup updates,
3,010 updates in total and a checkpoint every 301 updates. Both robots use
the native `dual_yam` asset name for their own training statistics. Use a separate
`RUN_DIR` for each selection.

```bash
bash policy/Pi_0/train.sh select \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" \
  --output "$RUN_DIR/selection.json"
bash policy/Pi_0/train.sh convert \
  --train-root "$TRAIN_ROOT" --manifest "$RUN_DIR/selection.json" --run-dir "$RUN_DIR"
bash policy/Pi_0/train.sh optimize --plan \
  --manifest "$RUN_DIR/selection.json" --run-dir "$RUN_DIR" \
  --openpi-assets "$OPENPI_ASSETS" --initial-weights "$INITIAL_WEIGHTS" \
  --initial-weights-id "$INITIAL_WEIGHTS_ID" --gpus 0,1,2,3,4,5,6,7
```

The converter checks source episode identity and preserves the native camera
videos. It computes normalization only from the selected training frames.
Remove `--plan` when ready to start the optimizer. The Dual-YAM run used a
global batch of 256, two FSDP devices per replica, and 24,510 updates.
For a bounded validation, add `--stop-after-updates 1` and provide
`--global-batch` and `--fsdp-devices` values compatible with the allocated GPUs.
Use the same arguments and add `--resume` to restore a saved optimizer state.

The historical eight-GPU run selected NCCL 2.27.3. To reproduce that runtime,
supply `--nccl-library /path/to/libnccl.so.2` from the matching installation.
The launcher sets the preload for its native process and leaves the installed
Torch and JAX dependencies intact.

The packaged entry points converted and normalized one real episode. A bounded
run on one GPU saved the first optimizer update and restored it in a fresh
process for a second update. The historical recipe uses the eight-GPU and NCCL
configuration above.

## Serve

Pi0 numbers checkpoint directories by zero-based loop index. Dual-YAM E3 is
optimizer update 7,353 and directory `7352`. Use the exact checkpoint
containing `params/` and `assets/dual_yam/norm_stats.json`.

```bash
OPENPI_DATA_HOME="$OPENPI_ASSETS" bash policy/Pi_0/serve.sh --mode open \
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" \
  --gpu "$POLICY_GPU" --port 19000
```

For offline ARX X5 evaluation, add `--robot arx_x5` to the open-loop serving
command and use the exact checkpoint directory from the training run.

Use `--mode closed` for closed-loop evaluation. The Pi0 adapter supports a
50-by-14 joint action block in either mode. See the [evaluation guide](../../eval/README.md).
