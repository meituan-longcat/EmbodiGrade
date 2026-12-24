# Pi05

The packaged runtime includes the benchmark’s Pi05 converter, OpenPI optimizer
and XPolicyLab policy adapter. The source pins and license notices are in the
[runtime](runtime/XPolicyLab/). Install the project data tools as described
in the [training guide](../README.md). The model's Python 3.11 lock includes the
bundled OpenPI, OpenPI client and LeRobot sources for training and serving. From
the repository root, install the environment at `policy/Pi_05/.venv/`.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/Pi_05 --python 3.11
```

`bash policy/Pi_05/train.sh install` uses the same lockfile. Pass
`--native-python` to use another compatible native interpreter.

Provide matching Dual-YAM or ARX X5 training and held-out datasets, the initial Pi05 parameter
directory, and an OpenPI data root containing
`big_vision/paligemma_tokenizer.model`. Set `TRAIN_ROOT`, `EVAL_ROOT`,
`RUN_DIR`, `OPENPI_ASSETS`, `INITIAL_WEIGHTS`, `INITIAL_WEIGHTS_ID` and
`TRAIN_GPUS` to those inputs. Run from the repository root. The [training
guide](../README.md) describes lineage files, smaller device configurations
and resume.

For recorded ARX X5 demonstrations, set `TRAIN_ROOT=datasets/real/train` and
`EVAL_ROOT=datasets/real/eval`. The selector reads the robot from the training
metadata. Its default uses five demonstrations per task. The selection manifest
chooses the ARX X5 conversion and training schedule, with 301 warmup updates,
3,010 updates in total and a checkpoint every 301 updates. Both robots use
the native `dual_yam` asset name for their own training statistics. Use a separate
`RUN_DIR` for each selection.

```bash
bash policy/Pi_05/train.sh select \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" \
  --output "$RUN_DIR/selection.json"
bash policy/Pi_05/train.sh convert \
  --train-root "$TRAIN_ROOT" --manifest "$RUN_DIR/selection.json" --run-dir "$RUN_DIR"
bash policy/Pi_05/train.sh optimize \
  --manifest "$RUN_DIR/selection.json" --run-dir "$RUN_DIR" \
  --openpi-assets "$OPENPI_ASSETS" --initial-weights "$INITIAL_WEIGHTS" \
  --initial-weights-id "$INITIAL_WEIGHTS_ID" --gpus "$TRAIN_GPUS"
```

Use the saved step directory containing `params/` and
`assets/dual_yam/norm_stats.json`. The Dual-YAM E3 is step 7353. Set a
stable checkpoint ID. Use the same OpenPI data root for the tokenizer.

```bash
OPENPI_DATA_HOME="$OPENPI_ASSETS" bash policy/Pi_05/serve.sh --mode open \
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" --step "$STEP" \
  --gpu "$POLICY_GPU" --port 19000
```

For offline ARX X5 evaluation, add `--robot arx_x5` to the open-loop serving
command and use the exact checkpoint directory from the training run.

Use `--mode closed` for the [closed-loop evaluator](../../README.md#closed-loop-evaluation).
The Pi05 policy returns 50 joint actions per request. Its endpoint uses the
XPolicyLab protocol with two seven-value arm and gripper vectors per action.
