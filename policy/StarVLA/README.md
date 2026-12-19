# StarVLA

This model package includes the native StarVLA trainer, open-loop in-process policy, closed-loop sidecar, and XPolicyLab adapter. Both the native source and adapter come from XPolicyLab revision `0d2fc91aaf6fee6566caf3eaabd5006bb0105661`. The copied runtime carries its original [StarVLA MIT license](runtime/XPolicyLab/policy/starVLA/source_starvla/LICENSE) and [XPolicyLab Apache 2.0 license](runtime/XPolicyLab/LICENSE). The sidecar adds a configurable bind address with a loopback default.

The training YAML and converter are included. Supply the initial Qwen3-VL
weights for training and a learned checkpoint for evaluation. The E3 checkpoint
was evaluated in both modes. A bounded eight-GPU SFT run saved update 2 and
resumed the optimizer, scheduler and data loader in a new process for update 3.

## Environment

Use the shared Few-Shot interpreter for the launchers. Install the
[native lockfile](uv.lock) from the repository root for training and serving.
It selects Python 3.10 and CUDA 12.4 PyTorch wheels for Linux x86-64.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/StarVLA --python 3.10
STARVLA_PYTHON="$PWD/policy/StarVLA/.venv/bin/python"
```

Use a compatible NVIDIA driver. The lock retains the native requirements'
exact Transformers 4.57.0 pin. PyPI marks that release as yanked. The lock
uses EVA-Decord for `decord` and websocket-client for `websocket`, with one
distribution per import.
The bundled training recipe uses SDPA.
If a checkpoint selects FlashAttention, provide a build matching the
checkpoint, PyTorch and GPU.

## Prepare the training view

Run [demonstration selection](../README.md#select-the-demonstrations) on the separate training and evaluation exports. Use the resulting `SELECTION`, the same `TRAIN_ROOT`, the shared Few-Shot Python 3.12 environment and a fresh output directory.

```bash
PREPARED="$PWD/work_dirs/starvla-data"
.venv-few-shot/bin/python -m policy.StarVLA.prepare \
  --train-root "$TRAIN_ROOT" --manifest "$SELECTION" --output "$PREPARED"

DATASET_RECEIPT="$PREPARED/native_dataset.json"
DATA_ROOT="$PREPARED/dataset"
TRAIN_CONFIG="$PWD/policy/StarVLA/train.yaml"
```

The converter checks the selected prompts and joint trajectories, compacts indices, and writes `meta/modality.json` for the 14D absolute joint data and three cameras. The receipt identifies the selection, Parquet, metadata and video bytes. By default the view links to the original videos. Add `--copy-videos` for a standalone copy. Keep the output writable so the StarVLA loader can compute its training statistics and step index on first use.

Pass `$PREPARED/dataset` as `DATA_ROOT`. The native data mix resolves the child directory containing `meta/modality.json`. The simulation schedule assumes 950 episodes and 627,702 frames. For ARX X5, use the real selection of 210 episodes and 77,231 frames. The launcher selects 6,040 updates with a checkpoint every 604 updates.

## Train

Set `BASE_WEIGHTS` to the local [Qwen3-VL-4B-Instruct snapshot](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17). The [portable YAML](train.yaml) keeps the archived model and optimizer settings. The output subdirectory is `dual-yam-joint` for simulation and `arx-x5-joint` for real data. For a resume, use the original YAML from the first launch so the configuration digest and output path match. The launcher binds local paths, sets accumulation to 2 and keeps experiment logging offline.

```bash
BASE_WEIGHTS_ID=Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17
RUN_DIR="$PWD/work_dirs/starvla-train"
bash policy/StarVLA/train.sh --plan \
  --native-python "$STARVLA_PYTHON" --gpus 0,1,2,3,4,5,6,7 \
  --manifest "$SELECTION" --dataset-receipt "$DATASET_RECEIPT" \
  --bind "dataset=$DATA_ROOT" --bind "config=$TRAIN_CONFIG" \
  --bind "weights=$BASE_WEIGHTS" --weights-id "$BASE_WEIGHTS_ID" \
  --run-dir "$RUN_DIR"
```

Verify the expanded training plan, then replace `--plan` with `--execute` to launch the referenced eight-GPU recipe. The historical simulation E3 is optimizer update 14,712, stored in `steps_14712_pytorch_model.pt`.

To verify a bounded training run, use a fresh run directory and set
`STARVLA_VALIDATION_STOP_AFTER_UPDATES=2` on the `--execute` launch.
Restart the same command with `--resume` and
`STARVLA_VALIDATION_STOP_AFTER_UPDATES=3`. Keep the same recipe, data, GPU
list and run directory across the two launches. Each completed
`validation-state/steps_*` directory records the saved optimizer update,
learning-rate scheduler state and consumed training batches.
The locked PyTorch 2.6.0 CUDA 12.4 wheels do not support the RTX 6000D (SM 12.0).
The bounded check on that GPU used a separate compatible environment
and `--recipe` with a copy of
`recipe.json` that sets `--datasets.vla_data.per_device_batch_size` to `2`
and `ACCELERATE_GRADIENT_ACCUMULATION_STEPS` to `8` in `env`.
Both phases used the same effective batch size of 128.

## Serve and evaluate

Give the launcher the exact StarVLA weights file in its native `checkpoints/` directory. Keep the associated `config.yaml`, `config.full.yaml`, and `dataset_statistics.json`. For a relocated E3 bundle, set `STARVLA_BASE_VLM` to the local Qwen3-VL-4B-Instruct snapshot. The in-process policy and the closed-loop sidecar both inherit this setting from their serving shells. For a dry run, append `--dry-run`.

```bash
export STARVLA_BASE_VLM=/path/to/qwen3-vl-4b-instruct

bash policy/StarVLA/serve.sh --mode open \
  --native-python "$STARVLA_PYTHON" --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --gpu "$SERVE_GPU" --port 18000
```

For closed loop, first start the native sidecar for the same checkpoint in a separate process. The adapter uses the same action block contract with a 16-step execution horizon.

```bash
CUDA_VISIBLE_DEVICES="$SERVE_GPU" bash policy/StarVLA/serve.sh sidecar \
  "$STARVLA_PYTHON" "$CHECKPOINT" --port 18001

bash policy/StarVLA/serve.sh --mode closed \
  --native-python "$STARVLA_PYTHON" --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --gpu "$SERVE_GPU" --port 18000 \
  --set starvla_server_host=127.0.0.1 --set starvla_server_port=18001
```

Point the [Few-Shot evaluators](../../eval/README.md) at the adapter port with `--action-space joint`. The native open-loop action block is 50 by 14.
