# InternVLA-A1.5

This directory includes the native trainer and
XPolicyLab model adapter. The native source comes from XPolicyLab archive
`6e7ee814dab00f148f0d0baff5b9ba0d39eb7f4c`. The adapter is from revision
`0d2fc91aaf6fee6566caf3eaabd5006bb0105661`. The training wrapper and
benchmark configuration adapt the archived eight-process training entry
to explicit local inputs.

Shanghai AI Laboratory's covered components retain
[CC BY-NC-SA 4.0](runtime/XPolicyLab/policy/InternVLA_A1_5/internvla_a1_5/LICENSE).
The surrounding [XPolicyLab components](runtime/XPolicyLab/LICENSE) and
file-level third-party notices keep their original terms. Confirm the
distribution scope of the covered source, modifications, and checkpoints
before publishing a release.

## Environment

Use the shared EmbodiGrade interpreter for launch planning. For native
training and serving, prepare a separate Linux model environment with
CUDA support and FFmpeg libraries compatible with TorchCodec. From the
repository root, install the dependencies locked by this model's `uv.lock` and apply its
Transformers 5.2 model overlays.

```bash
bash policy/InternVLA_A1_5/train.sh install
```

The installer uses Python 3.11, Torch 2.10, torchvision 0.25 and CUDA 12.8
wheels. Run the wrappers with `INTERNVLA_NATIVE_PYTHON` to select another
prepared environment. Set `INTERNVLA_FFMPEG_ROOT` when using a standalone
FFmpeg distribution.

## Prepare the dataset

Use matching Dual-YAM or ARX X5 LeRobot v2.1 train and held-out exports. Run the
shared selection first, then convert the selected training episodes locally.

```bash
bash policy/InternVLA_A1_5/train.sh select \
  --train-root "$TRAIN_ROOT" --eval-root "$EVAL_ROOT" \
  --output "$RUN_DIR/selection.json"
bash policy/InternVLA_A1_5/train.sh convert \
  --train-root "$TRAIN_ROOT" --manifest "$RUN_DIR/selection.json" --run-dir "$RUN_DIR"

SELECTION="$RUN_DIR/selection.json"
DATA_ROOT="$RUN_DIR/dataset"
DATASET_RECEIPT="$DATA_ROOT/meta/embodigrade_training_receipt.json"
NORM_STATS="$DATA_ROOT/meta/stats_delta_unified_robot.json"
```

The bundled conversion adapts the archived InternVLA v2.1-to-v3 pipeline and
the archived XPolicyLab LeRobot merge helper. It retains the source episode
identity, stream-copies the three camera tracks into v3 containers, and
computes the native `unified_robot` delta statistics for 50-action windows.
The completed dataset and its receipt become available together. The
receipt binds the exact source selection to the converted dataset.

## Train

Bind the official base checkpoint at revision
`325331b52fc788a7a84419dfcb4930a43b14df1e`, Qwen3.5-2B, the FAST tokenizer,
and Wan2.2-TI2V-5B with its VAE. The model wrapper uses these local
artifacts for the trainer and keeps offline mode enabled.

```bash
bash policy/InternVLA_A1_5/train.sh --plan \
  --manifest "$SELECTION" --dataset-receipt "$DATASET_RECEIPT" \
  --bind "dataset=$DATA_ROOT" --bind "normalization=$NORM_STATS" \
  --bind "weights=$BASE_WEIGHTS" --weights-id "$BASE_WEIGHTS_ID" \
  --bind "vlm=$VLM" --bind "fast_tokenizer=$FAST_TOKENIZER" --bind "wan=$WAN_MODEL" \
  --gpus 0,1,2,3,4,5,6,7 --run-dir "$RUN_DIR"
```

Check the resolved plan before replacing `--plan` with `--execute`. The
simulation configuration uses eight ranks, microbatch 8, accumulation
8, and the 12,260-update schedule. Its E3 is optimizer update 3,678 and the
native `003678/pretrained_model` directory. The complete reference run uses
950 training episodes. Preserve its `config.json`,
`model.safetensors`, and `stats.json`. For ARX X5, set `TRAIN_ROOT=datasets/real/train` and
`EVAL_ROOT=datasets/real/eval`. The training schedule uses 1,510 updates
and saves every 151 updates.

Use the same trainer revision and recipe. Keep the saved plans in `$RUN_DIR/.launch/`.
To resume, repeat the original `--execute` command with the same run directory,
inputs and GPU list. Append `--resume --bind "resume_state=$RUN_DIR/output/checkpoints/last"`.
You can replace `last` with the latest complete checkpoint number. Training
stops if a later checkpoint would be overwritten. Keep both
`pretrained_model/` and `training_state/` inside the checkpoint. The launcher
checks the original run plan and loads the saved LeRobot training configuration,
model, optimizer, scheduler and random state.

## Serve

Supply the exact native checkpoint directory and local Qwen processor
snapshot. The open-loop profile returns 50 joint actions per request. The
closed-loop profile executes 20 actions before requesting a new chunk.

```bash
bash policy/InternVLA_A1_5/serve.sh --mode open \
  --checkpoint "$CHECKPOINT" --checkpoint-id "$CHECKPOINT_ID" \
  --set "vlm_model_name_or_path=$VLM" --gpu "$POLICY_GPU" --port 18000
```

Use `--mode closed` for closed-loop evaluation. See the
[Few-Shot evaluation commands](../../eval/README.md).
