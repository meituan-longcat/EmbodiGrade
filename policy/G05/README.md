# G05 Few-Shot profile

The `train.sh` and `serve.sh` entries use the XPolicyLab adapters in
this directory and the GalaxeaVLA source included under
[`runtime/G05/`](runtime/G05/). Its source files for simulated
training and serving are based on the pinned upstream revision. The optional
visual memory variant resolves `checkpoints/g05_pretrain_mem.pt` locally.
The reference Dual-YAM profile loads the G05 base checkpoint. Obtain
the training data and weights through their authorized distribution channels.
[G0.5 Community License](runtime/G05/LICENSE-G0.5) · [NOTICE](runtime/G05/NOTICE)

## Source and artifact identities

| Component | Historical identifier |
| --- | --- |
| Native GalaxeaVLA trainer | `89f2322b4ad016e192437adc1a2c253b05bab246`. [Upstream source](https://github.com/OpenGalaxea/GalaxeaVLA) |
| Base model and processor | `OpenGalaxea/G05` at `e312be81e90c56a55bcb26b57429bd39a335b449`. [Upstream model card](https://huggingface.co/OpenGalaxea/G05) |
| Dual-YAM training archive | XPolicyLab `6e7ee814dab00f148f0d0baff5b9ba0d39eb7f4c`. [Training launcher](launch.py) · [Distributed worker](worker.py) |
| Evaluation adapter | XPolicyLab `0d2fc91aaf6fee6566caf3eaabd5006bb0105661`, `policy/G05/model.py` and `deploy.yml` |
| E3 | `step_14712.pt` and its matching native configuration, processor and action statistics |

The archived optimizer configuration uses the continuous flow-matching head
and 14D joint/gripper demonstrations. The historical eight-process run used
a global batch of 128. The archived `h800-micro4ga4` profile uses four examples
per device with four accumulation iterations. The `h20-native16` profile uses
16 examples per device with one accumulation iteration. Both save every
4,904 optimizer updates on the full 49,040-update schedule.

## Install

From the EmbodiGrade repository root, install the locked Python 3.10.16
environment for Linux x86-64 and CUDA 12.8. The lock includes the bundled
GalaxeaVLA source and XPolicyLab adapter and installs them together into
`policy/G05/.venv/`.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/G05 --python 3.10.16
```

The command clears inherited package-index overrides so uv uses the sources in
the model project. Set `G05_PYTHON` to use an existing compatible native environment. The
serving launcher uses the public Few-Shot environment for its control process
and `G05_PYTHON` or the model's installed interpreter to load the policy.

## Prepare the historical training inputs

Set `TRAIN_ROOT=datasets/sim/train` for 950 Dual-YAM demonstrations or `TRAIN_ROOT=datasets/real/train` for 210 ARX X5 demonstrations. Preserve the original order. The ARX X5 schedule uses 6,040 updates and saves every 604 updates. The preparer verifies the complete split directly and does not take a K-shot selection file.

Set `G05_SNAPSHOT` to the local [OpenGalaxea/G05 snapshot](https://huggingface.co/OpenGalaxea/G05/tree/e312be81e90c56a55bcb26b57429bd39a335b449). Obtain `g05-base/checkpoints/model_state_dict.pt`, `g05-robotwin20/.hydra/config.yaml`, `action_tokenizer.pt` and `qwen3_5_2b_base_processor/` from that revision. The [input manifest](training_inputs.json) lists the exact file hashes. The preparer builds the sidecar manifest after verifying them.

```bash
TRAIN_ROOT=datasets/sim/train
PREPARED="$PWD/work_dirs/g05-data"
export G05_PYTHON="${G05_PYTHON:-$PWD/policy/G05/.venv/bin/python}"
"$G05_PYTHON" policy/G05/prepare.py \
  --train-root "$TRAIN_ROOT" --assets "$G05_SNAPSHOT" --output "$PREPARED"

G05_ASSETS="$PREPARED/assets"
G05_RAW="$PREPARED/raw"
G05_DATA="$PREPARED/data"
```

The released split omits the original correction record. The input manifest retains the relevant fields and SHA-256 of the original acceptance record for the corrected prompts. The release fingerprint binds that comparison to the four required metadata files, every Parquet file and the ordered byte sizes of all 2,850 videos. Video sizes do not detect same-size changes. The preparer checks this fingerprint before attaching the archived evidence to a separate raw view. Modified or repacked inputs that change the fingerprint require independent validation.

The native CPU pipeline rebuilds the Arrow cache and full training statistics, verifies frame and task assignments for every episode, and samples RGB processing and collation including all ten corrected episodes. Use an unused `PREPARED` directory for each attempt. The output links to the snapshot and original videos, so keep them available. To relocate the inputs, rerun preparation on the new host with the same snapshot and export. A failed build cannot be used for training.

## Train

For a relocatable training bundle, the raw and converted receipts can use
bundle-relative `destination` values. The converted receipts repeat the
raw `destination` as `source_raw`. Their Arrow file paths include the converted
`destination` and its `hf_datasets_cache/` directory. Keep the dataset directories
in `dual_yam_input_contract.yaml` relative to the converted data root and under
`dataset_view_hf36/`. The launcher opens files under `G05_RAW` and `G05_DATA`.

```bash
run_dir="$PWD/work_dirs/g05-train"
bash policy/G05/train.sh --assets "$G05_ASSETS" --data "$G05_DATA" \
  --raw "$G05_RAW" --output "$run_dir" --profile h800-micro4ga4 \
  --config-only "$PWD/work_dirs/g05-plan.yaml"
```

Omit `--config-only` to launch training with the validated native setup.

For full ARX X5 training, use `--profile h20-native16` on GPUs that fit
16 samples each. The ARX split ends with an incomplete accumulation group
under `h800-micro4ga4`. That profile works for the short ARX checks below,
which stop before the last group and skip the full run's 604-step warmup.
Both profiles use a global batch of 128.

For a bounded training check, add `--phase probe` to save the complete native
checkpoint at `checkpoints/step_2.pt`. Start a fresh output directory with
`--phase reload --resume <probe-output>/checkpoints/step_2.pt` to restore the
model and optimizer and run one more update.

For a single-node run, `G05_NCCL_FILE_STORE` optionally binds the NCCL process
group to a FileStore. Use an unused absolute path in node-local scratch for
each invocation, including the reload.

## Serve

Point `G05_E3` to the historical E3 directory. Keep the checkpoint and the
paired Hydra configuration, processor, tokenizer and normalization files in
their native layout.

```bash
export G05_PROCESSOR="$G05_E3/hf_processor"
export G05_TOKENIZER="$G05_E3/action_tokenizer.pt"
export G05_STATISTICS="$G05_E3/native_statistics.json"
bash policy/G05/serve.sh --mode open \
  --checkpoint "$G05_E3/checkpoints/step_14712.pt" --checkpoint-id g05-e3-14712 \
  --epoch 3 --gpu 0 --port 18000 --dry-run
```

Remove `--dry-run` to start serving. Choose `--mode closed` for closed-loop
evaluation. Both modes use XPolicyLab and return a 16-by-14 joint action block.
If FlashAttention fails to compile for the serving GPU, pass
`--set vision_attention_backend=sdpa` to select the bundled PyTorch SDPA path.
Record the selected backend with the evaluation results.

## Evaluate

With the matching policy mode running on port 18000, use the open-loop command
with the evaluation split, or use the PhysX command after installing the
[simulation environment](../../README.md#installation).

```bash
bash eval/open_loop.sh --dataset datasets/sim/eval --policy-type xpolicylab \
  --policy 127.0.0.1:18000 --action-space joint --max-episodes 1 \
  --output work_dirs/g05-open-smoke

bash eval/close_loop.sh --task sim --policy-type xpolicylab \
  --policy 127.0.0.1:18000 --action-space joint --horizon 16 \
  --gpus 0 --simulation-seed 0 --task-items 1057 --max-trials 1 \
  --output work_dirs/g05-closed-smoke
```
