# VPP2

VPP2 trains on Dual-YAM or ARX X5 absolute EE16 commands at 30 Hz. This model directory includes the native training code, a converter for the benchmark's demonstration selection, and the XPolicyLab adapter for open-loop or closed-loop serving. Install the model environment separately from the PhysX environment used by the evaluator.

## Install the model environment

The [native lockfile](uv.lock) selects Python 3.10 and CUDA 12.8 PyTorch
wheels for Linux x86-64. Install FFmpeg for conversion and use a compatible
NVIDIA driver. Run this from the repository root.

```bash
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project policy/VPP2 --python 3.10
export NATIVE_PYTHON="$PWD/policy/VPP2/.venv/bin/python"
```

The benchmark evaluator and generic launch receipt utilities use the shared
Few-Shot environment. Use `EMBODIGRADE_PYTHON` to select a different interpreter
for those utilities.

## Prepare data and train

Use the shared selection command with disjoint LeRobot v2.1 train and held-out exports. The VPP2 converter reads their native EE16 fields, produces synchronized 416 × 240 video and action/state Parquet, and computes statistics from the selected training episodes. Use the matching tokenizer and UMT5 assets to fill the text-embedding cache.

```bash
export SELECTION="$PWD/work_dirs/vpp2-selection.json"
export DATASET="$PWD/work_dirs/vpp2-data"
export WAN_ROOT=/path/to/authorized/Wan2.1-I2V-14B-480P

.venv-few-shot/bin/python -m policy.common.prepare_data \
  --train-root datasets/sim/train --eval-root datasets/sim/eval \
  --shots 10 --sampling-seed 0 --output "$SELECTION"
"$NATIVE_PYTHON" policy/VPP2/prepare.py \
  --source datasets/sim/train --manifest "$SELECTION" --output "$DATASET"
"$NATIVE_PYTHON" -m vpp2.cli text-cache --data "$DATASET" --wan "$WAN_ROOT" --device cuda
```

Use the VPP2 video and Action2B initial weights and record their immutable pair identifier. For a fresh run, leave `VPP2_INITIAL_STATE` unset.

```bash
export VIDEO_WEIGHTS=/path/to/robodojo_his10k.pt
export ACTION_WEIGHTS=/path/to/action2b_from_his10k.pt
export WEIGHTS_ID=your-verified-initializer-pair-id
export RUN_DIR="$PWD/work_dirs/vpp2-train"
export TRAIN_GPUS=0,1,2,3,4,5,6,7
export TRAIN_NODES=4
export TRAIN_NODE_RANK=0
export TRAIN_MASTER_ADDR=your-training-master
export TRAIN_MASTER_PORT=29500

bash policy/VPP2/train.sh --plan
# Once the reviewed configuration and GPU reservation are ready, on each rank:
bash policy/VPP2/train.sh --execute
```

Assign distinct node ranks and use the same output path and master address on every node. The archived recipe uses 32 GPUs, batch 3 per GPU and accumulation 3 for global batch 288. It uses 500 warmup updates and a 6,540-step stop. Check `output/checkpoints/` and the native completion records. Use the bundled native `vpp2.cli export` command to produce paired policy files at the saved step.

### Resume a training run

Set `VPP2_INITIAL_STATE` to a complete state directory from the previous run, including `trainer_state.json` and the optimizer shards. Use a fresh `RUN_DIR` for the continuation and keep the same dataset, weight identities and distributed settings on every node. A weights-only `.pt` file cannot restore the optimizer or step counter.

```bash
unset VPP2_REAL_INIT
export VPP2_INITIAL_STATE="$RUN_DIR/output/checkpoints/state/step_005000"
export RUN_DIR="$PWD/work_dirs/vpp2-continued"
bash policy/VPP2/train.sh --plan
bash policy/VPP2/train.sh --execute
```

Replace `step_005000` with your saved step. The historical final stage used step 5,000.

### ARX X5 training

Select from `datasets/real/train` and `datasets/real/eval` with `--shots 5`, pass the same training root to the converter, then build the text cache. Use fresh selection, dataset and run paths. To reproduce the real recipe's first-epoch initializer from the video and Action2B weights, run this once on one eight-GPU host.

```bash
E1="$PWD/work_dirs/vpp2-real-e1"
PYTHON_BIN="$NATIVE_PYTHON" VPP2_ZERO_STAGE=2 NNODES=1 NPROC_PER_NODE=8 \
  bash policy/VPP2/runtime/VPP2/scripts/train.sh --config "$PWD/policy/VPP2/sim.yaml" \
    "paths.wan=$WAN_ROOT" "paths.data=$DATASET" "paths.video_init=$VIDEO_WEIGHTS" \
    "paths.action_init=$ACTION_WEIGHTS" "output_dir=$E1" gradient_accumulation_steps=12 \
    num_workers=8 num_epochs=3 max_steps=807 warmup_steps=500 stop_after_steps=269
export VPP2_REAL_INIT="$E1/checkpoints/weights/step_000269.pt"
export TRAIN_NODES=2
```

On each of two eight-GPU hosts, set the same `VPP2_REAL_INIT`, record its identity in `WEIGHTS_ID` alongside the base weights, and use the launch commands above. The real recipe starts a fresh optimizer, accumulates six batches per GPU, uses ZeRO-2 CPU optimizer offload and stops at update 807 of a 2,690-step schedule. For full-state recovery, unset `VPP2_REAL_INIT` and set `VPP2_INITIAL_STATE` to a completed `checkpoints/state/step_*` directory from that run.

## Serve and evaluate

Provide the trained `action.pt` plus its matching `video.pt` and `dataset_stats.json`. The historical E3 optimizer step is 6,540. The native endpoint uses stride 25 and 32 returned actions for open loop, and stride 1 and 24 actions for closed loop. Use one dedicated service per closed-loop worker.

```bash
bash policy/VPP2/serve.sh --native-python "$NATIVE_PYTHON" --mode open \
  --checkpoint /path/to/e3/checkpoint_bundle/action.pt --checkpoint-id your-verified-id \
  --wan-root /path/to/e3/wan_480p --gpu 0 --port 18000 --dry-run
```

Inspect the plan, then run the same command without `--dry-run`. Start
`eval/open_loop.sh` with policy type `xpolicylab`, action space `ee`, and
`--vpp2-dense-history` to replay the intervening expert observations. For
closed-loop evaluation serve with `--mode closed`, set the evaluator horizon to
24, and use `eval/close_loop.sh --task sim`.

The bundled adapter was exercised with E3 weights in both modes. A bounded
eight-GPU SFT run used ZeRO-2 CPU optimizer offload to save complete training
state after update 1, then restored it in a fresh process and saved the model
after update 2. The adapter source is recorded in [model registry](../configs/models.json).

## Provenance

The core source is pinned in [model registry](../configs/models.json), with the original local training overlay files and [hashes](runtime/VPP2/LOCAL_OVERLAY.sha256). The repository's simulation configuration removes machine-specific paths from the archived run, whose original config SHA-256 is `c779afc88fd71988d5c9ae35c143545341ab147459653364cc7e87604d017099`. Its local resume record and the registry's final continuation state identify distinct stages.

The v2.1 converter reuses the historical 30 Hz EE16 conversion source (SHA-256 `ea464063f399529199687a0366401248f2757e131bf3d721d2cf00d00777a297`) with the EmbodiGrade selection format and the simulation run's 416 × 240 output. Preserve the original [VPP2 notices](runtime/VPP2/THIRD_PARTY_NOTICES.md) and [XPolicyLab license](runtime/XPolicyLab/LICENSE). Data, model weights and simulator assets carry their own terms.
