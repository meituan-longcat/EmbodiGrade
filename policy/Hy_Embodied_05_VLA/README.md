# Hy-Embodied-0.5-VLA

The model uses Dual-YAM or ARX X5 EE16 commands, the native Hy-VLA UMI transforms and three RGB cameras. The training and serving entry points use the model and adapter bundled under `runtime/XPolicyLab`. This package expects locally prepared data, initial weights and deployment weights.

## Install

From the EmbodiGrade root, set up its lightweight Python 3.12 environment as described in the Few-Shot README. Then install the separate CUDA policy environment.

```bash
MODEL="$PWD/policy/Hy_Embodied_05_VLA"
env -u UV_DEFAULT_INDEX -u UV_INDEX_URL uv sync --locked --project "$MODEL" --python 3.12
```

The lock keeps the archived Transformers 4.57.0 pin. PyPI marks that release as yanked.

Use a driver compatible with the pinned CUDA PyTorch and FlashAttention wheels. Set `HY_PYTHON` only when using another matching policy environment.

## Train

Create a selection manifest using the shared `python -m policy.common.prepare_data` entry with separate train and held-out roots. Use the native model environment to convert the selected train episodes into HDF5 and compute the original TRAIN-only UMI normalization.

```bash
TRAIN_ROOT=datasets/sim/train
EVAL_ROOT=datasets/sim/eval
MANIFEST="$PWD/work_dirs/hy-selection.json"
DATASET="$PWD/work_dirs/hy-native-data"

.venv-few-shot/bin/python -m policy.common.prepare_data --train-root "$TRAIN_ROOT" \
  --eval-root "$EVAL_ROOT" --sampling-seed 0 --output "$MANIFEST"
"$MODEL/.venv/bin/python" "$MODEL/convert.py" \
  --train-root "$TRAIN_ROOT" --manifest "$MANIFEST" --output "$DATASET"
```

Set the initial weights to the original Tencent Hy-Embodied-0.5-VLA UMI model at revision `3f53d1f8d2bc587c523cfdc9f1041ceee42c2524`. Set `BACKBONE` to the matching local Hy-Embodied-0.5 VLM snapshot. Use the registered 16-GPU topology. The example assumes two eight-GPU nodes, a shared run directory and a reachable rendezvous host. Set `NODE_RANK` separately on each node before running.

```bash
INITIAL=/path/to/hy-vla-umi
BACKBONE=/path/to/hy-embodied-vlm
RUN_DIR="$PWD/work_dirs/hy-run"
args=(
  --manifest "$MANIFEST" --dataset-receipt "$DATASET/native_dataset.json"
  --run-dir "$RUN_DIR" --gpus 0,1,2,3,4,5,6,7 --nodes 2
  --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500
  --weights-id "tencent/Hy-Embodied-0.5-VLA-UMI@3f53d1f8d2bc587c523cfdc9f1041ceee42c2524"
  --bind "dataset=$DATASET" --bind "normalization=$DATASET/norm_stats.pkl"
  --bind "weights=$INITIAL" --bind "backbone=$BACKBONE"
)
```

The default simulation recipe saves model weights only. To resume simulation training later, enable optimizer checkpoints **before the first launch**. Make one recipe copy on shared storage and use it on every node. Skip this step for ARX X5, which already saves training state.

```bash
mkdir -p "$RUN_DIR"
.venv-few-shot/bin/python - "$MODEL/recipe.json" "$RUN_DIR/recipe.json" <<'PYTHON'
import json
import sys
from pathlib import Path

recipe = json.loads(Path(sys.argv[1]).read_text())
recipe["parameters"]["dual_yam"]["save_state"] = "true"
Path(sys.argv[2]).write_text(json.dumps(recipe, indent=2) + "\n")
PYTHON
args+=(--recipe "$RUN_DIR/recipe.json")
```

Review the plan and launch on each node.

```bash
bash "$MODEL/train.sh" --plan "${args[@]}"
bash "$MODEL/train.sh" --execute "${args[@]}"
```

The simulation recipe runs 49,040 optimizer updates and saves every 4,904. The native save label is zero-based. The checkpoint at E3 is `output/14711/model/` and pairs with the conversion's `norm_stats.pkl`. Keep the requested evaluation checkpoints before normal training checkpoint rotation.

For ARX X5, use `datasets/real/train` and `datasets/real/eval` with separate output paths. The selector defaults to five demonstrations per task. This recipe uses 6,040 updates, saves every 604 and retains the training state.

### Resume training

Keep the same trainer revision, recipe and training arguments. Preserve
`$RUN_DIR/.launch/` with its saved plans,
`base.yaml` and `wandb_run_info.json` in `$RUN_DIR/output/` and the complete
`model/` and `state/` directories under the saved step. The first epoch ends
at label `4903` for simulation and `603` for ARX X5. To resume from a later
checkpoint, set `STEP` to its directory name.

```bash
STEP=4903  # Use 603 for the first ARX X5 epoch.
bash "$MODEL/train.sh" --execute "${args[@]}" --resume \
  --bind "resume_state=$RUN_DIR/output/$STEP"
```

## Serve

Set `CHECKPOINT` to an exact saved `model/` directory and `NORMALIZATION` to its matching training statistics. For a fresh SFT run use its own dataset's file. For an archived E3 run use its archived statistics. Set an immutable `CHECKPOINT_ID`. Preview the serve command with `--dry-run` and then rerun it to start the service.

```bash
bash "$MODEL/serve.sh" --mode open --checkpoint "$CHECKPOINT" \
  --checkpoint-id "$CHECKPOINT_ID" --set "norm_path=$NORMALIZATION" \
  --gpu 0 --host 127.0.0.1 --port 18000
```

Use `--mode closed` for closed-loop evaluation. The endpoint uses XPolicyLab and EE16. Open loop returns 25 actions per request. Closed loop executes 10 actions per request and keeps the archived observation history cadence. Use the Few-Shot evaluator with the same mode and policy identity.

## Source

The bundled protocol and policy adapter come from XPolicyLab revision `2a604da9c8098038c5b4cfc571cef3a97a0ec2b9`, licensed under [Apache-2.0](runtime/XPolicyLab/LICENSE). The native Hy-VLA source retains the [Tencent notice and Apache-2.0 license](runtime/XPolicyLab/policy/Hy_Embodied_05_VLA/native_hy/LICENSE) and the [archived source provenance](runtime/XPolicyLab/policy/Hy_Embodied_05_VLA/native_hy/PROVENANCE.md). The conversion core comes from XPolicyLab archive `6e7ee814dab00f148f0d0baff5b9ba0d39eb7f4c`. Its inputs and receipts follow the EmbodiGrade selection contract.
