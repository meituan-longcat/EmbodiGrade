#!/usr/bin/env bash
set -euo pipefail

config=$1 dataset=$2 weights=$3 qwen=$4 output=$5
nodes=$6 devices=$7 node_rank=$8 master_addr=$9 master_port=${10}
shift 10
if [[ "$nodes" != 1 || "$devices" != 8 || "$node_rank" != 0 ]]; then
  printf '%s\n' "The Xiaomi exact-epoch recipe requires one eight-GPU node." >&2
  exit 2
fi
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --resume ) ]]; then
  printf '%s\n' "Unexpected native XR1 arguments" >&2
  exit 2
fi

xr1=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
xpl=$(cd -- "$xr1/../../../.." && pwd)
export PYTHONPATH="$xr1:$xpl"
export MIBOT_VLM_PROCESSOR_PATH="$qwen"
export MLP_WORKER_NUM="$nodes"
export WANDB_DIR="$output"
cd -- "$xr1"
state_args=(--dataset "$dataset" --weights "$weights" --output "$output")
state=$(python embodigrade_train_state.py "${state_args[@]}" "$@")
IFS=$'\t' read -r phase completed checkpoint robot warmup full_steps final_step tail_batch tail_samples <<< "$state"

common_args=(
  --config-dir "$(dirname -- "$config")/.."
  "data=$(basename -- "$config" .yaml)"
  "trainer.project=xr1"
  "trainer.exp_name=$robot"
  "trainer.default_root_dir=$output"
  "trainer.seed=42"
  "trainer.save_interval=0"
  "model.params.pretrained=$weights"
  "model.params.model.async_train=true"
  "hydra.run.dir=$output/hydra/rank_\${oc.env:RANK,0}"
  "+data.params.train_datasets.exact_epochs=10"
  "+data.params.train_datasets.gradient_accumulation_steps=4"
  "trainer.accumulate_grad_batches=4"
  "trainer.scheduler.params.num_training_steps=60000"
  "trainer.scheduler.params.num_warmup_steps=$warmup"
  "+trainer.enable_checkpointing=false"
)
launch() {
  python -m torch.distributed.run --nproc_per_node="$devices" \
    --master_addr="$master_addr" --master_port="$master_port" tools/train.py \
    "${common_args[@]}" "$@"
}

if [[ "$phase" == full ]]; then
  launch "+data.params.train_datasets.exact_phase=full" \
    "+data.params.train_datasets.completed_full_steps=$completed" \
    "trainer.max_steps=$full_steps" "trainer.ckpt_path=$checkpoint"
  state=$(python embodigrade_train_state.py "${state_args[@]}" --resume)
  IFS=$'\t' read -r phase completed checkpoint robot warmup full_steps final_step tail_batch tail_samples <<< "$state"
fi
if [[ "$phase" == tail ]]; then
  launch "+data.params.train_datasets.exact_phase=tail" \
    "+data.params.train_datasets.completed_full_steps=$completed" \
    "+data.params.train_datasets.exact_tail_batch_size=$tail_batch" \
    "+model.params.exact_tail_total_samples=$tail_samples" \
    "trainer.max_steps=$final_step" "trainer.ckpt_path=$checkpoint"
  state=$(python embodigrade_train_state.py "${state_args[@]}" --resume)
  IFS=$'\t' read -r phase completed checkpoint robot warmup full_steps final_step tail_batch tail_samples <<< "$state"
fi
if [[ "$phase" == validation_complete ]]; then
  printf 'Native validation reached step %s and saved %s\n' "$completed" "$checkpoint"
elif [[ "$phase" != complete ]]; then
  printf 'Native run stopped in phase %s, current step %s\n' "$phase" "$completed" >&2
  exit 1
else
  printf 'Native run reached step %s and saved %s\n' "$completed" "$checkpoint"
fi
