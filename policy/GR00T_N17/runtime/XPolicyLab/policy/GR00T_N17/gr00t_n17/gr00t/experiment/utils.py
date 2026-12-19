# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from pathlib import Path
import shutil

import torch.distributed as dist

from transformers import TrainerCallback
from transformers.trainer_callback import TrainerControl, TrainerState
from transformers.training_args import TrainingArguments


class CheckpointFormatCallback(TrainerCallback):
    """This callback format checkpoint to make them standalone. For now, it copies all config
    files to /checkpoint-{step}/experiment_cfg/:
    - conf.yaml
    - initial_actions.npz
    - metadata.json
    """

    def __init__(
        self,
        run_name: str,
        exp_cfg_dir: Path | None = None,
        processor_dir: Path | None = None,
    ):
        """
        Args:
            run_name: Name of the experiment run
            exp_cfg_dir: Path to the directory containing all experiment metadata
        """
        self.exp_cfg_dir = exp_cfg_dir
        self.processor_dir = processor_dir

    def on_save(self, args, state, control, **kwargs):
        """Called after the trainer saves a checkpoint."""
        if state.is_world_process_zero:
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"

            # Copy experiment config directory if provided
            if self.exp_cfg_dir is not None:
                exp_cfg_dst = checkpoint_dir / self.exp_cfg_dir.name
                if self.exp_cfg_dir.exists():
                    print(
                        f"Copying experiment config directory {self.exp_cfg_dir} to {exp_cfg_dst}"
                    )
                    shutil.copytree(self.exp_cfg_dir, exp_cfg_dst, dirs_exist_ok=True)

            # Copy processor directory if provided
            if self.processor_dir is not None:
                if self.processor_dir.exists():
                    print(f"Copying processor directory {self.processor_dir} to {checkpoint_dir}")
                    shutil.copytree(self.processor_dir, checkpoint_dir, dirs_exist_ok=True)

            # Copy wandb_config.json if provided
            wandb_config_src = Path(args.output_dir) / "wandb_config.json"
            wandb_config_dst = checkpoint_dir / "wandb_config.json"
            if wandb_config_src.exists():
                print(f"Copying wandb_config.json from {wandb_config_src} to {wandb_config_dst}")
                shutil.copy2(wandb_config_src, wandb_config_dst)

        if os.environ.get("XPL_MARK_RESUMABLE_CHECKPOINT") == "1":
            if args.save_only_model:
                raise ValueError("resumable checkpoint must include optimizer and scheduler state")
            # All ranks have returned from the native checkpoint writer before
            # rank zero publishes a completion marker.  An interrupted save
            # therefore remains unmarked and cannot be selected on retry.
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            if state.is_world_process_zero:
                marker = Path(args.output_dir) / f"checkpoint-{state.global_step}" / ".xpl_complete.json"
                temporary = marker.with_name(f"{marker.name}.tmp.{os.getpid()}")
                temporary.write_text(
                    json.dumps(
                        {
                            "global_step": state.global_step,
                            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
                            "full_training_state": True,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                os.replace(temporary, marker)
            if dist.is_available() and dist.is_initialized():
                dist.barrier()


class FirstStepCheckpointCallback(TrainerCallback):
    """Save the first step and, when requested, a non-periodic final step."""

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == 1 or (
            os.environ.get("XPL_SAVE_FINAL_STEP_CHECKPOINT") == "1"
            and state.global_step == state.max_steps
        ):
            control.should_save = True
        return control


class MilestoneCheckpointCallback(TrainerCallback):
    """Retain selected complete checkpoints outside Trainer's rotating save set."""

    def __init__(self, steps: set[int]):
        if not steps or any(step < 1 for step in steps):
            raise ValueError(f"invalid milestone steps: {steps}")
        self.steps = steps

    def on_save(self, args, state, control, **kwargs):
        if state.global_step not in self.steps:
            return
        # Trainer calls on_save on every rank after saving its ZeRO and RNG shard.
        # Wait for all ranks before moving the complete directory out of the
        # rotating checkpoint set, then report a rank-0 failure to every rank.
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        outcome = [None]
        if state.is_world_process_zero:
            source = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            target = Path(args.output_dir) / "milestones" / source.name
            try:
                if not source.is_dir() or target.exists():
                    raise RuntimeError(
                        f"milestone source missing or destination exists: {source}, {target}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                print(f"Retained full checkpoint at {target}")
            except Exception as exc:
                outcome[0] = f"could not retain milestone {state.global_step}: {exc}"
        if dist.is_available() and dist.is_initialized():
            dist.broadcast_object_list(outcome, src=0)
        if outcome[0] is not None:
            raise RuntimeError(outcome[0])


class BestMetricCheckpointCallback(TrainerCallback):
    """This callback saves the best checkpoint based on the metric."""

    def __init__(
        self,
        metric_name: str,
        greater_is_better: bool = True,
        exp_cfg_dir: Path | None = None,
    ):
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_metric = -float("inf") if greater_is_better else float("inf")
        self.exp_cfg_dir = exp_cfg_dir
        self._best_checkpoint_dir = None

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics,
        model,
        **kwargs,
    ):
        if state.is_world_process_zero and metrics is not None:
            current_metric = metrics.get(self.metric_name, None)
            if current_metric is not None:
                is_better = (
                    self.greater_is_better
                    if current_metric > self.best_metric
                    else not self.greater_is_better
                )
                if is_better:
                    self.best_metric = current_metric
                    best_checkpoint_dir = (
                        Path(args.output_dir)
                        / f"checkpoint-{state.global_step}-best-{self.metric_name}_{current_metric}"
                    )
                    best_checkpoint_dir.mkdir(exist_ok=True)
                    model.save_pretrained(best_checkpoint_dir)
                    # Copy experiment config directory if provided
                    if self.exp_cfg_dir is not None:
                        exp_cfg_dst = best_checkpoint_dir / self.exp_cfg_dir.name
                        if self.exp_cfg_dir.exists():
                            print(
                                f"Copying experiment config directory {self.exp_cfg_dir} to {exp_cfg_dst}"
                            )
                            shutil.copytree(self.exp_cfg_dir, exp_cfg_dst, dirs_exist_ok=True)

                    print(
                        f"Best checkpoint saved to {best_checkpoint_dir} with metric {self.metric_name} = {current_metric}"
                    )

                    if (
                        self._best_checkpoint_dir is not None
                        and Path(self._best_checkpoint_dir).exists()
                    ):
                        shutil.rmtree(self._best_checkpoint_dir)

                    self._best_checkpoint_dir = str(best_checkpoint_dir)
