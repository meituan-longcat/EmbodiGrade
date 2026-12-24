#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import copy
import json
import logging
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from pprint import pformat
from pathlib import Path
from typing import Any

import torch
import multiprocessing as mp
from accelerate import Accelerator
from accelerate.utils import send_to_device
from termcolor import colored
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset, make_dataloader, _multimodal_collate
from lerobot.datasets.utils import cycle
from lerobot.optim.factory import make_optimizer_and_scheduler
from lerobot.policies.factory import make_policy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.rl.wandb_utils import WandBLogger
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.logging_utils import AverageMeter, MetricsTracker, format_time
from lerobot.utils.random_utils import set_seed
from lerobot.utils.train_utils import (
    get_step_checkpoint_dir,
    get_step_identifier,
    load_training_state,
    save_checkpoint,
    update_last_checkpoint,
)
from lerobot.utils.utils import (
    format_big_number,
    has_method,
    init_logging,
    gather_object, 
)

def update_policy(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    lr_scheduler=None,
    lock=None,
) -> tuple[MetricsTracker, dict, bool]:
    """
    Performs a single training step to update the policy's weights.

    This function executes the forward and backward passes, clips gradients, and steps the optimizer and
    learning rate scheduler. Accelerator handles mixed-precision training automatically.

    Args:
        train_metrics: A MetricsTracker instance to record training statistics.
        policy: The policy model to be trained.
        batch: A batch of training data.
        optimizer: The optimizer used to update the policy's parameters.
        grad_clip_norm: The maximum norm for gradient clipping.
        accelerator: The Accelerator instance for distributed training and mixed precision.
        lr_scheduler: An optional learning rate scheduler.
        lock: An optional lock for thread-safe optimizer updates.

    Returns:
        A tuple containing:
        - The updated MetricsTracker with new statistics for this step.
        - A dictionary of outputs from the policy's forward pass, for logging purposes.
    """
    start_time = time.perf_counter()
    policy.train()

    # The published RoboDojo recipe uses a global batch of 512.  On eight GPUs
    # that is implemented as micro-batch 8 with eight accumulation microsteps.
    # Keep the complete forward/backward/step sequence inside Accelerate's
    # accumulation context so DDP synchronization, loss scaling and optimizer
    # stepping all share one authoritative optimizer-step boundary.
    with accelerator.accumulate(policy):
        with accelerator.autocast():
            loss, output_dict = policy.forward(batch)

        finite_loss = accelerator.gather(
            torch.isfinite(loss.detach()).to(dtype=torch.int32).reshape(1)
        )
        if not bool(finite_loss.all().item()):
            rank_losses = accelerator.gather(loss.detach().float().reshape(1)).cpu().tolist()
            raise FloatingPointError(f"Non-finite InternVLA training loss: {rank_losses}")

        accelerator.backward(loss)
        did_step = bool(accelerator.sync_gradients)
        grad_norm = None
        if did_step:
            if grad_clip_norm > 0:
                grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.parameters(), float("inf"), error_if_nonfinite=False
                )
            finite_grad = accelerator.gather(
                torch.isfinite(torch.as_tensor(grad_norm, device=loss.device))
                .to(dtype=torch.int32)
                .reshape(1)
            )
            if not bool(finite_grad.all().item()):
                rank_grad_norms = accelerator.gather(
                    torch.as_tensor(grad_norm, device=loss.device, dtype=torch.float32).reshape(1)
                ).cpu().tolist()
                raise FloatingPointError(f"Non-finite InternVLA gradient norm: {rank_grad_norms}")

        with lock if lock is not None else nullcontext():
            optimizer.step()
        if did_step and lr_scheduler is not None:
            lr_scheduler.step()
        optimizer.zero_grad()

    if did_step and has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
        accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()

    train_metrics.loss = loss.item()
    if "loss_action" in output_dict:
        train_metrics.loss_action = output_dict["loss_action"]
    if "loss_video" in output_dict:
        train_metrics.loss_video = output_dict["loss_video"]
    if "loss_vqa" in output_dict:
        train_metrics.loss_vqa = output_dict["loss_vqa"]
    if "loss_fast" in output_dict:
        train_metrics.loss_fast = output_dict["loss_fast"]
    if "loss_subtask" in output_dict:
        train_metrics.loss_subtask = output_dict["loss_subtask"]
    if did_step and grad_norm is not None:
        train_metrics.grad_norm = grad_norm.item()
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict, did_step


def update_policy_strict_epoch(
    train_metrics: MetricsTracker,
    policy: PreTrainedPolicy,
    batch: Any,
    optimizer: Optimizer,
    grad_clip_norm: float,
    accelerator: Accelerator,
    local_samples: int,
    group_global_samples: int,
    group_end: bool,
    lr_scheduler=None,
) -> tuple[MetricsTracker, dict, bool]:
    """Update with exact sample weights for a finite, possibly partial group."""
    start_time = time.perf_counter()
    policy.train()
    if local_samples < 1 or group_global_samples < local_samples:
        raise ValueError("invalid strict-epoch optimizer-group sample counts")
    # Accelerator.backward divides by its configured accumulation count and
    # DDP averages ranks. Undo both factors before weighting by local samples.
    scale = (
        accelerator.gradient_accumulation_steps
        * accelerator.num_processes
        * local_samples
        / group_global_samples
    )
    with nullcontext() if group_end else accelerator.no_sync(policy):
        with accelerator.autocast():
            loss, output_dict = policy.forward(batch)
        finite_loss = accelerator.gather(
            torch.isfinite(loss.detach()).to(dtype=torch.int32).reshape(1)
        )
        if not bool(finite_loss.all().item()):
            rank_losses = accelerator.gather(loss.detach().float().reshape(1)).cpu().tolist()
            raise FloatingPointError(f"Non-finite InternVLA strict-epoch loss: {rank_losses}")
        accelerator.backward(loss * scale)

    if group_end:
        if grad_clip_norm > 0:
            grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float("inf"), error_if_nonfinite=False
            )
        finite_grad = accelerator.gather(
            torch.isfinite(torch.as_tensor(grad_norm, device=loss.device))
            .to(dtype=torch.int32).reshape(1)
        )
        if not bool(finite_grad.all().item()):
            rank_norms = accelerator.gather(
                torch.as_tensor(grad_norm, device=loss.device, dtype=torch.float32).reshape(1)
            ).cpu().tolist()
            raise FloatingPointError(f"Non-finite InternVLA strict-epoch gradient: {rank_norms}")
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        optimizer.zero_grad()
        if has_method(accelerator.unwrap_model(policy, keep_fp32_wrapper=True), "update"):
            accelerator.unwrap_model(policy, keep_fp32_wrapper=True).update()
        train_metrics.grad_norm = grad_norm.item()

    train_metrics.loss = loss.item()
    for key in ("loss_action", "loss_video", "loss_vqa", "loss_fast", "loss_subtask"):
        if key in output_dict:
            setattr(train_metrics, key, output_dict[key])
    train_metrics.lr = optimizer.param_groups[0]["lr"]
    train_metrics.update_s = time.perf_counter() - start_time
    return train_metrics, output_dict, group_end


def measure_local_fixed_batch_loss(policy, batch, accelerator: Accelerator) -> dict[str, float]:
    """Measure the same native training objective with an isolated RNG state."""
    cuda_devices = [accelerator.device.index or 0] if accelerator.device.type == "cuda" else []
    was_training = policy.training
    policy.train()
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad(), accelerator.autocast():
            torch.manual_seed(20261003)
            loss, components = policy.forward(batch)
        values = {"loss": float(loss.detach().float().item())}
        values.update({key: float(value) for key, value in components.items()
                       if key.startswith("loss_")})
        if not all(torch.isfinite(torch.tensor(value)) for value in values.values()):
            raise FloatingPointError(f"non-finite fixed-batch diagnostic: {values}")
        return values
    finally:
        policy.train(was_training)


@parser.wrap()
def train(cfg: TrainPipelineConfig, accelerator: Accelerator | None = None):
    """
    Main function to train a policy.

    This function orchestrates the entire training pipeline, including:
    - Setting up logging, seeding, and device configuration.
    - Creating the dataset, evaluation environment (if applicable), policy, and optimizer.
    - Handling resumption from a checkpoint.
    - Running the main training loop, which involves fetching data batches and calling `update_policy`.
    - Periodically logging metrics, saving model checkpoints, and evaluating the policy.
    - Pushing the final trained model to the Hugging Face Hub if configured.

    Args:
        cfg: A `TrainPipelineConfig` object containing all training configurations.
        accelerator: Optional Accelerator instance. If None, one will be created automatically.
    """
    # Resolve and persist the exact native config without constructing a dataset,
    # model, Accelerator, or output directory.  The XPolicyLab launch wrapper uses
    # this as a cold-start gate before allocating/starting a training run.
    config_preflight_path = os.environ.get("INTERNVLA_CONFIG_PREFLIGHT_PATH")
    if config_preflight_path:
        cfg.validate()
        destination = Path(config_preflight_path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(f"[InternVLA_A1_5] resolved native config: {destination}")
        return

    # mp.set_start_method("spawn", force=True)
    
    # Create Accelerator if not provided
    # It will automatically detect if running in distributed mode or single-process mode
    # We set step_scheduler_with_optimizer=False to prevent accelerate from adjusting the lr_scheduler steps based on the num_processes
    # We set find_unused_parameters=True to handle models with conditional computation
    if accelerator is None:
        from accelerate.utils import DistributedDataParallelKwargs

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        # ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        gradient_accumulation_steps = int(
            os.environ.get("INTERNVLA_GRADIENT_ACCUMULATION_STEPS", "1")
        )
        if gradient_accumulation_steps < 1:
            raise ValueError(
                "INTERNVLA_GRADIENT_ACCUMULATION_STEPS must be positive, got "
                f"{gradient_accumulation_steps}"
            )
        accelerator = Accelerator(
            gradient_accumulation_steps=gradient_accumulation_steps,
            step_scheduler_with_optimizer=False,
            kwargs_handlers=[ddp_kwargs],
        )

    init_logging(accelerator=accelerator)

    # Determine if this is the main process (for logging and checkpointing)
    # When using accelerate, only the main process should log to avoid duplicate outputs
    is_main_process = accelerator.is_main_process

    # Only log on main process
    if is_main_process:
        logging.info(pformat(cfg.to_dict()))
    
    try:
        cfg.validate()
    except FileExistsError:
        if is_main_process:
            raise
        logging.warning(f"Ignoring existing output_dir on non-main process: {cfg.output_dir}")
    accelerator.wait_for_everyone()

    # Initialize wandb only on main process
    if cfg.wandb.enable and cfg.wandb.project and is_main_process:
        wandb_logger = WandBLogger(cfg)
    else:
        wandb_logger = None
        if is_main_process:
            logging.info(colored("Logs will be saved locally.", "yellow", attrs=["bold"]))

    # Pin this rank to Accelerate's device before any model/CUDA initialization.
    device = accelerator.device
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    cfg.policy.device = str(device)

    if cfg.seed is not None:
        set_seed(cfg.seed, accelerator=accelerator)

    # # Use accelerator's device
    # device = accelerator.device
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # Dataset loading synchronization: main process downloads first to avoid race conditions
    if is_main_process:
        logging.info("Creating dataset")
        dataset, data_stats = make_dataset(cfg)

    accelerator.wait_for_everyone()

    # Now all other processes can safely load the dataset
    if not is_main_process:
        dataset, data_stats = make_dataset(cfg)

    accelerator.wait_for_everyone()

    if accelerator.num_processes>1:
        all_data_stats = gather_object(data_stats, accelerator)
    else:
        all_data_stats = [data_stats]
        
    if is_main_process:
        merged_data_stats = {}
        for rank_stats in all_data_stats:
            merged_data_stats.update(rank_stats)
        data_stats = merged_data_stats
    else:
        data_stats = None

    accelerator.wait_for_everyone()

    if cfg.dataset.dist_loading:
        num_frames = sum(gather_object(dataset.num_frames, accelerator))
        num_episodes = sum(gather_object(dataset.num_episodes, accelerator))
    else:
        num_frames = dataset.num_frames
        num_episodes = dataset.num_episodes

    strict_epochs = int(os.environ.get("INTERNVLA_STRICT_EPOCHS", "0"))
    v12_epoch_checkpoints = os.environ.get("INTERNVLA_V12_EPOCH_CHECKPOINTS", "0")
    if v12_epoch_checkpoints not in {"0", "1"}:
        raise ValueError("INTERNVLA_V12_EPOCH_CHECKPOINTS must be 0 or 1")
    v12_epoch_checkpoints = v12_epoch_checkpoints == "1"
    from policy.InternVLA_A1_5.sft.v12_runtime import EPOCH_CONTRACTS
    if v12_epoch_checkpoints and (os.environ.get("INTERNVLA_DATASET_CONTRACT") not in EPOCH_CONTRACTS
                                 or strict_epochs != 10 or accelerator.num_processes != 8):
        raise ValueError("Epoch checkpoints require ten strict epochs on eight ranks")
    v12_rank_rng = os.environ.get("INTERNVLA_V12_RANK_RNG", "0")
    if v12_rank_rng not in {"0", "1"}:
        raise ValueError("INTERNVLA_V12_RANK_RNG must be 0 or 1")
    v12_rank_rng = v12_rank_rng == "1"
    if v12_rank_rng and (os.environ.get("INTERNVLA_DATASET_CONTRACT") not in EPOCH_CONTRACTS
                         or strict_epochs != 10 or accelerator.num_processes != 8):
        raise ValueError("Saving the RNG state for each rank requires ten strict epochs on eight ranks")
    local_stop_after_updates = 0
    if (os.environ.get("INTERNVLA_DATASET_CONTRACT") in EPOCH_CONTRACTS
            or os.environ.get("INTERNVLA_LOCAL_VALIDATION", "0") != "0"
            or os.environ.get("INTERNVLA_STOP_AFTER_UPDATES", "0") != "0"):
        from policy.InternVLA_A1_5.sft.v12_runtime import local_stop_limit
        local_stop_after_updates = local_stop_limit(
            os.environ.get("INTERNVLA_DATASET_CONTRACT", ""),
            os.environ.get("INTERNVLA_LOCAL_VALIDATION", "0"),
            os.environ.get("INTERNVLA_STOP_AFTER_UPDATES", "0"), cfg.steps,
        )
    local_fixed_batch = os.environ.get("INTERNVLA_LOCAL_FIXED_BATCH", "0") == "1"
    initial_checkpoint = os.environ.get("INTERNVLA_INITIAL_CHECKPOINT_STEP", "0")
    if initial_checkpoint not in ("0", "1"):
        raise ValueError("INTERNVLA_INITIAL_CHECKPOINT_STEP must be 0 or 1")
    keep_checkpoints = int(os.environ.get("INTERNVLA_KEEP_CHECKPOINTS", "0"))
    if keep_checkpoints not in (0, 2):
        raise ValueError("INTERNVLA_KEEP_CHECKPOINTS must be 0 (no pruning) or 2")
    openloop_c2k = os.environ.get("INTERNVLA_OPENLOOP_C2K", "0")
    if openloop_c2k not in ("0", "1") or (openloop_c2k == "1" and strict_epochs != 10):
        raise ValueError("INTERNVLA_OPENLOOP_C2K requires strict ten epochs")
    if local_fixed_batch and (accelerator.num_processes != 1 or cfg.batch_size != 1
                              or strict_epochs or cfg.steps > 200 or cfg.resume):
        raise ValueError("fixed-batch diagnostics require one rank, batch 1, at most "
                         "200 updates, no strict epochs, and a cold start")
    strict_sampler = None
    strict_group_sizes = ()
    if strict_epochs:
        from policy.InternVLA_A1_5.sft.strict_epoch import (
            StrictEpochBatchSampler,
            optimizer_group_sizes,
        )

        from policy.InternVLA_A1_5.sft.v12_runtime import memory_layout
        allowed_micro, allowed_ga = memory_layout(
            os.environ.get("INTERNVLA_V12_MEMORY_PROFILE", "native"),
            os.environ.get("XPOLICYLAB_V12_DATA_REVISION", "original"))
        if (os.environ.get("INTERNVLA_V12_MEMORY_PROFILE", "native") != "native"
                and os.environ.get("INTERNVLA_DATASET_CONTRACT") != "dual_yam_sim_v1_2"):
            raise ValueError("Memory comparisons require the Dual-YAM training dataset with corrected prompts")
        if (strict_epochs != 10 or accelerator.num_processes != 8
                or cfg.batch_size != allowed_micro or accelerator.gradient_accumulation_steps != allowed_ga
                or cfg.dataset.dist_loading or cfg.dataset.streaming
                or os.environ.get("INTERNVLA_DATASET_CONTRACT") not in {
                    "dual_yam_generalization_v1", *EPOCH_CONTRACTS}):
            raise ValueError("strict epochs require dual_yam, 10 epochs, 8 ranks, batch 8, "
                             "accumulation 8, finite data and a cold start")
        if getattr(dataset, "dataset_weights", None) is not None:
            raise ValueError("strict epochs do not accept weighted dataset sampling")
        sample_count = len(dataset)
        rank_counts = accelerator.gather(
            torch.tensor([sample_count], device=device, dtype=torch.int64)
        ).cpu().tolist()
        if any(count != sample_count for count in rank_counts) or sample_count != num_frames:
            raise ValueError(f"strict epoch dataset counts disagree: {rank_counts}, frames={num_frames}")
        strict_sampler = StrictEpochBatchSampler(
            sample_count, accelerator.process_index, accelerator.num_processes,
            cfg.batch_size, cfg.seed,
        )
        strict_group_sizes = optimizer_group_sizes(
            strict_sampler.global_sizes, accelerator.gradient_accumulation_steps,
        )
        expected_steps = strict_epochs * len(strict_group_sizes)
        if v12_epoch_checkpoints:
            from policy.InternVLA_A1_5.sft.v12_runtime import validate_epoch_checkpoint_settings
            validate_epoch_checkpoint_settings(
                os.environ["INTERNVLA_DATASET_CONTRACT"], strict_epochs, strict_group_sizes,
                sample_count, cfg.steps, cfg.save_freq, initial_checkpoint, keep_checkpoints,
            )
            expected_save_freq = len(strict_group_sizes)
            expected_keep = 0
        else:
            expected_save_freq = 2000 if openloop_c2k == "1" else len(strict_group_sizes)
            expected_keep = 0 if openloop_c2k == "1" else 2
        if (cfg.steps != expected_steps or cfg.save_freq != expected_save_freq
                or keep_checkpoints != expected_keep):
            raise ValueError(f"strict 10 epochs require {expected_steps} optimizer steps "
                             f"and save_freq={expected_save_freq}/keep={expected_keep}, "
                             f"got steps={cfg.steps} save_freq={cfg.save_freq}/keep={keep_checkpoints}")
        if is_main_process:
            logging.info("[strict_epoch] samples=%d microsteps_per_epoch=%d "
                         "optimizer_steps_per_epoch=%d total_steps=%d",
                         sample_count, len(strict_sampler), len(strict_group_sizes), expected_steps)

    if is_main_process:
        logging.info("Creating policy")
    policy = make_policy(
        cfg=cfg.policy,
    )

    # Wait for all processes to finish policy creation before continuing
    accelerator.wait_for_everyone()

    if is_main_process:
        logging.info("Creating optimizer and scheduler")
    optimizer, lr_scheduler = make_optimizer_and_scheduler(cfg, policy)

    step = 0  # number of policy updates (forward + backward + optim)

    if cfg.resume:
        step, optimizer, lr_scheduler = load_training_state(cfg.checkpoint_path, optimizer, lr_scheduler)
        if v12_rank_rng:
            from policy.InternVLA_A1_5.sft.v12_rank_rng import restore_rank_rng_state
            restore_rank_rng_state(cfg.checkpoint_path, step, accelerator.process_index,
                                   accelerator.num_processes)

    resume_audit = None
    if os.environ.get("INTERNVLA_RESUME_AUDIT_DIR"):
        from policy.InternVLA_A1_5.sft.v12_resume_audit import ResumeAudit
        resume_audit = ResumeAudit(os.environ["INTERNVLA_RESUME_AUDIT_DIR"], cfg,
                                   accelerator, step, optimizer, lr_scheduler)

    if strict_sampler is not None and (step < 0 or step > cfg.steps):
        raise ValueError(f"strict-epoch resume step {step} outside [0, {cfg.steps}]")
    num_processes = accelerator.num_processes
    gradient_accumulation_steps = accelerator.gradient_accumulation_steps
    effective_bs = cfg.batch_size * num_processes * gradient_accumulation_steps

    if is_main_process:
        logging.info(colored("Output dir:", "yellow", attrs=["bold"]) + f" {cfg.output_dir}")
        logging.info(f"{cfg.steps=} ({format_big_number(cfg.steps)})")
        logging.info(f"\033[91m\033[1mnum_frames={num_frames} ({format_big_number(num_frames)})\033[0m")
        logging.info(f"\033[91m\033[1mnum_episodes={num_episodes} ({format_big_number(num_episodes)})\033[0m")
        logging.info(
            "Effective batch size: %d x %d x %d = %d",
            cfg.batch_size,
            num_processes,
            gradient_accumulation_steps,
            effective_bs,
        )
        logging.info(f"policy info:\n{policy}")

    # create dataloader for offline training
    if strict_sampler is not None:
        num_workers = cfg.num_workers
        dataloader = DataLoader(
            dataset,
            batch_sampler=strict_sampler,
            num_workers=num_workers,
            collate_fn=_multimodal_collate,
            pin_memory=True,
            prefetch_factor=max(2, int(os.environ.get("INTERNVLA_PREFETCH_FACTOR", "4")))
            if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
        )
        dl_self_managed = True
    else:
        dataloader, dl_self_managed = make_dataloader(cfg, dataset)

    # When the dataloader manages its own sampling (MixedMultimodalDataset,
    # dist_loading), it must NOT be wrapped by accelerator.prepare and
    # batches are sent to device manually in the training loop.
    accelerator.wait_for_everyone()
    if cfg.dataset.dist_loading or strict_sampler is not None:
        policy, optimizer, lr_scheduler = accelerator.prepare(
            policy, optimizer, lr_scheduler
        )
    else:
        policy, optimizer, dataloader, lr_scheduler = accelerator.prepare(
            policy, optimizer, dataloader, lr_scheduler
        )
    dl_iter = cycle(dataloader) if strict_sampler is None else None

    policy.train()

    if cfg.policy.type == "internvla_a1_5":
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "loss_action": AverageMeter("loss_action", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
    else:
        train_metrics = {
            "loss": AverageMeter("loss", ":.3f"),
            "grad_norm": AverageMeter("grdn", ":.3f"),
            "lr": AverageMeter("lr", ":0.1e"),
            "update_s": AverageMeter("updt_s", ":.3f"),
            "dataloading_s": AverageMeter("data_s", ":.3f"),
        }
  
    if getattr(cfg.policy, "enable_vqa_loss", False):
        train_metrics["loss_vqa"] = AverageMeter("loss_vqa", ":.3f")
        train_metrics["loss_action"] = AverageMeter("loss_action", ":.3f")
    
    if cfg.policy.type == "internvla_a1_5":
        train_metrics["loss_video"] = AverageMeter("loss_video", ":.3f")

    if cfg.policy.type == "internvla_a1_5":
        train_metrics["loss_fast"] = AverageMeter("loss_fast", ":.3f")
        train_metrics["loss_subtask"] = AverageMeter("loss_subtask", ":.3f")


    # Use effective batch size for proper epoch calculation in distributed training
    effective_batch_size = (
        cfg.batch_size
        * accelerator.num_processes
        * accelerator.gradient_accumulation_steps
    )
    train_tracker = MetricsTracker(
        effective_batch_size,
        num_frames,
        num_episodes,
        train_metrics,
        initial_step=step,
        accelerator=accelerator,
    )
    strict_epoch_index = 0
    strict_microstep_index = 0
    if strict_sampler is not None:
        strict_epoch_index, strict_group_index = divmod(step, len(strict_group_sizes))
        strict_microstep_index = (
            strict_group_index * accelerator.gradient_accumulation_steps
        )
        train_tracker.samples = (
            strict_epoch_index * len(dataset)
            + sum(strict_group_sizes[:strict_group_index])
        )
        train_tracker.episodes = train_tracker.samples / train_tracker._avg_samples_per_ep
        train_tracker.epochs = train_tracker.samples / train_tracker._num_frames
        if is_main_process and step:
            logging.info("[strict_epoch] resume_step=%d epoch=%d microstep=%d samples=%d",
                         step, strict_epoch_index, strict_microstep_index, train_tracker.samples)
        if resume_audit is not None:
            resume_audit.cursor(strict_epoch_index, strict_microstep_index, train_tracker.samples)

    if is_main_process:
        logging.info("Start offline training on a fixed dataset")
    accelerator.wait_for_everyone()
    training_start_step = step
    training_start_time = time.perf_counter()

    optimizer_data_s = 0.0
    strict_iterator = None
    diagnostic_batch = None
    while step < cfg.steps and (not local_stop_after_updates or step < local_stop_after_updates):
        start_time = time.perf_counter()
        strict_epoch_completed = False
        if strict_sampler is not None:
            if strict_iterator is None:
                strict_sampler.set_epoch(strict_epoch_index)
                strict_sampler.set_start_microstep(strict_microstep_index)
                strict_iterator = iter(dataloader)
            batch = next(strict_iterator)
            global_microbatch = strict_sampler.global_sizes[strict_microstep_index]
            base, extra = divmod(global_microbatch, accelerator.num_processes)
            expected_local = base + int(accelerator.process_index < extra)
            local_samples = int(batch["action"].shape[0])
            if local_samples != expected_local:
                raise ValueError(f"strict sampler rank {accelerator.process_index} "
                                 f"returned {local_samples} != {expected_local} samples")
            group_global_samples = strict_group_sizes[
                strict_microstep_index // accelerator.gradient_accumulation_steps
            ]
            group_end = (
                (strict_microstep_index + 1) % accelerator.gradient_accumulation_steps == 0
                or strict_microstep_index + 1 == len(strict_sampler)
            )
        else:
            batch = next(dl_iter) if diagnostic_batch is None else copy.deepcopy(diagnostic_batch)
        if cfg.dataset.dist_loading or dl_self_managed:
            batch = send_to_device(batch, accelerator.device, non_blocking=True)
        if local_fixed_batch and diagnostic_batch is None:
            diagnostic_batch = copy.deepcopy(batch)
            if is_main_process:
                logging.info("[fixed_batch] step=0 %s",
                             json.dumps(measure_local_fixed_batch_loss(
                                 policy, diagnostic_batch, accelerator), sort_keys=True))
        optimizer_data_s += time.perf_counter() - start_time

        if strict_sampler is not None:
            train_tracker, output_dict, did_step = update_policy_strict_epoch(
                train_tracker, policy, batch, optimizer, cfg.optimizer.grad_clip_norm,
                accelerator=accelerator, local_samples=local_samples,
                group_global_samples=group_global_samples, group_end=group_end,
                lr_scheduler=lr_scheduler,
            )
            strict_microstep_index += 1
            if strict_microstep_index == len(strict_sampler):
                if not did_step:
                    raise AssertionError("strict epoch ended with gradients carried forward")
                strict_epoch_index += 1
                strict_epoch_completed = True
                strict_iterator = None
                strict_microstep_index = 0
        else:
            train_tracker, output_dict, did_step = update_policy(
                train_tracker,
                policy,
                batch,
                optimizer,
                cfg.optimizer.grad_clip_norm,
                accelerator=accelerator,
                lr_scheduler=lr_scheduler,
            )
        if not did_step:
            continue

        train_tracker.dataloading_s = optimizer_data_s
        optimizer_data_s = 0.0

        # Note: eval and checkpoint happens *after* the `step`th training update has completed, so we
        # increment `step` here.
        step += 1
        if local_fixed_batch and (step % 10 == 0 or step == cfg.steps) and is_main_process:
            logging.info("[fixed_batch] step=%d %s", step,
                         json.dumps(measure_local_fixed_batch_loss(
                             policy, diagnostic_batch, accelerator), sort_keys=True))
        train_tracker.step()
        if strict_sampler is not None:
            train_tracker.samples += group_global_samples - effective_batch_size
            train_tracker.episodes = train_tracker.samples / train_tracker._avg_samples_per_ep
            train_tracker.epochs = train_tracker.samples / train_tracker._num_frames
            if strict_epoch_completed:
                expected_samples = strict_epoch_index * len(dataset)
                if train_tracker.samples != expected_samples:
                    raise AssertionError("strict epoch sample count disagrees with the dataset")
                if is_main_process:
                    logging.info("[strict_epoch] completed=%d/%d samples=%d optimizer_steps=%d",
                                 strict_epoch_index, strict_epochs, train_tracker.samples, step)
        is_log_step = cfg.log_freq > 0 and step % cfg.log_freq == 0 and is_main_process
        if resume_audit is not None:
            resume_audit.after_update(step, lr_scheduler, train_tracker.loss.val)
        if v12_epoch_checkpoints:
            from policy.InternVLA_A1_5.sft.v12_runtime import epoch_checkpoint_due
            is_saving_step = epoch_checkpoint_due(
                step, strict_epoch_completed, strict_epoch_index, len(strict_group_sizes),
                local_stop_after_updates,
            )
        else:
            is_saving_step = (
                step % cfg.save_freq == 0 or step == cfg.steps
                or (initial_checkpoint == "1" and step == 1)
                or (local_stop_after_updates and step == local_stop_after_updates)
            )

        if is_log_step:
            avg_update_time = train_tracker.update_s.avg if hasattr(train_tracker.update_s, 'avg') else train_tracker.update_s.val
            steps_per_second = 1.0 / avg_update_time if avg_update_time > 0 else 0

            elapsed_time = time.perf_counter() - training_start_time if training_start_time else 0
            remaining_steps = cfg.steps - step
            estimated_remaining_time = remaining_steps * avg_update_time if avg_update_time > 0 else 0

            elapsed_str = format_time(elapsed_time)
            remaining_str = format_time(estimated_remaining_time)

            logging.info(f" \033[92m\033[1m{elapsed_str} << {remaining_str}\033[0m | \033[96m\033[1m{steps_per_second:.2f} iters/s\033[0m | {train_tracker}")
            if wandb_logger:
                wandb_log_dict = train_tracker.to_dict()
                if output_dict:
                    wandb_log_dict.update(output_dict)
                wandb_logger.log_dict(wandb_log_dict, step)
            train_tracker.reset_averages()

        if step == cfg.steps:
            accelerator.wait_for_everyone()
            if is_main_process:
                elapsed_seconds = time.perf_counter() - training_start_time
                completed_steps = step - training_start_step
                logging.info(
                    "[timing] optimizer_steps=%d elapsed_seconds=%.6f "
                    "mean_seconds_per_optimizer_step=%.6f",
                    completed_steps,
                    elapsed_seconds,
                    elapsed_seconds / max(completed_steps, 1),
                )

        if cfg.save_checkpoint and is_saving_step:
            rank_rng_states = None
            if v12_rank_rng:
                # All ranks enter this collective before the main-only writer.
                # The old native save API/RNG file remains unchanged for v1.
                from policy.InternVLA_A1_5.sft.v12_rank_rng import gather_rank_rng_states
                rank_rng_states = gather_rank_rng_states(accelerator.num_processes)
            if is_main_process:
                logging.info(f"Checkpoint policy after step {step}")
                checkpoint_dir = get_step_checkpoint_dir(cfg.output_dir, cfg.steps, step)
                checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
                if checkpoint_dir.exists():
                    raise FileExistsError(f"refusing to overwrite checkpoint: {checkpoint_dir}")
                staging_dir = Path(tempfile.mkdtemp(
                    prefix=f".{checkpoint_dir.name}.staging-", dir=checkpoint_dir.parent,
                ))
                checkpoint_save_start = time.perf_counter()
                save_checkpoint(
                    checkpoint_dir=staging_dir,
                    step=step,
                    cfg=cfg,
                    policy=accelerator.unwrap_model(policy),
                    optimizer=optimizer,
                    scheduler=lr_scheduler,
                    data_stats=data_stats, 
                )
                if v12_rank_rng:
                    from policy.InternVLA_A1_5.sft.v12_rank_rng import save_rank_rng_states, verify_rank_rng_states
                    save_rank_rng_states(staging_dir, step, rank_rng_states, accelerator.num_processes)
                    verify_rank_rng_states(staging_dir, step, accelerator.num_processes,
                                           require_cuda=device.type == "cuda")
                os.replace(staging_dir, checkpoint_dir)
                update_last_checkpoint(checkpoint_dir)
                logging.info(colored("Checkpoint saved at:", "cyan", attrs=["bold"]) + f" {checkpoint_dir}")
                logging.info("[checkpoint] step=%d save_seconds=%.6f",
                             step, time.perf_counter() - checkpoint_save_start)
                if keep_checkpoints == 2:
                    committed = sorted(
                        (path for path in checkpoint_dir.parent.iterdir()
                         if path.is_dir() and not path.is_symlink() and path.name.isdecimal()),
                        key=lambda path: int(path.name),
                    )
                    for previous in committed[:-keep_checkpoints]:
                        if previous.resolve().parent != checkpoint_dir.parent.resolve():
                            raise ValueError(f"refusing to prune checkpoint outside this run: {previous}")
                        shutil.rmtree(previous)
                        logging.info("[checkpoint_retention] removed older same-run checkpoint %s", previous)
                if wandb_logger:
                    wandb_logger.log_policy(checkpoint_dir)

            accelerator.wait_for_everyone()

    if local_stop_after_updates:
        if step != local_stop_after_updates:
            raise AssertionError("bounded validation did not stop at its requested optimizer update")
        if is_main_process:
            logging.info("[local_validation] stopped_after_updates=%d full_budget=%d "
                         "final=false complete=false", step, cfg.steps)
    elif strict_sampler is not None:
        if (strict_epoch_index != strict_epochs
                or train_tracker.samples != strict_epochs * len(dataset)):
            raise AssertionError("strict training ended before exactly ten complete epochs")

    if is_main_process:
        logging.info("End of training")

        if cfg.policy.push_to_hub:
            unwrapped_policy = accelerator.unwrap_model(policy)
            unwrapped_policy.push_model_to_hub(cfg)

    # Properly clean up the distributed process group
    accelerator.wait_for_everyone()
    accelerator.end_training()


def main():
    register_third_party_plugins()
    train()


if __name__ == "__main__":
    main()
