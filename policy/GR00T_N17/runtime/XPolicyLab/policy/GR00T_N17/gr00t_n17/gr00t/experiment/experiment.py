#!/usr/bin/env python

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
import logging
import os
from pathlib import Path
import warnings

from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from transformers import TrainingArguments, set_seed
import wandb

from gr00t.configs.base_config import Config

# Use custom trainer that profiles data loading & forward times
from gr00t.experiment.trainer import Gr00tTrainer, ProfCallback
from gr00t.experiment.utils import BestMetricCheckpointCallback, CheckpointFormatCallback, FirstStepCheckpointCallback, MilestoneCheckpointCallback
from gr00t.model import MODEL_REGISTRY
from gr00t.utils.initial_actions import INITIAL_ACTIONS_FILENAME, save_initial_actions


def setup_logging(debug: bool = False):
    """Configure logging."""
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    # Reduce verbosity of some libraries
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("datasets").setLevel(logging.WARNING)


def warn_configs(config: Config):
    # updates to batch size
    assert config.training.global_batch_size % config.training.num_gpus == 0, (
        "global_batch_size must be divisible by num_gpus"
    )

    if config.data.video_backend != "torchcodec":
        warnings.warn(
            "video_backend is not torchcodec. Only torchcodec will be supported in the future."
        )

    if config.training.batch_size is not None:
        warnings.warn(
            "batch_size will be deprecated in the future, please use global_batch_size instead. For now, this will override global_batch_size."
        )

    if config.training.warmup_steps > 0:
        warnings.warn(
            "warmup_steps will be deprecated in the future, please use warmup_ratio instead. For now, this will override warmup_ratio."
        )

    if (
        hasattr(config.model, "backbone_trainable_params_fp32")
        and not config.model.backbone_trainable_params_fp32
    ):
        warnings.warn(
            "backbone_trainable_params_fp32 is not True. This will be deprecated in the future."
        )

    if (
        hasattr(config.model, "use_albumentations_transforms")
        and not config.model.use_albumentations_transforms
    ):
        warnings.warn(
            "use_albumentations_transforms is not True. This will be deprecated in the future."
        )

    if (
        hasattr(config.model, "image_crop_size")
        and hasattr(config.model, "image_target_size")
        and (config.model.image_crop_size is not None or config.model.image_target_size is not None)
    ):
        assert (
            config.model.image_crop_size is not None and config.model.image_target_size is not None
        ), "image_crop_size and image_target_size must be set together"
        warnings.warn(
            "image_crop_size and image_target_size will be deprecated in the future. Please use shortest_image_edge and crop_fraction instead."
        )
        if hasattr(config.model, "shortest_image_edge") and hasattr(config.model, "crop_fraction"):
            assert (
                config.model.shortest_image_edge is None and config.model.crop_fraction is None
            ), (
                "Do not set shortest_image_edge and crop_fraction together with image_crop_size and image_target_size"
            )

    if (
        hasattr(config.model, "shortest_image_edge")
        and hasattr(config.model, "crop_fraction")
        and (config.model.shortest_image_edge is not None or config.model.crop_fraction is not None)
    ):
        assert config.model.use_albumentations_transforms, (
            "use_albumentations_transforms must be True when shortest_image_edge and crop_fraction are set"
        )


def run(config: Config):
    warn_configs(config)

    """Main training function."""
    # If using distributed training, initialize the process group
    if dist.is_initialized():
        global_rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", global_rank))
    elif "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        dist.init_process_group(backend="nccl")
        # only meaningful for torchrun, for ray it is always 0
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        global_rank = dist.get_rank()
    else:
        local_rank = 0
        global_rank = 0

    # Setup
    setup_logging()
    if global_rank != 0:
        logging.getLogger().setLevel(logging.WARNING)
    set_seed(config.data.seed)

    # Validate config
    config.validate()

    # Create output directory
    if config.training.experiment_name is None:
        output_dir = Path(config.training.output_dir)
        experiment_name = output_dir.name
    else:
        output_dir = Path(config.training.output_dir) / config.training.experiment_name
        experiment_name = config.training.experiment_name

    output_dir.mkdir(parents=True, exist_ok=True)

    evidence_dir_raw = os.environ.get("XPL_TRAIN_EVIDENCE_DIR")
    if evidence_dir_raw:
        evidence_dir = Path(evidence_dir_raw)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        rank_payload = {
            "global_rank": global_rank,
            "local_rank": local_rank,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_count": torch.cuda.device_count(),
            "current_cuda_device": torch.cuda.current_device()
            if torch.cuda.is_available()
            else None,
        }
        (evidence_dir / f"rank_{global_rank}.json").write_text(
            json.dumps(rank_payload, indent=2) + "\n", encoding="utf-8"
        )

    # Save config
    save_cfg_dir = output_dir / "experiment_cfg"
    processor_dir = output_dir / "processor"
    config.save(save_cfg_dir / "config.yaml")
    omegaconf_config = OmegaConf.create(config.__dict__)
    omegaconf_config["max_steps"] = config.training.max_steps
    omegaconf_config["save_steps"] = config.training.save_steps
    OmegaConf.save(omegaconf_config, save_cfg_dir / "conf.yaml", resolve=True)
    wandb_config_file = output_dir / "wandb_config.json"
    with open(wandb_config_file, "w") as f:
        json.dump(
            {
                "project": config.training.wandb_project,
                "run_id": experiment_name,
            },
            f,
        )

    resolved_config_path_raw = os.environ.get("XPL_RESOLVED_CONFIG_PATH")
    if global_rank == 0 and resolved_config_path_raw:
        resolved_config_path = Path(resolved_config_path_raw)
        resolved_config_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_config = {
            "base_model_path": config.training.start_from_checkpoint,
            "resume_from_checkpoint": config.training.resume_from_checkpoint,
            "cosmos_model_path": config.model.model_name,
            "num_gpus": config.training.num_gpus,
            "native_global_micro_batch_size": config.training.global_batch_size,
            "per_device_micro_batch_size": (
                config.training.global_batch_size // config.training.num_gpus
            ),
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "effective_global_batch_size": (
                config.training.global_batch_size
                * config.training.gradient_accumulation_steps
            ),
            "max_steps": config.training.max_steps,
            "save_steps": config.training.save_steps,
            "save_total_limit": config.training.save_total_limit,
            "save_only_model": config.training.save_only_model,
            "seed": config.data.seed,
            "optimizer": config.training.optim,
            "learning_rate": config.training.learning_rate,
            "lr_scheduler_type": config.training.lr_scheduler_type,
            "warmup_ratio": config.training.warmup_ratio,
            "weight_decay": config.training.weight_decay,
            "max_grad_norm": config.training.max_grad_norm,
            "bf16": config.training.bf16,
            "tf32": config.training.tf32,
            "deepspeed_stage": config.training.deepspeed_stage,
            "gradient_checkpointing": config.training.gradient_checkpointing,
            "tune_llm": config.model.tune_llm,
            "tune_visual": config.model.tune_visual,
            "tune_projector": config.model.tune_projector,
            "tune_diffusion_model": config.model.tune_diffusion_model,
            "use_percentiles": config.model.use_percentiles,
            "use_relative_action": config.model.use_relative_action,
            "model_action_horizon": config.model.action_horizon,
            "state_dropout_prob": config.model.state_dropout_prob,
            "random_rotation_angle": config.model.random_rotation_angle,
            "color_jitter_params": config.model.color_jitter_params,
            "use_albumentations_transforms": config.model.use_albumentations_transforms,
            "dataloader_num_workers": config.training.dataloader_num_workers,
            "shard_size": config.data.shard_size,
            "num_shards_per_epoch": config.data.num_shards_per_epoch,
            "episode_sampling_rate": config.data.episode_sampling_rate,
            "video_backend": config.data.video_backend,
        }
        resolved_config_path.write_text(
            json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8"
        )

    logging.info(f"Saved config to {save_cfg_dir}")

    if os.environ.get("XPL_CONFIG_ONLY") == "1":
        logging.info("XPL_CONFIG_ONLY=1: resolved native config written; stopping before model/data initialization")
        return

    # Initialize wandb if configured, but only on the main process
    if config.training.use_wandb and global_rank == 0:
        # Add git commit hash and version info to config
        config_dict = {
            **config.__dict__,
            "git_commit_hash": os.environ.get("GROOT_COMMIT_HASH", "unknown"),
        }

        wandb.init(
            project=config.training.wandb_project,
            name=experiment_name,
            config=config_dict,
            tags=[config.data.mode],
        )

    # Setup model training pipeline.
    pipeline = MODEL_REGISTRY.get(type(config.model))(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, eval_dataset = pipeline.return_dataset()
    data_collator = pipeline.return_collator()
    processor = pipeline.return_processor()
    processor.save_pretrained(processor_dir)

    normalizer_evidence_path_raw = os.environ.get("XPL_NORMALIZER_EVIDENCE_PATH")
    if global_rank == 0 and normalizer_evidence_path_raw:
        from gr00t.data.utils import to_json_serializable

        normalizer = processor.state_action_processor
        normalizer_evidence_path = Path(normalizer_evidence_path_raw)
        normalizer_evidence_path.parent.mkdir(parents=True, exist_ok=True)
        normalizer_evidence_path.write_text(
            json.dumps(
                {
                    "use_percentiles": normalizer.use_percentiles,
                    "use_relative_action": normalizer.use_relative_action,
                    "norm_params": to_json_serializable(normalizer.norm_params),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # deepspeed config
    if config.training.num_gpus > 1 and not config.training.use_ddp:
        deepspeed_config = config.get_deepspeed_config()
    else:
        deepspeed_config = None

    # for now we will let batch_size override global_batch_size, in future we will deprecate batch_size
    if config.training.batch_size is None:
        per_device_train_batch_size = config.training.global_batch_size // config.training.num_gpus
    else:
        per_device_train_batch_size = config.training.batch_size

    # Create training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=config.training.max_steps,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=config.training.eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        lr_scheduler_type=config.training.lr_scheduler_type,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        save_strategy="steps",
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        save_only_model=config.training.save_only_model,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        tf32=config.training.tf32,
        gradient_checkpointing=config.training.gradient_checkpointing,
        optim=config.training.optim,
        dataloader_num_workers=config.training.dataloader_num_workers,
        report_to="wandb" if config.training.use_wandb else "none",
        seed=config.data.seed,
        deepspeed=deepspeed_config,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=config.training.ddp_bucket_cap_mb,
        eval_strategy=config.training.eval_strategy,
        eval_steps=config.training.eval_steps,
        batch_eval_metrics=True,
        remove_unused_columns=config.training.remove_unused_columns,
        ignore_data_skip=True,
    )

    # Create trainer
    trainer = Gr00tTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        multiprocessing_context=config.data.multiprocessing_context,
    )

    trainer.add_callback(
        CheckpointFormatCallback(
            run_name=experiment_name,
            exp_cfg_dir=save_cfg_dir,
            processor_dir=processor_dir,
        )
    )

    if os.environ.get("XPL_SAVE_FIRST_STEP_CHECKPOINT") == "1":
        trainer.add_callback(FirstStepCheckpointCallback())

    milestone_steps = os.environ.get("XPL_RETAIN_MILESTONE_STEPS", "")
    if milestone_steps:
        trainer.add_callback(
            MilestoneCheckpointCallback(
                {int(step) for step in milestone_steps.split(",") if step}
            )
        )

    if config.training.save_best_eval_metric_name != "":
        trainer.add_callback(
            BestMetricCheckpointCallback(
                metric_name=config.training.save_best_eval_metric_name,
                greater_is_better=config.training.save_best_eval_metric_greater_is_better,
                exp_cfg_dir=save_cfg_dir,
            )
        )

    if hasattr(train_dataset, "get_initial_actions"):
        initial_actions = train_dataset.get_initial_actions()
        if initial_actions:
            initial_actions_path = save_cfg_dir / INITIAL_ACTIONS_FILENAME
            save_initial_actions(initial_actions, initial_actions_path)
            logging.info(f"Saved {len(initial_actions)} initial actions to {initial_actions_path}")

    # Train
    logging.info("🚀 Starting training...")
    if config.training.enable_profiling:
        from functools import partial

        logging.info(f"{global_rank} Starting training with profiling...")

        def on_trace_ready_handler(trainer, profile_dir, prof):
            output_path = (
                profile_dir / f"trace_rank_{global_rank}_iter_{trainer.state.global_step}.json"
            )
            prof.export_chrome_trace(str(output_path))
            logging.info(f"Trace saved to {output_path}")

        profile_dir = output_dir / "profiling"
        profile_dir.mkdir(parents=True, exist_ok=True)

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(skip_first=10, wait=1, warmup=1, active=3, repeat=1),
            # profile_memory=True,
            with_stack=True,
            # record_shapes=True,
            on_trace_ready=partial(on_trace_ready_handler, trainer, profile_dir),
        ) as prof:
            trainer.add_callback(ProfCallback(prof=prof))
            train_result = trainer.train(
                resume_from_checkpoint=config.training.resume_from_checkpoint
            )
    else:
        train_result = trainer.train(
            resume_from_checkpoint=config.training.resume_from_checkpoint
        )

    metrics_path_raw = os.environ.get("XPL_TRAIN_METRICS_PATH")
    if global_rank == 0 and metrics_path_raw:
        metrics_path = Path(metrics_path_raw)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(
            json.dumps(
                {
                    "global_step": trainer.state.global_step,
                    "metrics": train_result.metrics,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    # The sparse-save formal run already has a complete final checkpoint at
    # max_steps. Avoid writing the same model weights a second time at the run root.
    if os.environ.get("XPL_SKIP_DUPLICATE_FINAL_MODEL_SAVE") == "1":
        final_checkpoint = output_dir / f"checkpoint-{trainer.state.global_step}"
        if not (final_checkpoint / "trainer_state.json").is_file():
            raise FileNotFoundError(f"Complete final checkpoint not found: {final_checkpoint}")
        logging.info("Final model is retained in checkpoint-%s", trainer.state.global_step)
    else:
        trainer.save_model()
        logging.info(f"Model saved to {output_dir}")

    if config.training.assert_loss_less_than is not None:
        final_loss = trainer.loss
        if final_loss.item() > config.training.assert_loss_less_than:
            raise AssertionError(
                f"Loss too high: {final_loss.item()} vs {config.training.assert_loss_less_than})"
            )

    # # Cleanup
    if hasattr(train_dataset, "close"):
        train_dataset.close()
    if eval_dataset is not None and hasattr(eval_dataset, "close"):
        eval_dataset.close()
    logging.info("Training completed!")
