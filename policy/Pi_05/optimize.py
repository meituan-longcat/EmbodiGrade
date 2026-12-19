"""Run native OpenPI optimization for a verified Pi05 Few-Shot conversion."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path

from policy.common.launch import gpu_list, native_interpreter, sha
from policy.common.prepare_data import read_config, read_json, write_json

from .openpi import BUNDLED_NATIVE, BUNDLED_PYTHON, DEFAULT_CONFIG, native_checkout, native_environment, selection_robot


def optimizer_flags(settings, gpus):
    fields = (
        "global_batch",
        "micro_batch",
        "data_parallel_replicas",
        "gradient_accumulation",
        "fsdp_devices",
        "steps",
        "save_interval",
        "keep_period",
    )
    if any(type(settings[field]) is not int or settings[field] < 1 for field in fields):
        raise ValueError("Optimizer batch, device, update and save settings must be positive integers")
    replicas = settings["data_parallel_replicas"]
    if settings["global_batch"] != settings["micro_batch"] * replicas * settings["gradient_accumulation"]:
        raise ValueError("Global batch must equal micro batch × data-parallel replicas × accumulation")
    if settings["gradient_accumulation"] != 1:
        raise ValueError("This native Pi05 trainer profile uses one optimizer update per batch")
    if len(gpus) != replicas * settings["fsdp_devices"]:
        raise ValueError("GPU count must match data-parallel replicas × FSDP devices")

    flags = {
        "batch-size": settings["global_batch"],
        "num-train-steps": settings["steps"],
        "save-interval": settings["save_interval"],
        "keep-period": settings["keep_period"],
        "num-workers": settings["num_workers"],
        "fsdp-devices": settings["fsdp_devices"],
        "seed": settings["seed"],
        "ema-decay": settings["ema_decay"],
    }
    for group, key in (("lr-schedule", "schedule"), ("optimizer", "adamw")):
        flags.update({f"{group}.{name.replace('_', '-')}": value for name, value in settings[key].items()})
    return [f"--{name}={value}" for name, value in flags.items()]


def train(args, profile):
    native = args.native_root.resolve(strict=True)
    revision = native_checkout(native, profile["native"])
    run = args.run_dir.resolve(strict=True)
    manifest = read_json(args.manifest)
    robot = selection_robot(manifest["dataset_version"], profile)
    conversion = read_json(run / "conversion.json")
    stats = run / "normalization"
    norm = stats / "dual_yam/norm_stats.json"
    checks = {
        "selection_sha256": args.manifest,
        "normalization_sha256": norm,
        "lineage_sha256": run / "dataset/meta/source_episodes.jsonl",
        "data_info_sha256": run / "dataset/meta/info.json",
    }
    if (
        conversion["native_revision"] != revision
        or any(conversion[key] != sha(path) for key, path in checks.items())
        or conversion["frames"] != manifest["selected_frames"]
        or conversion["episodes"] != manifest["selected_episodes"]
        or conversion["dataset_version"] != manifest["dataset_version"]
    ):
        raise ValueError("Conversion receipt, selection or native configuration do not match")
    normalization = read_json(stats / "dual_yam/normalization_manifest.json")
    pi05 = {**profile["pi05"], "robot": robot}
    if (
        normalization["action_horizon"] != pi05["action_horizon"]
        or normalization["env_cfg_type"] != robot
        or normalization["split"] != "train"
        or normalization["frames"] != manifest["selected_frames"]
    ):
        raise ValueError("Normalization must use the same action horizon and all selected training frames")

    weights = args.initial_weights.resolve(strict=True)
    assets = args.openpi_assets.resolve(strict=True)
    if not (assets / "big_vision/paligemma_tokenizer.model").is_file():
        raise FileNotFoundError("The supplied OpenPI assets lack the PaliGemma tokenizer")
    if not args.initial_weights_id.strip():
        raise ValueError("Provide an immutable upstream ID or digest for the initial weights")

    checkpoints = run / "checkpoints"
    optimizer = profile["optimizer"]
    if robot == "arx_x5":
        real = profile["arx_x5"]
        optimizer = {
            **optimizer,
            "steps": real["steps"],
            "save_interval": real["save_interval"],
            "schedule": {**optimizer["schedule"], "warmup_steps": real["warmup_steps"]},
        }
    flags = optimizer_flags(optimizer, args.gpus)
    limit = args.stop_after_updates
    if limit is not None and not 0 < limit < optimizer["steps"]:
        raise ValueError(
            "A bounded validation must stop after a positive number of updates before the final budget"
        )
    historical_epochs = (
        robot == "dual_yam"
        and manifest["selected_episodes"] == 950
        and manifest["selected_tasks"] == 95
        and manifest["selected_frames"] == 627702
        and optimizer["global_batch"] == 256
        and optimizer["steps"] == 24510
        and optimizer["save_interval"] == 2451
    )
    command = [
        native_interpreter(args.native_python),
        str(native / "policy/Pi_05/openpi/scripts/train.py"),
        pi05["config_name"],
        f"--exp-name={run.name}",
        "--data.repo-id=dataset",
        f"--data.assets.assets-dir={stats}",
        "--data.assets.asset-id=dual_yam",
        f"--weight-loader.params-path={weights}",
        f"--model.action-horizon={pi05['action_horizon']}",
        f"--checkpoint-dir-override={checkpoints}",
        "--no-overwrite",
        "--no-wandb-enabled",
        *flags,
    ]
    plan = {
        "native_revision": revision,
        "selection_sha256": conversion["selection_sha256"],
        "optimizer": optimizer,
        "policy": pi05,
        "gpus": args.gpus,
        "stop_after_updates": limit,
        "exact_resume_sampler": True,
        "historical_epoch_checkpoints": historical_epochs,
        "initial_weights_id": args.initial_weights_id,
        "openpi_assets": str(assets),
        "normalization_sha256": conversion["normalization_sha256"],
        "command": command,
    }
    plan_path = run / "training_plan.json"
    if args.resume:
        if read_json(plan_path) != plan or not checkpoints.is_dir():
            raise ValueError("Resume requires the original training plan and checkpoint directory")
        if not (run / "training_config.json").is_file():
            raise ValueError("Resume requires the original native training_config.json")
    elif checkpoints.exists():
        raise FileExistsError("Checkpoint directory already exists; use another run or resume")
    if args.plan:
        print(json.dumps({**plan, "resume": args.resume}, indent=2))
        return
    if not args.resume:
        write_json(plan_path, plan)

    env = native_environment(native, run)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, args.gpus)),
        HF_LEROBOT_HOME=str(run),
        HF_DATASETS_CACHE=str(run / "cache/datasets"),
        JAX_COMPILATION_CACHE_DIR=str(run / "cache/jax"),
        OPENPI_DATA_HOME=str(assets),
        OPENPI_EXACT_RESUME_SAMPLER="1",
    )
    for name in (
        "OPENPI_LOCAL_VALIDATION",
        "OPENPI_LOCAL_VALIDATION_STOP_AFTER_UPDATES",
        "OPENPI_V12_EPOCH_CHECKPOINTS",
        "OPENPI_V12_TRAIN_CONTRACT",
        "OPENPI_SAVE_FIRST_STEP",
    ):
        env.pop(name, None)
    if limit is not None:
        env.update(OPENPI_LOCAL_VALIDATION="1", OPENPI_LOCAL_VALIDATION_STOP_AFTER_UPDATES=str(limit))
    if historical_epochs:
        env.update(OPENPI_V12_EPOCH_CHECKPOINTS="1", OPENPI_V12_TRAIN_CONTRACT="dual_yam_sim_v1_2")
    # The native implementation owns the updates, scheduler, checkpoint layout and restore state.
    subprocess.run(
        [*command, "--resume" if args.resume else "--no-resume"],
        cwd=native / "policy/Pi_05/openpi",
        env=env,
        check=True,
    )
    saved = sorted(
        int(path.name)
        for path in checkpoints.iterdir()
        if path.name.isdecimal() and (path / "params").exists()
    )
    if not saved:
        raise ValueError("Native optimizer exited without a checkpoint containing policy parameters")
    receipt = {
        "plan_sha256": sha(plan_path),
        "checkpoint_steps": saved,
        "normalization_sha256": conversion["normalization_sha256"],
    }
    if limit is not None:
        validation = read_json(run / "local_validation_stop.json")
        step = validation["global_step"]
        if (
            validation["is_final"] is not False
            or step - validation["start_step"] != limit
            or validation["configured_num_train_steps"] != optimizer["steps"]
            or validation["checkpoint_step"] != step
            or step not in saved
        ):
            raise ValueError("Native validation did not stop at the expected saved update boundary")
        write_json(run / f"training_validation_{step}.json", {**receipt, **validation})
    else:
        if optimizer["steps"] not in saved:
            raise ValueError("Native optimizer did not save its configured final update")
        write_json(run / "training_complete.json", {**receipt, "is_final": True})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, default=BUNDLED_NATIVE)
    parser.add_argument("--native-python", type=Path, default=BUNDLED_PYTHON)
    parser.add_argument("--openpi-assets", type=Path, required=True)
    parser.add_argument("--initial-weights", type=Path, required=True)
    parser.add_argument("--initial-weights-id", required=True)
    parser.add_argument("--gpus", type=gpu_list, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after-updates",
        type=int,
        help="Save a bounded native validation checkpoint without shortening the configured schedule",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Validate inputs and print native argv without running the optimizer",
    )
    args = parser.parse_args(argv)
    try:
        profile = read_config(args.config)
        if args.plan:
            train(args, profile)
        else:
            with (args.run_dir / ".optimizer.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError("Another optimizer owns this run directory") from error
                train(args, profile)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
