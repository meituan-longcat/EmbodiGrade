"""Run the bundled Pi0 converter and native OpenPI training recipe."""

import argparse
import fcntl
import json
import os
import subprocess
import tempfile
from pathlib import Path

from policy.common.launch import gpu_list, native_interpreter, sha
from policy.common.prepare_data import SCHEMA, dataset_robot, read_json, read_jsonl, write_json
from policy.common.registry import source_revision
from policy.common.split_view import build_split_view

MODEL_ROOT = Path(__file__).resolve().parent
ROOT = MODEL_ROOT / "runtime/XPolicyLab"
POLICY = ROOT / "policy/Pi_0"
OPENPI = POLICY / "openpi"
NATIVE_PYTHON = MODEL_ROOT / ".venv/bin/python"
LEGACY_PYTHON = OPENPI / ".venv/bin/python"
if not NATIVE_PYTHON.is_file() and LEGACY_PYTHON.is_file():
    NATIVE_PYTHON = LEGACY_PYTHON
TRAIN_CONFIG = "pi0_base_aloha_full_sim_arx-x5_seed_0"
SAVE_INTERVALS = {"dual_yam": 2_451, "arx_x5": 301}


def training_environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        map(str, (ROOT, OPENPI / "src", OPENPI / "packages/openpi-client/src"))
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def selection(path):
    manifest = read_json(path)
    if manifest["schema"] != SCHEMA:
        raise ValueError("Pi0 expects a Few-Shot selection manifest")
    episodes = manifest["episodes"]
    if (
        len(episodes) != manifest["selected_episodes"]
        or sum(row["length"] for row in episodes) != manifest["selected_frames"]
    ):
        raise ValueError("Selection counts differ from the selected episode rows")
    return manifest, dataset_robot(manifest["dataset_version"])


def convert(args, run):
    manifest, robot = selection(args.manifest)
    version = manifest["dataset_version"]
    data, stats = run / "dataset", run / "normalization"
    if data.exists() or stats.exists():
        raise FileExistsError("Use a new run directory for conversion")
    env = training_environment()
    env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    python = native_interpreter(args.native_python)

    with tempfile.TemporaryDirectory(prefix=".training-split-", dir=run) as stage:
        view = Path(stage) / "split"
        build_split_view(args.train_root.resolve(strict=True), manifest["episodes"], view, version=version)
        subprocess.run(
            [
                python, str(POLICY / "sft/convert.py"), "--split-root", str(view),
                "--dataset-kind", version if robot == "arx_x5" else "dual_yam_generalization_v1",
                "--env-cfg-type", robot,
                "--split", "train", "--preserve-videos", "--output", str(data),
            ],
            env=env,
            check=True,
        )
    expected = [(row["episode_index"], row["prompt"]) for row in manifest["episodes"]]
    lineage = read_jsonl(data / "meta/source_episodes.jsonl")
    if [(row["source_episode_index"], row["prompt"]) for row in lineage] != expected:
        raise ValueError("Native Pi0 conversion does not match the selected episodes")
    subprocess.run(
        [
            python, str(POLICY / "sft/norm_stats.py"), "--dataset", str(data),
            "--output", str(stats), "--asset-id", "dual_yam", "--env-cfg-type", robot,
        ],
        env=env,
        check=True,
    )
    normalization = read_json(stats / "dual_yam/normalization_manifest.json")
    if (
        normalization["frames"] != manifest["selected_frames"]
        or normalization["split"] != "train"
        or normalization["env_cfg_type"] != robot
    ):
        raise ValueError("Native Pi0 normalization must cover all selected training frames")
    write_json(
        run / "conversion.json",
        {
            "dataset_version": version,
            "selection_sha256": sha(args.manifest),
            "normalization_sha256": sha(stats / "dual_yam/norm_stats.json"),
            "data_info_sha256": sha(data / "meta/info.json"),
            "lineage_sha256": sha(data / "meta/source_episodes.jsonl"),
            "native_revision": source_revision("Pi_0", "XPolicyLabTrain"),
            "episodes": len(lineage),
            "frames": normalization["frames"],
        },
    )


def saved_steps(checkpoints):
    if not checkpoints.is_dir():
        return []
    return sorted(
        int(path.name)
        for path in checkpoints.iterdir()
        if path.name.isdecimal()
        and (path / "params").is_dir()
        and (path / "train_state").is_dir()
    )


def optimize(args, run):
    manifest, robot = selection(args.manifest)
    save_interval = SAVE_INTERVALS[robot]
    train_steps = 10 * save_interval
    conversion = read_json(run / "conversion.json")
    data, stats = run / "dataset", run / "normalization"
    if conversion["selection_sha256"] != sha(args.manifest) or any(
        conversion[key] != sha(path)
        for key, path in (
            ("normalization_sha256", stats / "dual_yam/norm_stats.json"),
            ("data_info_sha256", data / "meta/info.json"),
            ("lineage_sha256", data / "meta/source_episodes.jsonl"),
        )
    ):
        raise ValueError("Training inputs differ from the saved Pi0 conversion receipt")
    if (
        args.fsdp_devices <= 0
        or len(args.gpus) % args.fsdp_devices
        or args.global_batch <= 0
        or args.global_batch % len(args.gpus)
        or args.workers < 0
    ):
        raise ValueError("Use a compatible batch size, FSDP device count and data worker count")
    if args.stop_after_updates is not None and not 0 < args.stop_after_updates < train_steps:
        raise ValueError("A bounded run must stop before the configured final update")
    weights = args.initial_weights.resolve(strict=True)
    assets = args.openpi_assets.resolve(strict=True)
    if not weights.is_dir() or not args.initial_weights_id.strip():
        raise ValueError("Supply the native initial params directory and its immutable artifact ID")
    if not (assets / "big_vision/paligemma_tokenizer.model").is_file():
        raise FileNotFoundError("OpenPI assets are missing big_vision/paligemma_tokenizer.model")

    checkpoints = run / "checkpoints"
    historical = (
        robot == "dual_yam"
        and manifest["selected_episodes"] == 950
        and manifest["selected_tasks"] == 95
        and manifest["selected_frames"] == 627_702
        and len(args.gpus) == 8
        and args.global_batch == 256
        and args.fsdp_devices == 2
    )
    python = native_interpreter(args.native_python)
    command = [
        python, str(OPENPI / "scripts/train.py"), TRAIN_CONFIG,
        f"--exp-name={run.name}", "--data.repo-id=dataset",
        f"--data.assets.assets-dir={stats}", "--data.assets.asset-id=dual_yam",
        f"--weight-loader.params-path={weights}", f"--batch-size={args.global_batch}",
        f"--num-train-steps={train_steps}", f"--save-interval={save_interval}",
        *([f"--lr-schedule.warmup-steps={save_interval}"] if robot == "arx_x5" else []),
        f"--fsdp-devices={args.fsdp_devices}", f"--num-workers={args.workers}", "--keep-period=1",
        "--log-interval=10", "--seed=0", f"--checkpoint-dir-override={checkpoints}",
        "--no-overwrite", "--no-wandb-enabled",
    ]
    nccl = args.nccl_library.resolve(strict=True) if args.nccl_library else None
    if nccl is not None and not nccl.is_file():
        raise ValueError("The requested NCCL runtime must be a local library file")
    plan = {
        "command": command,
        "conversion_sha256": sha(run / "conversion.json"),
        "native_revision": conversion["native_revision"],
        "gpus": args.gpus,
        "initial_weights_id": args.initial_weights_id,
        "openpi_assets": str(assets),
        "stop_after_updates": args.stop_after_updates,
        "historical_epochs": historical,
        "nccl_library": str(nccl) if nccl else None,
    }
    if args.plan:
        print(json.dumps({**plan, "resume": args.resume}, indent=2))
        return

    plan_path = run / "training_plan.json"
    steps = saved_steps(checkpoints)
    if args.resume:
        if not steps or read_json(plan_path) != plan:
            raise ValueError("Resume requires the original training plan and a saved optimizer state")
    elif checkpoints.exists() or (plan_path.exists() and read_json(plan_path) != plan):
        raise FileExistsError("Use a new training run directory or resume the saved run")
    else:
        write_json(plan_path, plan)

    env = training_environment()
    for name in (
        "OPENPI_LOCAL_VALIDATION", "OPENPI_LOCAL_VALIDATION_STOP_AFTER_UPDATES",
        "OPENPI_V12_TRAIN_CONTRACT", "OPENPI_SAVE_FIRST_STEP", "OPENPI_V12_EPOCH_CHECKPOINTS", "OPENPI_ALLOW_NO_CHECKPOINT_RESTART",
    ):
        env.pop(name, None)
    expected_start = steps[-1] + 1 if args.resume else 0
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(map(str, args.gpus)),
        HF_LEROBOT_HOME=str(run),
        HF_DATASETS_CACHE=str(run / "cache/datasets"),
        HF_HUB_OFFLINE="1",
        JAX_COMPILATION_CACHE_DIR=str(run / "cache/jax"),
        OPENPI_DATA_HOME=str(assets),
        OPENPI_EXPECTED_START_STEP=str(expected_start),
        OPENPI_RESUMABLE_RUN="1",
    )
    if historical:
        env.update(OPENPI_V12_TRAIN_CONTRACT="dual_yam_sim_v1_2", OPENPI_V12_EPOCH_CHECKPOINTS="1")
    if args.stop_after_updates is not None:
        env.update(
            OPENPI_LOCAL_VALIDATION="1",
            OPENPI_LOCAL_VALIDATION_STOP_AFTER_UPDATES=str(args.stop_after_updates),
        )
    if nccl:
        previous = env.get("LD_PRELOAD", "")
        env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(nccl), previous)))
    subprocess.run([*command, "--resume" if args.resume else "--no-resume"], cwd=OPENPI, env=env, check=True)

    steps = saved_steps(checkpoints)
    if args.stop_after_updates is not None:
        validation = read_json(run / "local_validation_stop.json")
        if (
            validation["is_final"] is not False
            or validation["start_step"] != expected_start
            or validation["global_step"] != expected_start + args.stop_after_updates
            or validation["checkpoint_step"] != validation["global_step"] - 1
            or validation["checkpoint_step"] not in steps
        ):
            raise ValueError("Native Pi0 bounded run did not save its expected update")
        receipt_name = (
            f"training_validation_{validation['global_step']}.json"
            if args.resume else "training_validation.json"
        )
        write_json(run / receipt_name, {**validation, "plan_sha256": sha(plan_path)})
    else:
        if train_steps - 1 not in steps:
            raise ValueError("Native Pi0 completed without a checkpoint from the configured final update")
        write_json(
            run / "training_complete.json",
            {"is_final": True, "checkpoint_steps": steps, "plan_sha256": sha(plan_path)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("convert")
    prepare.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    train = commands.add_parser("optimize")
    train.add_argument("--initial-weights", type=Path, required=True)
    train.add_argument("--initial-weights-id", required=True)
    train.add_argument("--openpi-assets", type=Path, required=True)
    train.add_argument("--gpus", type=gpu_list, required=True)
    train.add_argument("--fsdp-devices", type=int, default=2)
    train.add_argument("--global-batch", type=int, default=256)
    train.add_argument("--workers", type=int, default=16)
    train.add_argument("--nccl-library", type=Path)
    train.add_argument("--stop-after-updates", type=int)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--plan", action="store_true")
    for command in (prepare, train):
        command.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--native-python", type=Path, default=NATIVE_PYTHON)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    try:
        if args.action == "optimize" and args.plan:
            optimize(args, run)
            return
        run.mkdir(parents=True, exist_ok=True)
        with (run / ".pi0.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "convert":
                convert(args, run)
            else:
                optimize(args, run)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
