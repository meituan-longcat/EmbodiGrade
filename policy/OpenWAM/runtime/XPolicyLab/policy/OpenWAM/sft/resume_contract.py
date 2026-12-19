"""Fail-closed same-run resume gate for dual_yam OpenWAM stages.

Only a completed native Accelerate state at step zero or an epoch boundary is
usable. Work logged after that state is uncommitted and is discarded before the
next attempt; the model/optimizer/scheduler/RNG are restored by OpenWAM itself.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

try:
    from .identity_contract import file_metadata, identity_mode
except ImportError:
    from identity_contract import file_metadata, identity_mode


MICRO_STEPS_PER_EPOCH = 15315
OPT_STEPS_PER_EPOCH = 1915
SIM_MICRO_STEPS_PER_EPOCH = 14648
SIM_OPT_STEPS_PER_EPOCH = 1831
NUM_EPOCHS = 10
WORLD_SIZE = 8
OPT_CHECKPOINT_INTERVAL = 2000
EXPECTED_WEIGHT_BYTES = 24813767464
REAL_STAGE = "dualyam_real_10epoch"
SIM_STAGE = "dualyam_sim_10epoch"
V12_SIM_STAGE = "dualyam_sim_v12_10epoch"
METRICS_HEADER = [
    "global_step", "opt_step", "epoch", "loss", "loss_video", "loss_action",
    "grad_norm", "lr", "optimizer_seconds", "data_wait_seconds", "micro_steps",
]
WAIT_HEADER = ["global_step", "opt_step", "rank", "micro_steps", "data_wait_seconds"]


def epoch_steps(stage: str = REAL_STAGE) -> tuple[int, int]:
    if stage == REAL_STAGE:
        return MICRO_STEPS_PER_EPOCH, OPT_STEPS_PER_EPOCH
    if stage == SIM_STAGE:
        return SIM_MICRO_STEPS_PER_EPOCH, SIM_OPT_STEPS_PER_EPOCH
    if stage == V12_SIM_STAGE:
        # v1.2: 627702 frames - 950 terminal anchors = 626752 windows.
        # Native micro=4, 8 ranks, Accelerate epoch-tail accumulation flush.
        return 19586, 2449
    raise ValueError(f"unsupported dual_yam recovery stage: {stage!r}")


def micro_step_at_optimizer_step(opt_step: int, stage: str = REAL_STAGE) -> int:
    """Map the native optimizer counter to its exact micro-step after epoch flushes."""
    micro_per_epoch, opt_per_epoch = epoch_steps(stage)
    if not 1 <= opt_step <= NUM_EPOCHS * opt_per_epoch:
        raise ValueError(f"optimizer step is outside the 10-epoch contract: {opt_step}")
    epoch, within = divmod(opt_step - 1, opt_per_epoch)
    return epoch * micro_per_epoch + min((within + 1) * 8, micro_per_epoch)


def optimizer_checkpoint_steps(stage: str = REAL_STAGE) -> dict[int, int]:
    """Nine eval-curve weight snapshots at 2k, 4k, ..., 18k updates."""
    _, opt_per_epoch = epoch_steps(stage)
    return {
        opt: micro_step_at_optimizer_step(opt, stage)
        for opt in range(OPT_CHECKPOINT_INTERVAL, NUM_EPOCHS * opt_per_epoch, OPT_CHECKPOINT_INTERVAL)
    }


def validate_final_resume_provenance(
    config: dict,
    config_path: Path,
    native_run: Path,
    micro_steps_per_epoch: int,
    optimizer_steps_per_epoch: int,
) -> None:
    """Validate a completed retry even if its older source state was pruned."""
    resume_checkpoint = config.get("resume_checkpoint")
    if not resume_checkpoint:
        if int(config.get("attempt_count", 1)) != 1:
            raise ValueError("multi-attempt run has no recorded native resume state")
        return
    state = Path(resume_checkpoint).resolve(strict=False)
    run = native_run.resolve(strict=True)
    if state.parent != run:
        raise ValueError(f"resume state belongs to another native run: {state}")
    events_path = config_path.parent / "resume_events.jsonl"
    if not events_path.is_file():
        raise ValueError(f"missing resume event log: {events_path}")
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    event = events[-1] if events else {}
    step = int(event.get("global_step", -1))
    opt_step = int(event.get("opt_step", -1))
    if (
        event.get("resume_dir") != str(state)
        or int(event.get("attempt", -1)) != int(config["attempt_count"])
        or step < 0
        or step % micro_steps_per_epoch
        or opt_step != step // micro_steps_per_epoch * optimizer_steps_per_epoch
    ):
        raise ValueError(f"missing exact same-run resume event for {state}")
    # The native retention policy removes superseded completed states. If the
    # source state still exists, its atomic marker must agree with the event.
    if state.exists():
        marker = state / "trainer_state.json"
        if not marker.is_file():
            raise ValueError(f"surviving resume state lacks an atomic marker: {state}")
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if int(meta["global_step"]) != step or int(meta["opt_step"]) != opt_step:
            raise ValueError(f"resume event and native marker disagree: {state}")


def sha256_file(path: Path) -> str:
    if identity_mode() == "metadata":
        return json.dumps(file_metadata(path), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_digest(source_root: Path, adapter_dir: Path, *, gripper_target: str = "next_state") -> str:
    """Hash contents, not mount-path spellings, across retry attempts."""
    files = [
        source_root / "scripts/train.py",
        source_root / "openwam/dataloader/robodojo.py",
        source_root / "openwam/dataloader/robodojo_contract.py",
        source_root / "openwam/train/openwam_trainer.py",
        source_root / "openwam/train/utils/checkpointing.py",
        source_root / "openwam/train/utils/seeding.py",
        source_root / "configs/train.yaml",
        source_root / "configs/dataloader/robodojo.yaml",
        adapter_dir / "train_entry.py",
        adapter_dir / "train.sh",
        adapter_dir / "native_real.py",
        adapter_dir / "resume_contract.py",
    ]
    if gripper_target == "dual_yam_command_v1":
        files.append(adapter_dir / "gripper_targets.py")
    elif gripper_target != "next_state":
        raise ValueError(f"unsupported gripper target protocol: {gripper_target!r}")
    if identity_mode() == "metadata":
        files.append(adapter_dir / "identity_contract.py")
        entries = {
            ("source/" if source_root in path.parents else "adapter/")
            + path.relative_to(source_root if source_root in path.parents else adapter_dir).as_posix():
            file_metadata(path, include_path=False)
            for path in files
        }
        return json.dumps(entries, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(source_root if source_root in path.parents else adapter_dir).as_posix().encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _read_csv(
    path: Path, header: list[str], committed: int, rank: int | None = None,
    stage: str = REAL_STAGE,
) -> tuple[list[dict], int]:
    if not path.is_file():
        if committed == 0:
            return [], 0
        raise ValueError(f"missing committed evidence: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != header:
            raise ValueError(f"evidence header mismatch: {path}")
        rows = list(reader)
    if len(rows) < committed:
        raise ValueError(f"evidence shorter than full state: {path}, {len(rows)} < {committed}")
    for index, row in enumerate(rows[:committed], start=1):
        expected_micro = micro_step_at_optimizer_step(index, stage)
        if int(row["opt_step"]) != index or int(row["global_step"]) != expected_micro:
            raise ValueError(f"committed evidence discontinuity: {path}, row {index}")
        if rank is not None and int(row["rank"]) != rank:
            raise ValueError(f"wrong rank in committed evidence: {path}, row {index}")
    return rows, len(rows) - committed


def _trim_csv(path: Path, header: list[str], rows: list[dict], committed: int) -> None:
    if len(rows) == committed:
        return
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=path.name + ".resume_tmp.", dir=path.parent,
        newline="", encoding="utf-8", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows[:committed])
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def inspect(args: argparse.Namespace, *, prepare: bool) -> dict:
    stage = getattr(args, "stage", REAL_STAGE)
    gripper_target = getattr(args, "gripper_target", os.environ.get("OPENWAM_GRIPPER_TARGET", "next_state"))
    if gripper_target not in {"next_state", "dual_yam_command_v1"}:
        raise ValueError(f"unsupported gripper target protocol: {gripper_target!r}")
    command_targets = gripper_target == "dual_yam_command_v1"
    stats_filename = (
        "robodojo_real_dual_yam_command_v1_normalization_stats.npy" if command_targets
        else "robodojo_real_dual_yam_normalization_stats.npy"
    )
    micro_per_epoch, opt_per_epoch = epoch_steps(stage)
    output = args.output_root.resolve(strict=False)
    if not output.exists():
        if prepare:
            raise ValueError("cannot prepare a missing run")
        return {"mode": "fresh", "resume_dir": None, "global_step": 0, "opt_step": 0}
    if not output.is_dir():
        raise ValueError(f"output is not a directory: {output}")
    config_path = output / "run_config.json"
    if not config_path.is_file():
        raise ValueError(f"existing output has no run_config.json; refusing overwrite: {output}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {
        "stage": stage,
        "dataset_root": str(args.dataset_root.resolve(strict=True)),
        "native_checkpoint": str(args.native_ckpt.resolve(strict=True)),
        "source_root": str(args.source_root.resolve(strict=True)),
        "native_weights_sha256": args.native_weights_sha256,
        "native_config_sha256": args.native_config_sha256,
        "native_train_config_sha256": sha256_file(args.source_root / "configs/train.yaml"),
        "native_data_config_sha256": sha256_file(args.source_root / "configs/dataloader/robodojo.yaml"),
        "code_contract_sha256": code_digest(args.source_root, args.adapter_dir, gripper_target=gripper_target),
        "dataset_summary_sha256": sha256_file(args.dataset_root / "meta/conversion_summary.json"),
        "dataset_stats_sha256": sha256_file(args.dataset_root / "meta" / stats_filename),
        "world_size": WORLD_SIZE,
        "micro_batch_size": 4,
        "gradient_accumulation_steps": 8,
        "global_batch_size": 256,
        "accumulation_mode": "native_epoch",
        "optimizer_steps": NUM_EPOCHS * opt_per_epoch,
        "native_micro_steps": NUM_EPOCHS * micro_per_epoch,
        "native_num_epochs": NUM_EPOCHS,
        "native_micro_steps_per_epoch": micro_per_epoch,
        "optimizer_checkpoint_interval": OPT_CHECKPOINT_INTERVAL,
        "action_type": "ee",
        "env_cfg_type": "dual_yam",
        "dataset_variant": "real",
        "training_target": (
            "next_achieved_state.eef_with_current_gripper_command" if command_targets
            else "next_achieved_state.eef"
        ),
        "seed": 42,
    }
    if command_targets:
        expected["gripper_target_protocol"] = gripper_target
    if identity_mode() == "metadata":
        expected["identity_mode"] = "metadata"
        expected["native_weights_identity"] = file_metadata(args.native_ckpt / "checkpoint_step_154000.safetensors")
        expected["native_config_identity"] = file_metadata(args.native_ckpt / "config.yaml")
        for key in (
            "native_train_config_sha256", "native_data_config_sha256", "code_contract_sha256",
            "dataset_summary_sha256", "dataset_stats_sha256",
        ):
            value = expected[key]
            expected[key.removesuffix("_sha256") + "_identity"] = json.loads(value)
            expected[key] = None
    if stage == SIM_STAGE:
        expected["source_domain"] = "eva_sim"
    mismatch = {key: (config.get(key), value) for key, value in expected.items() if config.get(key) != value}
    if mismatch:
        raise ValueError(f"same-run resume identity mismatch: {mismatch}")
    if config.get("status") == "complete":
        checkpoint = Path(config.get("checkpoint_dir", ""))
        timing = Path(config.get("timing_file", ""))
        index = output / "checkpoint_index.json"
        if not (checkpoint / f"checkpoint_step_{NUM_EPOCHS * micro_per_epoch}.safetensors").is_file() or not timing.is_file():
            raise ValueError("completed run has missing final evidence")
        if not index.is_file():
            raise ValueError("completed run has no optimizer checkpoint index")
        inventory = json.loads(index.read_text(encoding="utf-8"))
        indexed = {
            int(item["optimizer_step"]): int(item["native_micro_step"])
            for item in inventory.get("eval_milestones", [])
        }
        if (
            inventory.get("stage") != stage
            or indexed != optimizer_checkpoint_steps(stage)
            or inventory.get("optimizer_interval") != OPT_CHECKPOINT_INTERVAL
        ):
            raise ValueError("completed run optimizer checkpoint index drifted")
        for opt, micro in optimizer_checkpoint_steps(stage).items():
            weights = checkpoint / f"checkpoint_step_{micro}.safetensors"
            if not weights.is_file() or weights.stat().st_size != EXPECTED_WEIGHT_BYTES:
                raise ValueError(f"completed run has missing optimizer checkpoint {opt}: {weights}")
        return {"mode": "complete", "resume_dir": None, "global_step": NUM_EPOCHS * micro_per_epoch, "opt_step": NUM_EPOCHS * opt_per_epoch}
    if config.get("status") not in {"running", "failed"}:
        raise ValueError(f"run status is not recoverable: {config.get('status')!r}")

    run_dirs = [p for p in output.iterdir() if p.is_dir() and (p / "config.yaml").is_file()]
    if len(run_dirs) != 1:
        raise ValueError(f"expected exactly one native run dir, found {run_dirs}")
    run_dir = run_dirs[0]
    if not (run_dir / "normalization_stats.npy").is_file():
        raise ValueError(f"native run stats missing: {run_dir}")
    states = []
    for path in run_dir.glob("accel_state_step_*"):
        marker = path / "trainer_state.json"
        if not marker.is_file():
            continue
        meta = json.loads(marker.read_text(encoding="utf-8"))
        step = int(meta["global_step"])
        if path.name != f"accel_state_step_{step}":
            raise ValueError(f"full-state directory/metadata mismatch: {path}")
        if step < 0 or step > NUM_EPOCHS * micro_per_epoch or step % micro_per_epoch:
            raise ValueError(f"full state is not an epoch-boundary recovery point: {path}")
        completed_epochs = step // micro_per_epoch
        expected_opt = completed_epochs * opt_per_epoch
        expected_epoch = max(0, completed_epochs - 1)
        if int(meta["opt_step"]) != expected_opt or int(meta["epoch"]) != expected_epoch:
            raise ValueError(f"full-state optimizer/epoch metadata mismatch: {path}: {meta}")
        if step and not (run_dir / f"checkpoint_step_{step}.safetensors").is_file():
            raise ValueError(f"full state has no matching weights: {path}")
        states.append((step, expected_opt, path))
    if not states:
        raise ValueError("existing run has no complete full state; retry cannot safely continue")
    step, opt_step, state = max(states)
    for milestone_opt, milestone_micro in optimizer_checkpoint_steps(stage).items():
        if milestone_opt > opt_step:
            continue
        weights = run_dir / f"checkpoint_step_{milestone_micro}.safetensors"
        if not weights.is_file() or weights.stat().st_size != EXPECTED_WEIGHT_BYTES:
            raise ValueError(f"committed optimizer checkpoint {milestone_opt} is missing: {weights}")
    stale_artifacts = []
    for path in run_dir.glob("checkpoint_step_*.safetensors"):
        suffix = path.name.removeprefix("checkpoint_step_").removesuffix(".safetensors")
        if suffix.isdigit() and int(suffix) > step:
            stale_artifacts.append(path)
    for path in run_dir.glob("accel_state_step_*"):
        suffix = path.name.removeprefix("accel_state_step_")
        if suffix.isdigit() and int(suffix) > step:
            stale_artifacts.append(path)
    stale_artifacts.sort(key=lambda path: path.name)
    evidence = [(run_dir / "optimizer_metrics.csv", METRICS_HEADER, None)]
    evidence += [(run_dir / f"data_wait_rank{rank}.csv", WAIT_HEADER, rank) for rank in range(WORLD_SIZE)]
    checked = []
    for path, header, rank in evidence:
        rows, dropped = _read_csv(path, header, opt_step, rank, stage)
        checked.append((path, header, rows, dropped))
    if prepare:
        attempt = int(config.get("attempt_count", 1)) + 1
        quarantined = []
        if stale_artifacts:
            quarantine = Path(tempfile.mkdtemp(prefix=f"uncommitted_attempt_{attempt}_", dir=run_dir))
            for path in stale_artifacts:
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError(f"refusing unexpected uncommitted artifact: {path}")
                os.replace(path, quarantine / path.name)
                quarantined.append(str(quarantine / path.name))
        for path, header, rows, dropped in checked:
            if dropped:
                _trim_csv(path, header, rows, opt_step)
        event = {
            "attempt": attempt,
            "resume_dir": str(state),
            "global_step": step,
            "opt_step": opt_step,
            "discarded_uncommitted_rows": {path.name: dropped for path, _, _, dropped in checked},
            "quarantined_uncommitted_artifacts": quarantined,
        }
        with (output / "resume_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        config.update(status="running", attempt_count=attempt, resume_checkpoint=str(state))
        with tempfile.NamedTemporaryFile(
            mode="w", prefix=config_path.name + ".resume_tmp.", dir=config_path.parent,
            encoding="utf-8", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(config, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, config_path)
    return {"mode": "resume", "resume_dir": str(run_dir), "global_step": step, "opt_step": opt_step}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inspect", "prepare"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--native-ckpt", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--native-weights-sha256", required=True)
    parser.add_argument("--native-config-sha256", required=True)
    parser.add_argument("--stage", choices=(REAL_STAGE, SIM_STAGE), default=REAL_STAGE)
    parser.add_argument("--gripper-target", choices=("next_state", "dual_yam_command_v1"),
                        default=os.environ.get("OPENWAM_GRIPPER_TARGET", "next_state"))
    args = parser.parse_args()
    print(json.dumps(inspect(args, prepare=args.mode == "prepare"), sort_keys=True))


if __name__ == "__main__":
    main()
