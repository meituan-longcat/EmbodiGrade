"""Bind XR1 training phases to the same converted data and checkpoint identity."""

import argparse
import json
import os
from pathlib import Path

from mibot.data.exact_checkpoint import validate_exact_checkpoint
from mibot.data.exact_epoch import ExactEpochPlan, epoch_checkpoint_name
from XPolicyLab.policy.Xiaomi_Robotics_1.sft import v12_contract as contract


def native_phase(artifact, identity):
    plan = ExactEpochPlan(contract.FRAMES, contract.EPOCHS, contract.WORLD_SIZE, tail_micro_batch=contract.TAIL_BATCH)
    checkpoints = [artifact / epoch_checkpoint_name(plan, epoch) for epoch in range(1, contract.EPOCHS)]
    for terminal in (
        ("last.ckpt", "tail", contract.FINAL_STEP, "complete"),
        ("recovery_only/full_phase_final.ckpt", "full", contract.FULL_STEPS, "tail"),
    ):
        name, phase, step, status = terminal
        candidate = artifact / name
        if candidate.exists():
            if any(not path.is_dir() for path in checkpoints):
                raise ValueError(f"Missing retained epoch checkpoint before {candidate}")
            validate_exact_checkpoint(
                candidate, plan=plan, expected_phase=phase, expected_step=step,
                train_metadata_identity=identity, checkpoint_protocol=contract.CHECKPOINT_PROTOCOL,
            )
            return status, step, str(candidate)
    saved = [index for index, path in enumerate(checkpoints) if path.exists()]
    if not saved:
        return "full", 0, "null"
    if saved != list(range(saved[-1] + 1)):
        raise ValueError("Retained epoch checkpoint sequence has gaps")
    index = saved[-1]
    step = contract.EPOCH_CHECKPOINT_STEPS[index]
    validate_exact_checkpoint(
        checkpoints[index], plan=plan, expected_phase="full", expected_step=step,
        train_metadata_identity=identity, checkpoint_protocol=contract.CHECKPOINT_PROTOCOL,
    )
    return "full", step, str(checkpoints[index])


def validation_phase(artifact, identity, stop):
    plan = ExactEpochPlan(
        contract.FRAMES, contract.EPOCHS, contract.WORLD_SIZE, tail_micro_batch=contract.TAIL_BATCH
    )
    if not 2 <= stop < plan.full_steps:
        raise ValueError("Validation stop must be a nonterminal optimizer step of at least 2")
    checkpoint_pattern = "validation_step_" + "[0-9]" * 8 + ".ckpt"
    candidates = sorted(artifact.glob(checkpoint_pattern))
    if not candidates:
        return "full", 0, "null"
    latest = candidates[-1]
    step = int(latest.stem.removeprefix("validation_step_"))
    marker = validate_exact_checkpoint(
        latest, plan=plan, expected_phase="full", expected_step=step,
        train_metadata_identity=identity, checkpoint_protocol=contract.CHECKPOINT_PROTOCOL,
    )
    if marker["validation_only"] is not True or marker["validation_stop_after"] != step:
        raise ValueError("Validation checkpoint must record exactly its own stop step")
    if stop < step:
        raise ValueError("Validation stop precedes the saved optimizer step")
    return ("validation_complete" if step == stop else "full"), step, str(latest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    identity = contract.train_identity(args.dataset)
    output = args.output.resolve()
    artifact = output / "project_xr1" / contract.ROBOT
    validation_stop = os.environ.get("MIBOT_V12_VALIDATION_STOP_AFTER")
    record = {
        "dataset_contract": contract.CONTRACT,
        "checkpoint_protocol": contract.CHECKPOINT_PROTOCOL,
        "epochs": contract.EPOCHS,
        "source_samples": contract.FRAMES,
        "optimizer_budget": contract.FINAL_STEP,
        "eef_reframe": "identity",
        "epoch_checkpoint_steps": list(contract.EPOCH_CHECKPOINT_STEPS),
        "train_metadata_identity": identity,
        "base_identity": contract.official_base_identity(args.weights),
    }
    if validation_stop:
        record["validation_only"] = True
        phase, completed, checkpoint = validation_phase(artifact, identity, int(validation_stop))
    else:
        phase, completed, checkpoint = native_phase(artifact, identity)

    path = output / "xpolicy_v12_contract.json"
    if args.resume:
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError("Training inputs differ from the existing run")
    else:
        output.mkdir(parents=True, exist_ok=False)
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    print(phase, completed, checkpoint, contract.ROBOT, contract.WARMUP_STEPS,
          contract.FULL_STEPS, contract.FINAL_STEP, contract.TAIL_BATCH, contract.TAIL_SAMPLES, sep="\t")


if __name__ == "__main__":
    main()
