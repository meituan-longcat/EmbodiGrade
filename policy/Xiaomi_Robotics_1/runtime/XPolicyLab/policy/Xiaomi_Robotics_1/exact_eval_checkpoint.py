"""Fail-closed selection of one Xiaomi dual_yam evaluation state.

Only the model-state shard is loaded for inference.  Its sibling metadata and
optimizer shards are checked to establish that the source was an atomically
published checkpoint from the same exact-epoch run; none are copied.
"""

from __future__ import annotations

import json
from pathlib import Path


DOMAIN_STEPS = {
    "real_robot": {"episodes": 1054, "samples": 491114, "full": 19184, "tail": 36,
                   "tail_micro_batch": 8},
    "eva_sim": {"episodes": 969, "samples": 469699, "full": 18347, "tail": 158,
                "tail_micro_batch": 5},
}
_IDENTITY_AXES = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def select_arx_epoch(checkpoint: Path, epoch: int | None, step: int | None) -> Path:
    """Bind an ARX epoch directory to its own model shard and training configuration."""
    metadata = json.loads((checkpoint / "xpolicy_exact_checkpoint.json").read_text(encoding="utf-8"))
    identity = metadata["train_metadata_identity"]
    saved_epoch, saved_step = metadata["epoch_index"], metadata["optimizer_step"]
    if (metadata["checkpoint_protocol"] != "arx_x5_real_v14_epoch_v1"
            or identity["eef_semantics"]["robot_type"] != "arx_x5"
            or identity["eef_reframe"] != "identity"
            or checkpoint.name != f"epoch_{saved_epoch:02d}_step_{saved_step:08d}.ckpt"
            or epoch is not None and epoch != saved_epoch
            or step is not None and step != saved_step):
        raise ValueError("The Xiaomi ARX checkpoint, epoch or optimizer step differs from its metadata")
    state = checkpoint / "checkpoint/mp_rank_00_model_states.pt"
    for path in (checkpoint.parent / "config.py", state):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    return state


def parse_optimizer_step(value: object) -> int | None:
    if value is None or str(value).strip().lower() in {"", "none", "null"}:
        return None
    text = str(value).strip()
    if not text.isdecimal() or int(text) < 1:
        raise ValueError(f"checkpoint_optimizer_step must be positive, got {value!r}")
    step = int(text)
    terminal = {19184, 19185, 18347, 18348}
    if step not in terminal and (step >= 18347 or step % 2000):
        raise ValueError(f"step {step} is not a dual_yam 2k or terminal checkpoint")
    return step


def checkpoint_name(step: int) -> str:
    if step in (19185, 18348):
        return "last.ckpt"
    if step in (19184, 18347):
        return "full_phase_final.ckpt"
    return f"step_{step:08d}.ckpt"


def _contract_domain(contract: dict) -> str:
    """Bind sim inference to archived, exact TRAIN conversion/run metadata.

    Training's source manifest can be retired after conversion. Inference reads
    the converted dataset and matching published provenance, not that obsolete
    source. Historical identity fields are compared, never recomputed.
    """
    dataset = contract.get("dataset")
    provenance_path = Path(str(dataset)) / "train_provenance.json" if dataset else None
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path is not None and provenance_path.is_file() else None
    )
    if provenance is None:
        if contract.get("train_episodes") == DOMAIN_STEPS["eva_sim"]["episodes"]:
            raise FileNotFoundError("Xiaomi sim checkpoint requires TRAIN provenance")
        return "real_robot"
    domain = provenance.get("domain")
    if domain not in DOMAIN_STEPS:
        raise ValueError(f"unsupported Xiaomi TRAIN provenance domain: {domain!r}")
    if domain == "real_robot":
        return domain

    dataset_root = Path(str(dataset)).resolve(strict=True)
    source_root = Path(str(provenance.get("source_root", ""))).resolve(strict=False)
    if (source_root.name != "dual_yam" or source_root.parent.name != domain
            or source_root.parent.parent.name != "generalization_v1"):
        raise ValueError(f"Xiaomi sim TRAIN source split differs: {source_root}")
    source_digest = provenance.get("train_manifest_sha256")
    if not isinstance(source_digest, str) or len(source_digest) != 64:
        raise ValueError("Xiaomi sim TRAIN provenance lacks archived manifest identity")
    details = DOMAIN_STEPS[domain]
    info_path = dataset_root / "meta/info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if (info.get("total_episodes") != details["episodes"]
                or info.get("total_frames") != details["samples"]):
            raise ValueError("Xiaomi sim converted TRAIN metadata differs from provenance")
    else:
        # XR1's native converter emits episode JSON, not LeRobot meta/info.
        episodes = list((dataset_root / "data").glob("chunk-*/episode_*.json"))
        native_config = dataset_root / "config/data/dual_yam_sim_train.yaml"
        if (len(episodes) != details["episodes"] or not native_config.is_file()
                or native_config.stat().st_size == 0):
            raise ValueError("Xiaomi sim native TRAIN inventory differs from provenance")
    if (
        Path(str(contract.get("dataset", ""))).resolve(strict=False) != dataset_root
        or Path(str(contract.get("source_root", ""))).resolve(strict=False) != source_root
        or contract.get("train_manifest_sha256") != source_digest
        or provenance.get("train_manifest_sha256") != source_digest
        or provenance.get("split") != "train"
        or provenance.get("complete_train_split") is not True
        or provenance.get("conversion_complete") is not True
        or provenance.get("selected_episodes") != details["episodes"]
        or provenance.get("selected_frames") != details["samples"]
        or provenance.get("eef_reframe") != "identity"
        or provenance.get("eef_matrices") != {
            "left": _IDENTITY_AXES, "right": _IDENTITY_AXES,
        }
    ):
        raise ValueError("Xiaomi sim TRAIN provenance differs from the exact run contract")
    return domain


def select_exact_model_state(model_dir: Path, optimizer_step: object) -> Path:
    """Validate an exact same-run DeepSpeed state and return rank-0 model path."""
    step = parse_optimizer_step(optimizer_step)
    if step is None:
        raise ValueError("an explicit checkpoint_optimizer_step is required")
    artifact = Path(model_dir).expanduser().resolve(strict=True)
    if not artifact.is_dir() or not (artifact / "config.py").is_file():
        raise FileNotFoundError(f"Xiaomi same-run config.py is missing under {artifact}")
    run_root = artifact.parents[1]
    contract_path = run_root / "xpolicy_run_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    domain = _contract_domain(contract)
    details = DOMAIN_STEPS[domain]
    expected_contract = {
        "format_version": 1,
        "policy": "Xiaomi_Robotics_1",
        "train_episodes": details["episodes"],
        "source_samples": details["samples"],
        "epochs": 10,
        "world_size": 8,
        "micro_batch": 8,
        "full_accumulation": 4,
        "global_batch": 256,
        "full_steps": details["full"],
        "tail_samples": details["tail"],
        "final_optimizer_step": details["full"] + 1,
        "save_interval_optimizer_steps": 2000,
        "eef_reframe": "identity",
    }
    for key, expected in expected_contract.items():
        if contract.get(key) != expected:
            raise ValueError(f"Xiaomi run contract {key} differs from {expected!r}")
    if step not in (details["full"], details["full"] + 1) and (
        step >= details["full"] or step % 2000
    ):
        raise ValueError(f"step {step} is not an exact {domain} checkpoint")
    if (
        Path(str(contract.get("artifact_dir", ""))).resolve(strict=False) != artifact
        or Path(str(contract.get("run_root", ""))).resolve(strict=False) != run_root
        or not isinstance(contract.get("train_manifest_sha256"), str)
        or len(contract["train_manifest_sha256"]) != 64
    ):
        raise ValueError(f"Xiaomi checkpoint is not bound to the same formal run: {artifact}")

    checkpoint = (artifact / checkpoint_name(step)).resolve(strict=True)
    if checkpoint.parent != artifact:
        raise ValueError(f"checkpoint escaped the Xiaomi artifact directory: {checkpoint}")
    metadata = json.loads((checkpoint / "xpolicy_exact_checkpoint.json").read_text(encoding="utf-8"))
    phase = "tail" if step == details["full"] + 1 else "full"
    expected_metadata = {
        "format_version": 1,
        "phase": phase,
        "optimizer_step": step,
        "completed_samples": details["samples"] * 10 if phase == "tail" else step * 256,
        "train_manifest_sha256": contract["train_manifest_sha256"],
        "source_samples": details["samples"],
        "epochs": 10,
        "world_size": 8,
        "micro_batch": 8,
        "accumulation": (
            (details["tail"] + 8 * details["tail_micro_batch"] - 1)
            // (8 * details["tail_micro_batch"])
            if phase == "tail" else 4
        ),
    }
    if phase == "tail" and details["tail_micro_batch"] != 8:
        expected_metadata["tail_micro_batch"] = details["tail_micro_batch"]
    for key, expected in expected_metadata.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Xiaomi exact checkpoint {key} differs from {expected!r}: {checkpoint}")
    shards = checkpoint / "checkpoint"
    model_state = shards / "mp_rank_00_model_states.pt"
    optim_states = sorted(shards.glob("*optim_states.pt"))
    if not model_state.is_file() or model_state.stat().st_size == 0:
        raise FileNotFoundError(f"Xiaomi model state is absent or empty: {model_state}")
    if len(optim_states) != 8 or any(path.stat().st_size == 0 for path in optim_states):
        raise FileNotFoundError(f"Xiaomi exact checkpoint lacks eight optimizer shards: {checkpoint}")
    return model_state
