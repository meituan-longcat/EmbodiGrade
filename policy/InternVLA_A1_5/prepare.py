"""Prepare selected Dual-YAM demonstrations for the bundled InternVLA trainer."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from policy.common.launch import native_interpreter, sha
from policy.common.prepare_data import SCHEMA, dataset_robot, read_json, read_jsonl, write_json
from policy.common.registry import source_revision
from policy.common.split_view import build_split_view, write_jsonl

MODEL = "InternVLA_A1_5"
MODEL_ROOT = Path(__file__).resolve().parent
XPL = MODEL_ROOT / "runtime/XPolicyLab"
POLICY = XPL / "policy/InternVLA_A1_5"
NATIVE = POLICY / "internvla_a1_5"


def verified_manifest(path):
    manifest = read_json(path)
    dataset_robot(manifest["dataset_version"])
    if manifest["schema"] != SCHEMA:
        raise ValueError("InternVLA expects an EmbodiGrade Few-Shot selection")
    episodes = manifest["episodes"]
    if (
        not episodes
        or len(episodes) != manifest["selected_episodes"]
        or sum(episode["length"] for episode in episodes) != manifest["selected_frames"]
    ):
        raise ValueError("Selection counts differ from the selected episode rows")
    return manifest


def native_environment(cache):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, (NATIVE / "src", XPL))),
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(cache / "huggingface"),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        XDG_CACHE_HOME=str(cache),
    )
    return env


def record_conversion(dataset, source, destination, manifest, manifest_path):
    meta = dataset / "meta"
    expected = sorted(manifest["episodes"], key=lambda row: row["episode_index"])
    lineage_path = meta / "source_episodes.jsonl"
    lineage = read_jsonl(lineage_path)
    if len(lineage) != len(expected):
        raise ValueError("Converted lineage count differs from the training selection")
    for recorded, original in zip(lineage, expected, strict=True):
        if (recorded["source_episode_index"], recorded["prompt"], recorded["length"]) != (
            original["episode_index"], original["prompt"], original["length"]
        ):
            raise ValueError("Native v3 episode order and prompt differ from the selected training episode")
        recorded.update(
            source_id=original["source_id"],
            trajectory_sha256=original["trajectory_sha256"],
        )
    write_jsonl(lineage_path, lineage)
    info = read_json(meta / "info.json")
    if (
        info["codebase_version"] != "v3.0"
        or info["robot_type"] != "unified_robot"
        or info["total_episodes"] != len(lineage)
        or info["total_frames"] != manifest["selected_frames"]
    ):
        raise ValueError("Native conversion did not produce the expected v3 training dataset")

    selection_sha = sha(manifest_path)
    stats = meta / "stats_delta_unified_robot.json"
    normalization_sha = sha(stats)
    lineage_sha = sha(lineage_path)
    data_info_sha = sha(meta / "info.json")
    dataset_sha = hashlib.sha256(
        (selection_sha + normalization_sha + lineage_sha + data_info_sha).encode("ascii")
    ).hexdigest()
    write_json(
        meta / "embodigrade_training_receipt.json",
        {
            "schema": "embodigrade-native-training-data/1",
            "model": MODEL,
            "dataset_id": f"sha256:{dataset_sha}",
            "dataset_path": "..",
            "selection_sha256": selection_sha,
            "episodes": info["total_episodes"],
            "frames": info["total_frames"],
            "normalization_sha256": normalization_sha,
            "lineage_sha256": lineage_sha,
            "dataset_info_sha256": data_info_sha,
            "native_revision": source_revision(MODEL, "XPolicyLabTrain"),
        },
    )
    summary_path = meta / "conversion_summary.json"
    summary = read_json(summary_path)
    summary.update(
        source_argument=str(source),
        source_dataset=str(source),
        output_dataset=str(destination),
        source_manifest=str(manifest_path),
        source_episodes=str(destination / lineage_path.relative_to(dataset)),
        external_stats=str(destination / stats.relative_to(dataset)),
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def prepare(args, run):
    source = args.train_root.resolve(strict=True)
    manifest_path = args.manifest.resolve(strict=True)
    manifest = verified_manifest(manifest_path)
    output = run / "dataset"
    if output.exists():
        raise FileExistsError(f"Choose a fresh run directory. Dataset already exists at {output}")

    with tempfile.TemporaryDirectory(prefix=".internvla-conversion-", dir=run) as scratch:
        stage = Path(scratch)
        view, dataset = stage / "selection", stage / "dataset"
        build_split_view(source, manifest["episodes"], view, version=manifest["dataset_version"])
        subprocess.run(
            [native_interpreter(args.native_python), str(POLICY / "sft/convert.py"),
             str(view), "--output", str(dataset)],
            cwd=NATIVE,
            env=native_environment(run / "cache"),
            check=True,
        )
        record_conversion(dataset, source, output, manifest, manifest_path)
        dataset.rename(output)
    print(output / "meta/embodigrade_training_receipt.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--native-python", type=Path, default=MODEL_ROOT / ".venv/bin/python")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    try:
        run.mkdir(parents=True, exist_ok=True)
        with (run / ".internvla-conversion.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(args, run)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
