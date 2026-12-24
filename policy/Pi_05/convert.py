"""Materialize and normalize selected Dual-YAM or ARX X5 episodes with native Pi05 tools."""

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path

from policy.common.launch import native_interpreter
from policy.common.prepare_data import (
    SCHEMA,
    read_config,
    read_json,
    read_jsonl,
    write_json,
)
from policy.common.split_view import build_split_view

from .openpi import BUNDLED_NATIVE, BUNDLED_PYTHON, DEFAULT_CONFIG, native_checkout, native_environment, selection_robot


def convert(args, profile):
    source = args.train_root.resolve(strict=True)
    native = args.native_root.resolve(strict=True)
    revision = native_checkout(native, profile["native"])
    run = args.run_dir.resolve()
    selection = read_json(args.manifest)
    if selection.get("schema") != SCHEMA:
        raise ValueError("Expected a Few-Shot selection manifest")
    version = selection["dataset_version"]
    robot = selection_robot(version, profile)
    selected = selection["episodes"]
    if (
        len(selected) != selection["selected_episodes"]
        or sum(row["length"] for row in selected) != selection["selected_frames"]
    ):
        raise ValueError("Selection counts are inconsistent")
    data = run / "dataset"
    stats = run / "normalization"
    if data.exists() or stats.exists():
        raise FileExistsError("Use a new run directory for conversion")
    env = native_environment(native, run)
    env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    interpreter = native_interpreter(args.native_python)

    with tempfile.TemporaryDirectory(prefix=".training-split-", dir=run) as stage:
        source_view = Path(stage) / "split"
        build_split_view(source, selected, source_view, version=version)
        subprocess.run(
            [
                interpreter,
                str(native / "policy/Pi_05/sft/convert.py"),
                "--split-root",
                str(source_view),
                "--dataset-kind",
                version if robot == "arx_x5" else "dual_yam_generalization_v1",
                "--env-cfg-type",
                robot,
                "--split",
                "train",
                "--output",
                str(data),
            ],
            cwd=native,
            env=env,
            check=True,
        )

    correspondence = read_jsonl(data / "meta/source_episodes.jsonl")
    expected = [(row["episode_index"], row["prompt"]) for row in selected]
    if [(row["source_episode_index"], row["prompt"]) for row in correspondence] != expected:
        raise ValueError("Native converter materialized a different selection")
    subprocess.run(
        [
            interpreter,
            str(native / "policy/Pi_05/sft/compute_norm_stats_fast.py"),
            "--dataset",
            str(data),
            "--output-dir",
            str(stats),
            "--env-cfg-type",
            robot,
            "--asset-id",
            "dual_yam",
            "--action-horizon",
            str(profile["pi05"]["action_horizon"]),
            "--batch-size",
            str(profile["optimizer"]["global_batch"]),
            "--include-tail",
        ],
        cwd=native,
        env=env,
        check=True,
    )
    normalization = read_json(stats / "dual_yam/normalization_manifest.json")
    if (
        normalization["frames"] != selection["selected_frames"]
        or normalization["split"] != "train"
        or normalization["env_cfg_type"] != robot
    ):
        raise ValueError("Native normalization did not cover the selected training frames")
    write_json(
        run / "conversion.json",
        {
            "selection_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "dataset_version": selection["dataset_version"],
            "native_revision": revision,
            "episodes": len(correspondence),
            "frames": selection["selected_frames"],
            "normalization_sha256": hashlib.sha256(
                (stats / "dual_yam/norm_stats.json").read_bytes()
            ).hexdigest(),
            "lineage_sha256": hashlib.sha256((data / "meta/source_episodes.jsonl").read_bytes()).hexdigest(),
            "data_info_sha256": hashlib.sha256((data / "meta/info.json").read_bytes()).hexdigest(),
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--native-root", type=Path, default=BUNDLED_NATIVE)
    parser.add_argument("--native-python", type=Path, default=BUNDLED_PYTHON)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        convert(args, read_config(args.config))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
