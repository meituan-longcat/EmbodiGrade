"""Validate and launch a LingBot serving export."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml


REFERENCE = Path(__file__).with_name("e3-open-artifact.json")
PROCESSOR_FILES = ("config.json", "tokenizer.json", "preprocessor_config.json")


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return path


def sha256(path):
    return hashlib.sha256(require_file(path).read_bytes()).hexdigest()


def matches(directory, hashes):
    return all(sha256(directory / name) == digest for name, digest in hashes.items())


def registered_e3_robot(checkpoint, reference=None):
    if reference is None:
        reference = json.loads(REFERENCE.read_text())
    hashes = reference["checkpoint"].copy()
    if not all((checkpoint / name).is_file() for name in hashes):
        return None
    # The exports share their architecture and shard index, but each training
    # configuration identifies a different set of normalization statistics.
    sim_yaml = hashes.pop("lingbotvla_cli.yaml")
    if matches(checkpoint, hashes):
        training_yaml = sha256(checkpoint / "lingbotvla_cli.yaml")
        if training_yaml in (sim_yaml, reference["release_training_yaml_sha256"]):
            return "dual_yam"
        if training_yaml == reference["arx_x5"]["training_yaml_sha256"]:
            return "arx_x5"
    return None


def validate_open_artifacts(checkpoint, processor, normalization, robot="dual_yam"):
    checkpoint, processor, normalization = (
        Path(path).expanduser().resolve(strict=True) for path in (checkpoint, processor, normalization)
    )
    require_file(normalization)
    for name in PROCESSOR_FILES:
        require_file(processor / name)
    index = json.loads(require_file(checkpoint / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(name != Path(name).name or not name.endswith(".safetensors") for name in shards):
        raise ValueError("Checkpoint index contains invalid or missing weight shards")
    paths = {path.name: path for path in checkpoint.glob("*.safetensors")}
    if paths.keys() != shards:
        raise ValueError("Weight files must match the checkpoint's safetensors index")
    sizes = {name: require_file(path).stat().st_size for name, path in paths.items()}

    training = yaml.safe_load(require_file(checkpoint / "lingbotvla_cli.yaml").read_text())
    pinned = json.loads(REFERENCE.read_text())
    registered = registered_e3_robot(checkpoint, pinned)
    if registered:
        if registered != robot:
            raise ValueError(f"This LingBot E3 export requires --robot {registered}")
        stats = pinned["arx_x5"] if robot == "arx_x5" else pinned
        if (sizes != pinned["shard_sizes"] or not matches(processor, pinned["processor"])
                or sha256(normalization) != stats["normalization_sha256"]):
            raise ValueError("Artifacts differ from the registered LingBot E3 Robotwin export")
    elif (processor != (checkpoint / training["model"]["tokenizer_path"]).resolve()
          or normalization != (checkpoint / training["data"]["norm_stats_file"]).resolve()):
        raise ValueError("Use the tokenizer and normalization paths recorded in this native training configuration")
    return checkpoint, processor, normalization


def main():
    from policy import models

    if any(flag in sys.argv[1:] for flag in ("--help", "-h")):
        return models.main(["LingBot_VLA", "--help"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("open", "closed", "closed-legacy"), default="open")
    parser.add_argument("--robot", choices=("dual_yam", "arx_x5"), default="dual_yam")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    args, forwarded = parser.parse_known_args()
    options = {}
    for assignment in args.set:
        key, sep, value = assignment.partition("=")
        if not sep or not value or key in options:
            parser.error(f"Expected unique NAME=VALUE overrides: {assignment!r}")
        options[key] = value
    try:
        checkpoint = args.checkpoint.expanduser().resolve(strict=True)
        xpl = Path(__file__).resolve().parents[2]
        backend = options.get("native_backend")
        robotwin_requested = "qwen_path" in options or backend == "robotwin_20261029"
        registered_e3 = registered_e3_robot(checkpoint)
        if args.mode == "closed-legacy" and (registered_e3 or robotwin_requested):
            raise ValueError("Use 'closed' with the Robotwin processor and statistics for the LingBot E3 export")
        training_backend = args.mode == "open" and backend == "legacy_20261023"
        if training_backend and registered_e3:
            raise ValueError("The LingBot E3 export requires the Robotwin backend")
        robotwin = (args.mode == "open" or robotwin_requested or registered_e3) and not training_backend
        profile = models.PROFILES["LingBot_VLA"]
        mode = "closed" if args.mode == "closed-legacy" else args.mode
        if robotwin or training_backend:
            if "lingbot_native_source" in options or (robotwin and backend not in (None, "robotwin_20261029")):
                raise ValueError("This launcher selects the packaged LingBot source")
            if not all(key in options for key in ("qwen_path", "norm_stats_file")):
                raise ValueError("LingBot serving requires --set qwen_path=DIR and --set norm_stats_file=FILE")
            options.pop("native_backend", None)
            checkpoint, qwen, stats = validate_open_artifacts(
                checkpoint, options["qwen_path"], options["norm_stats_file"], args.robot,
            )
        if robotwin:
            options.update(
                qwen_path=str(qwen), norm_stats_file=str(stats),
                lingbot_native_source=str(xpl.parent / "RobotwinLingBot"),
            )
            profile = {**profile, "closed_options": profile["open_options"]}
        else:
            if training_backend:
                # Match the trainer's bundled LeRobot config and strict weight loader.
                os.environ["QWEN25_PATH"] = str(qwen)
                options.pop("qwen_path")
                options["norm_stats_file"] = str(stats)
                profile = {**profile, "open_options": {**profile["open_options"], "native_backend": backend}}
            native_paths = (
                str(xpl / "policy/LingBot_VLA/lingbot_vla"),
                str(xpl.parent / "LeRobot"),
                os.environ.get("PYTHONPATH"),
            )
            os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, native_paths))
        command = [
            "LingBot_VLA", *forwarded, "--checkpoint", str(checkpoint),
            "--mode", mode, "--robot", args.robot, "--xpl-root", str(xpl),
        ]
        for key, value in options.items():
            command.extend(("--set", f"{key}={value}"))
        return models.main(command, profile=profile)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
