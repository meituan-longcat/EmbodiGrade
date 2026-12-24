"""Resolve a reference E3 bundle and delegate to the selected native server."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from .registry import POLICY_ROOT, PROFILES

WINDOW = 8 * 1024**2


def verify(path, record):
    size = path.stat().st_size
    if not path.is_file() or size != record["size"]:
        raise ValueError(f"Wrong file type or size: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        if record["method"] == "sha256":
            for block in iter(lambda: stream.read(WINDOW), b""):
                digest.update(block)
        elif record["method"] == "sha256-three-8MiB-windows" and size >= WINDOW:
            for offset in (0, (size - WINDOW) // 2, size - WINDOW):
                stream.seek(offset)
                digest.update(offset.to_bytes(8, "big"))
                digest.update(stream.read(WINDOW))
        else:
            raise ValueError(f"Unsupported verification method for {path}")
    if digest.hexdigest() != record["digest"]:
        raise ValueError(f"Digest mismatch: {path}")


def resolve_bundle(model, root):
    profile = PROFILES[model]
    raw = (root / "artifact-manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != profile["e3"]["manifest_sha256"]:
        raise ValueError(
            "Unexpected reference manifest. Use explicit checkpoint arguments for custom exports."
        )
    manifest = json.loads(raw)
    if (manifest["model"], manifest["epoch"], manifest["optimizer_updates"]) != (
        model,
        3,
        profile["steps"][2],
    ):
        raise ValueError("E3 model, epoch or optimizer update does not match the profile")
    matches = list(root.glob(profile["e3"]["checkpoint"]))
    if len(matches) != 1:
        raise ValueError(f"Expected one E3 checkpoint, found {len(matches)}")
    checkpoint = matches[0]
    relative = checkpoint.relative_to(root).as_posix()
    files = manifest["files"]
    if not any(name == relative or name.startswith(relative + "/") for name in files):
        raise ValueError(f"Unlisted checkpoint: {checkpoint}")
    for name, record in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid bundle path: {name}")
        verify(root / name, record)
    checkpoint_id = "e3-manifest-" + digest
    norm = profile["e3"]["normalization"]
    norm_id = "sha256-" + files[norm]["digest"] if norm else "embedded-" + checkpoint_id
    return checkpoint, checkpoint_id, root / norm if norm else None, norm_id


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("model", choices=PROFILES)
    parser.add_argument("--models-root", type=Path, default=POLICY_ROOT.parent / "models")
    parser.add_argument(
        "--identity", action="store_true", help="verify the bundle and print evaluator arguments"
    )
    parser.add_argument("--mode", choices=("open", "closed"), default="open")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--set", action="append", default=[], help="native option, e.g. cosmos_model_path=DIR"
    )
    args = parser.parse_args()
    model = args.model
    directory = POLICY_ROOT / model
    try:
        root = (args.models_root.expanduser() / model / "e3").resolve(strict=True)
        checkpoint, checkpoint_id, stats, norm_id = resolve_bundle(model, root)
    except (KeyError, ValueError, OSError, TypeError) as error:
        parser.error(f"Check the {model} E3 bundle and artifact-manifest.json: {error}")
    if args.identity:
        print(f"--model {model} --checkpoint-id {checkpoint_id} --normalization-id {norm_id}")
        return
    if args.gpu is None and not args.dry_run:
        parser.error("Select --gpu for the policy server")
    command = ["bash", str(directory / "serve.sh")]
    if model == "LingBot_VLA":
        command += [
            args.mode,
            "--native-python",
            str(directory / ".venv-open/bin/python"),
            "--set",
            f"qwen_path={root / 'runtime/qwen_processor'}",
            "--set",
            f"norm_stats_file={stats}",
        ]
    else:
        command += ["--mode", args.mode]
    command += [
        "--checkpoint",
        str(checkpoint),
        "--checkpoint-id",
        checkpoint_id,
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if model == "VPP2":
        command += [
            "--wan-root",
            str(root / "wan_480p"),
            "--statistics",
            str(stats),
            "--video-checkpoint",
            str(root / "checkpoint_bundle/video.pt"),
        ]
    elif model in ("Pi_0", "Pi_05"):
        command += ["--step", checkpoint.name]
    else:
        command += ["--epoch", "3"]
    if model == "G05":
        os.environ.update(
            G05_PROCESSOR=str(root / "hf_processor"),
            G05_TOKENIZER=str(root / "action_tokenizer.pt"),
            G05_STATISTICS=str(stats),
        )
    elif model == "OpenWAM":
        command += ["--set", f"normalization_stats_path={stats}"]
    elif model == "Hy_Embodied_05_VLA":
        command += ["--set", f"norm_path={stats}"]
    elif model == "StarVLA" and args.mode == "closed":
        for option in ("starvla_server_host=127.0.0.1", "starvla_server_port=18001"):
            if not any(item.partition("=")[0] == option.partition("=")[0] for item in args.set):
                command += ["--set", option]
    for option in args.set:
        command += ["--set", option]
    if args.gpu is not None:
        command += ["--gpu", str(args.gpu)]
    if args.dry_run:
        command.append("--dry-run")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
