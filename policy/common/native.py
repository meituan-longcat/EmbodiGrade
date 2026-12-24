"""Inspect, plan or launch a native Few-Shot trainer."""

import argparse
import fcntl
import os
import re
import shutil
import subprocess
from pathlib import Path

from .launch import gpu_list, native_interpreter, sha
from .prepare_data import SCHEMA, dataset_robot, json_bytes, read_json, write_json
from .registry import POLICY_ROOT, training_runtime

REGISTRY = POLICY_ROOT / "configs" / "sim_sft_models.json"
RECIPE_SCHEMA = "embodigrade-native-training-recipe/1"
DATASET_SCHEMA = "embodigrade-native-training-data/1"
REQUIRED_INPUTS = {"config", "dataset", "weights"}
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z_0-9]*)\}")
RUNNERS = {
    "python": (),
    "torchrun": ("-m", "torch.distributed.run"),
    "accelerate": ("-m", "accelerate.commands.launch"),
}
LAUNCH_OPTIONS = {"launcher_argv", "resume_argv", "env", "cwd", "parameters"}


def path_bindings(values):
    bindings = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not NAME.fullmatch(name) or not path or name in bindings:
            raise ValueError(f"Invalid or duplicate binding name: {name!r}")
        bindings[name] = Path(path).expanduser().resolve(strict=True)
    if missing := REQUIRED_INPUTS - bindings.keys():
        raise ValueError(f"Missing bindings: {', '.join(sorted(missing))}")
    if not bindings["config"].is_file():
        raise ValueError("The config binding must be a native configuration file")
    return bindings


def checked_dataset(manifest_path, receipt_path, dataset, model):
    manifest = read_json(manifest_path)
    receipt = read_json(receipt_path)
    if not isinstance(manifest, dict) or not isinstance(receipt, dict):
        raise ValueError("The selection manifest and dataset receipt must be JSON objects")
    digest = sha(manifest_path)
    dataset_id = receipt.get("dataset_id")
    if (
        manifest.get("schema") != SCHEMA
        or receipt.get("schema") != DATASET_SCHEMA
        or receipt.get("model") != model
        or receipt.get("selection_sha256") != digest
        or not isinstance(dataset_id, str)
        or not dataset_id.strip()
    ):
        raise ValueError("Native dataset receipt must identify this model and the exact selection manifest")
    counts = {
        "episodes": manifest.get("selected_episodes"),
        "frames": manifest.get("selected_frames"),
    }
    if any(type(value) is not int or value < 1 or receipt.get(key) != value for key, value in counts.items()):
        raise ValueError("Native dataset receipt and selection episode/frame counts differ")
    recorded_path = receipt.get("dataset_path")
    if not isinstance(recorded_path, str) or (receipt_path.parent / recorded_path).resolve() != dataset:
        raise ValueError("Native dataset receipt describes a different dataset path")
    return {"dataset_id": dataset_id, "selection_sha256": digest, **counts}


def native_path(root, relative, *, directory=False):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Native entry and working directory must be relative to the native checkout")
    result = (root / relative).resolve(strict=True)
    if not result.is_relative_to(root) or not (result.is_dir() if directory else result.is_file()):
        raise ValueError(f"Invalid native checkout path: {relative}")
    return result


def checked_lingbot_resume(checkpoint, world_size):
    if checkpoint is None:
        raise ValueError("LingBot resume requires --bind resume_state=CHECKPOINT")
    if not checkpoint.is_dir() or not re.fullmatch(r"global_step_[1-9][0-9]*", checkpoint.name):
        raise ValueError("LingBot resume state must be a native global_step_N DCP directory")
    for folder in ("model", "optimizer"):
        part = checkpoint / folder
        metadata = part / ".metadata"
        if not metadata.is_file() or metadata.stat().st_size == 0:
            raise ValueError(f"LingBot resume checkpoint lacks {folder} DCP metadata")
        if not any(shard.is_file() and shard.stat().st_size > 0 for shard in part.glob("*.distcp")):
            raise ValueError(f"LingBot resume checkpoint lacks {folder} DCP shards")
    for rank in range(world_size):
        state = checkpoint / "extra_state" / f"extra_state_rank_{rank}.pt"
        if not state.is_file() or state.stat().st_size == 0:
            raise ValueError(f"LingBot resume checkpoint lacks trainer state for rank {rank}")


def render(value, slots, used):
    if not isinstance(value, str) or "\0" in value:
        raise ValueError("Recipe arguments and environment values must be strings")

    def replace(match):
        name = match.group(1)
        if name not in slots:
            raise ValueError(f"Recipe references an unbound input: {name}")
        used.add(name)
        return str(slots[name])

    return PLACEHOLDER.sub(replace, value)


def prepare_launch(args, registry):
    profile = registry["models"][args.model]
    if args.model == "Pi_05":
        raise ValueError("Pi_05 uses policy/Pi_05/train.sh convert and optimize")
    root = args.native_root.resolve(strict=True)
    if args.recipe is None and profile["launch_route"] == "external_recipe":
        raise ValueError(f"{args.model} requires --recipe for its external native trainer")
    recipe_path = args.recipe or POLICY_ROOT / args.model / profile["recipe"]
    recipe = read_json(recipe_path)
    mandatory = {"schema", "model", "runner", "entry", "argv"}
    if (
        not isinstance(recipe, dict)
        or not mandatory <= recipe.keys()
        or recipe.keys() - mandatory - LAUNCH_OPTIONS
        or recipe["schema"] != RECIPE_SCHEMA
        or recipe["model"] != args.model
    ):
        raise ValueError("Native recipe must match the selected model and schema")
    robot = dataset_robot(read_json(args.manifest).get("dataset_version"))
    options = recipe.get("parameters", {"dual_yam": {}})
    if not isinstance(options, dict) or not isinstance(options.get(robot), dict):
        raise ValueError(f"No {robot} training parameters for {args.model}")
    parameters = dict(options[robot])
    world_size = int(parameters.pop("world_size", profile["settings"]["world_size"]))
    if args.nodes < 1 or not 0 <= args.node_rank < args.nodes:
        raise ValueError("Node rank must be between zero and the number of nodes minus one")
    if len(args.gpus) * args.nodes != world_size:
        raise ValueError(f"The formal {args.model} recipe requires {world_size} total GPUs")
    if args.nodes > 1 and not args.master_addr:
        raise ValueError("A multi-node launch needs a master address")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("Master port must be between 1 and 65535")
    if not args.runtime_id.strip() or not args.weights_id.strip():
        raise ValueError("Provide immutable identities for the native runtime and initial weights")

    runner = recipe["runner"]
    if not isinstance(runner, str):
        raise ValueError("Recipe runner must be a string")
    executable = native_interpreter(args.native_python)
    if runner == "bash":
        prefix = [shutil.which("bash") or "/bin/bash"]
    elif runner in RUNNERS:
        prefix = [executable, *RUNNERS[runner]]
    else:
        raise ValueError("Native recipe runner must be bash, python, torchrun or accelerate")

    entry = native_path(root, recipe["entry"])
    cwd = native_path(root, recipe.get("cwd", "."), directory=True)
    if entry.suffix != (".sh" if runner == "bash" else ".py"):
        raise ValueError("Native entry file extension must match the recipe runner")
    run = args.run_dir.resolve()
    binds = path_bindings(args.bind)
    if args.resume and args.model == "LingBot_VLA":
        checked_lingbot_resume(binds.get("resume_state"), world_size)
    slots = {
        "output": run / "output",
        "manifest": args.manifest.resolve(strict=True),
        "gpus": ",".join(map(str, args.gpus)),
        "gpu_count": len(args.gpus),
        "world_size": world_size,
        "nodes": args.nodes,
        "node_rank": args.node_rank,
        "master_addr": args.master_addr or "127.0.0.1",
        "master_port": args.master_port,
        "config_dir": binds["config"].parent,
        "config_name": binds["config"].stem,
    }
    if slots.keys() & parameters.keys() or any(not NAME.fullmatch(name) for name in parameters):
        raise ValueError("Invalid recipe parameter name or collision with launcher inputs")
    slots.update(parameters)
    if slots.keys() & binds.keys():
        raise ValueError("A path binding shadows a launcher input")
    dataset = checked_dataset(
        slots["manifest"], args.dataset_receipt.resolve(strict=True), binds["dataset"], args.model
    )
    slots.update(binds)
    used = set()

    argv = recipe["argv"]
    launcher = recipe.get("launcher_argv", [])
    resume = recipe.get("resume_argv", [])
    if any(not isinstance(items, list) for items in (argv, launcher, resume)):
        raise ValueError("Recipe argument groups must be JSON arrays")
    if launcher and runner not in {"accelerate", "torchrun"}:
        raise ValueError("Launcher arguments require torchrun or accelerate")
    if args.resume and not resume:
        raise ValueError("The recipe needs explicit native resume arguments")
    invocation = [*prefix, *(render(item, slots, used) for item in launcher), str(entry)]
    command = [*invocation, *(render(item, slots, used) for item in argv)]
    env = recipe.get("env", {})
    if not isinstance(env, dict) or any(not NAME.fullmatch(name) for name in env):
        raise ValueError("Recipe env must map environment names to values")
    if {"CUDA_VISIBLE_DEVICES", "PATH"} & env.keys():
        raise ValueError("CUDA_VISIBLE_DEVICES and PATH are set by the launcher")
    overrides = {name: render(value, slots, used) for name, value in env.items()}
    if {"config_dir", "config_name"} <= used:
        used.add("config")
    if missing := (REQUIRED_INPUTS | {"output"}) - used:
        raise ValueError(f"Recipe does not bind its native inputs: {', '.join(sorted(missing))}")
    if args.nodes > 1 and {"nodes", "node_rank", "master_addr", "master_port"} - used:
        raise ValueError("A multi-node recipe must bind the node count, rank, and master address and port")
    overrides["CUDA_VISIBLE_DEVICES"] = slots["gpus"]

    plan = {
        "model": args.model,
        "runtime_id": args.runtime_id,
        "weights_id": args.weights_id,
        "entry_sha256": sha(entry),
        "config_sha256": sha(binds["config"]),
        "recipe_sha256": sha(recipe_path),
        "dataset": dataset,
        "dataset_path": str(binds["dataset"]),
        "weights_path": str(binds["weights"]),
        "native_python": executable,
        "cwd": str(cwd),
        "command": command,
        "env": overrides,
        "nodes": args.nodes,
        "master_addr": slots["master_addr"],
        "master_port": args.master_port,
    }
    resume_suffix = [render(item, slots, used) for item in resume] if args.resume else []
    if args.resume and args.model == "InternVLA_A1_5":
        # LeRobot reads the saved training config on resume. Passing the original
        # --policy.path would select the initializer instead of the checkpoint.
        checkpoint = binds.get("resume_state")
        if checkpoint is None or checkpoint.parent != run / "output" / "checkpoints":
            raise ValueError("InternVLA resume requires a checkpoint from this run")
        saved = read_json(checkpoint / "pretrained_model" / "train_config.json")
        if (saved.get("output_dir") != str(run / "output")
                or saved.get("dataset", {}).get("root") != str(binds["dataset"])):
            raise ValueError("InternVLA checkpoint output or dataset differs from this run")
        for name in (
            "pretrained_model/model.safetensors",
            "training_state/training_step.json",
            "training_state/optimizer_state.safetensors",
            "training_state/scheduler_state.json",
            "training_state/rng_state.safetensors",
        ):
            if not (checkpoint / name).is_file():
                raise ValueError(f"InternVLA checkpoint lacks {name}")
        return run, plan, [*invocation, *resume_suffix]
    return run, plan, [*command, *resume_suffix]


def execute(args, run, plan, command):
    receipt = run / ".launch" / f"rank-{args.node_rank}.json"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    shared_receipt = receipt.parent / "run.json"
    shared_keys = (
        "model",
        "runtime_id",
        "weights_id",
        "entry_sha256",
        "config_sha256",
        "recipe_sha256",
        "dataset",
        "nodes",
        "master_addr",
        "master_port",
    )
    shared_plan = {key: plan[key] for key in shared_keys}
    with (receipt.parent / "run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX)
        if shared_receipt.exists():
            if read_json(shared_receipt) != shared_plan:
                raise ValueError("Native run inputs must match all other ranks")
        elif args.resume or (run / "output").exists():
            raise ValueError("Run output already exists without a matching saved plan")
        else:
            write_json(shared_receipt, shared_plan)
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            if not receipt.is_file() or read_json(receipt) != plan:
                raise ValueError("Resume requires the same saved native plan for this node")
        else:
            if receipt.exists() or (args.node_rank == 0 and (run / "output").exists()):
                raise ValueError("Use a fresh run directory or the native resume option")
            write_json(receipt, plan)
        env = {**os.environ, **plan["env"]}
        env["PATH"] = f"{Path(plan['native_python']).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        subprocess.run(command, cwd=plan["cwd"], env=env, check=True)


def main(argv=None):
    registry = read_json(REGISTRY)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=registry["models"], required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    parser.add_argument("--native-details", action="store_true", help="include native provenance in --describe")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    for name in ("recipe", "manifest", "dataset-receipt", "native-root", "native-python", "run-dir"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--runtime-id")
    parser.add_argument("--weights-id")
    parser.add_argument("--bind", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--gpus", type=gpu_list)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.native_details and not args.describe:
        parser.error("--native-details requires --describe")
    if args.describe:
        profile = registry["models"][args.model]
        description = {"model": args.model, **profile}
        if not args.native_details:
            for key in ("historical_configs", "training_code_provenance", "native_entries"):
                description.pop(key, None)
            description["train"] = f"policy/{args.model}/train.sh"
            description["serve"] = f"policy/{args.model}/serve.sh"
        print(json_bytes(description).decode(), end="")
        return
    if args.model == "Pi_05":
        parser.error("Pi_05 uses policy/Pi_05/train.sh convert and optimize")
    if args.manifest is None:
        args.manifest = Path("work_dirs/selection.json")
    if args.native_root is not None:
        bundled_id = training_runtime(args.model, args.native_root)
        if bundled_id is not None:
            if args.runtime_id is not None and args.runtime_id != bundled_id:
                parser.error("The runtime ID must match the packaged trainer in policy/configs/models.json")
            args.runtime_id = bundled_id
    required = (
        "manifest",
        "dataset_receipt",
        "native_root",
        "native_python",
        "run_dir",
        "runtime_id",
        "weights_id",
        "gpus",
    )
    if missing := [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]:
        parser.error(f"Missing required inputs: {', '.join(missing)}")
    try:
        run, plan, command = prepare_launch(args, registry)
        if args.plan:
            print(json_bytes({**plan, "command": command}).decode(), end="")
        else:
            execute(args, run, plan, command)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
