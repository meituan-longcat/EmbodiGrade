"""List Few-Shot policies or launch an XPolicyLab policy."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from eval import LEGACY_SIM_TASK
from policy.common.registry import POLICY_ROOT, PROFILES, source_revision

EXCLUSIVE_CONTRACT = "xpl-vpp2-exclusive-connection/1"
# Preserve task values expected by the native XPolicyLab policy adapters.
XPL_TASK_NAMES = {"closed": LEGACY_SIM_TASK, "open": "eval_v1.9_openloop_allframes"}


def model_profile(model: str) -> dict | None:
    return next((value for name, value in PROFILES.items() if name.casefold() == model.casefold()), None)


def override(text: str) -> tuple[str, object]:
    name, separator, value = text.partition("=")
    if not separator or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or not value:
        raise argparse.ArgumentTypeError("Expected a native override in NAME=VALUE form")
    try:
        return name, json.loads(value)
    except json.JSONDecodeError:
        return name, value


def executable(path: Path) -> str:
    # Keep the interpreter's venv path even when it links to a shared binary.
    path = path.expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Expected an executable native Python at {path}")
    return str(path)


def require_file(path: Path) -> Path:
    path = path.expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a file at {path}")
    return path


def exclusive_plan(args, profile, checkpoint, python) -> dict:
    if args.exclusive_runtime is None or args.exclusive_plan is None:
        raise ValueError(f"{args.model} closed loop requires --exclusive-runtime and --exclusive-plan")
    if args.set or args.deploy_config or args.xpl_root or args.expected_revision:
        raise ValueError("Configure the native resources in the exclusive plan")
    runtime = require_file(args.exclusive_runtime)
    plan = require_file(args.exclusive_plan)
    document = json.loads(plan.read_text(encoding="utf-8"))
    deployment = document["deploy"]
    if (
        document["policy"] != args.model
        or document["expected_shape"] != [profile["closed"], 16]
        or deployment["action_type"] != profile["action"]
        or Path(deployment[profile["checkpoint"]]).resolve(strict=True) != checkpoint
    ):
        raise ValueError("Exclusive plan model, action shape or checkpoint differs from the selected run")
    expected = (
        {"history_stride": 1, "replan_steps": 24}
        if args.model == "VPP2"
        else {"input_color_order": "bgr", "replan_steps": 32}
    )
    if any(deployment.get(key) != value for key, value in expected.items()):
        raise ValueError("Exclusive plan does not use the historical closed-loop policy cadence")
    if args.host is not None and args.host != document["host"]:
        raise ValueError("Exclusive plan host differs from --host")
    if args.port is not None and args.port != document["port"]:
        raise ValueError("Exclusive plan port differs from --port")
    gpu = document["gpu"]
    if type(gpu) is not int or gpu < 0 or (args.gpu is not None and args.gpu != gpu):
        raise ValueError("Exclusive plan GPU differs from --gpu")
    cpus = document["cpus"]
    if not cpus or not all(type(cpu) is int and cpu >= 0 for cpu in cpus):
        raise ValueError("Exclusive plan requires a nonempty CPU affinity")
    return {
        "command": [python, "-B", str(runtime), "serve", "--plan", str(plan)],
        "cwd": str(runtime.parent),
        "gpu": gpu,
        "cpus": cpus,
        "endpoint": f"ws://{document['host']}:{document['port']}",
        "exclusive_plan_sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
    }


def standard_plan(args, profile, checkpoint, python) -> dict:
    if args.exclusive_plan or args.exclusive_runtime:
        raise ValueError("Use a standard model runtime with this serving profile")
    packaged_root = POLICY_ROOT / args.model / "runtime/XPolicyLab"
    native_root = args.xpl_root or packaged_root
    root = native_root.expanduser().resolve(strict=True)
    entry = require_file(root / "setup_policy_server.py")
    bundled = root == packaged_root
    if bundled:
        revision = source_revision(args.model)
    else:
        try:
            revision = subprocess.check_output(
                ["git", "-C", root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
    if args.expected_revision and revision != args.expected_revision:
        raise ValueError(f"XPolicyLab checkout revision differs from {args.expected_revision}")
    adapter = profile.get("adapter", args.model)
    native = require_file(args.deploy_config or root / f"policy/{adapter}/deploy.yml")
    real = getattr(args, "robot", "dual_yam") == "arx_x5"
    if real and args.mode != "open":
        raise ValueError("ARX X5 supports offline open-loop evaluation only")
    horizon = profile.get("real_open", profile["open"]) if real else profile[args.mode]
    settings = {
        "policy_name": adapter,
        "task_name": XPL_TASK_NAMES[args.mode],
        "bench_name": "DualYam_sim",
        "env_cfg_type": "dual_yam",
        "action_type": profile["action"],
        "ckpt_name": str(checkpoint),
        profile["checkpoint"]: str(checkpoint),
        "seed": 0,
        "gpu_id": 0,
        "strict_trial_seed": False,
        **profile.get("options", {}),
        **profile.get(f"{args.mode}_options", {}),
    }
    if real:
        # A real export has its own training schedule. Never select a simulation
        # checkpoint step from an epoch number, even for the same policy.
        settings.update(
            task_name="real_open_loop", bench_name="arx_x5_real",
            env_cfg_type="arx_x5", env_cfg="arx_x5", eval_batch=False,
            checkpoint_num=None, ws_ping_interval_s=None, ws_ping_timeout_s=None,
        )
        settings.update(profile.get("real_options", {}))
    if not real and args.epoch is not None and args.epoch <= len(profile["steps"]):
        reference_step = profile["steps"][args.epoch - 1]
    else:
        reference_step = None
    step = args.step if args.step is not None else reference_step
    if step is not None and profile.get("step_key"):
        settings[profile["step_key"]] = step
    if args.model in ("OpenWAM", "Xiaomi_Robotics_1") and args.epoch is not None:
        settings["checkpoint_epoch"] = args.epoch
    if args.model == "OpenWAM":
        if not checkpoint.is_file() or step is None:
            raise ValueError("OpenWAM requires an exact weights file and optimizer update")
        if args.epoch is None and (not real or (checkpoint.parent.parent / "run_config.json").exists()):
            raise ValueError("OpenWAM epoch bundles require an explicit epoch")
        if not real:
            settings.update(checkpoint_path=str(checkpoint.parent), open_loop_checkpoint=str(checkpoint))
    if args.model == "G05":
        if not checkpoint.is_file():
            raise ValueError("G05 requires an exact checkpoint file")
        # A staged bundle may link only the large tensor file. Bind the run
        # metadata from beside that link without changing the selected weights.
        linked = args.checkpoint.expanduser().absolute()
        if linked.is_symlink() and linked.name == checkpoint.name:
            run_dir = linked.parent
            if run_dir.name == "checkpoints":
                run_dir = run_dir.parent
            if (run_dir / ".hydra/config.yaml").is_file():
                settings["g05_run_dir"] = str(run_dir.resolve())
    if args.model in ("Pi_0", "Pi_05") and not (checkpoint / "params").is_dir():
        raise ValueError("OpenPI requires the exact step directory containing params/")
    extras = dict(args.set)
    if len(extras) != len(args.set) or set(extras) & settings.keys():
        raise ValueError("Native overrides must be unique and leave the selected benchmark contract intact")
    settings.update(extras)
    # XPolicyLab uses literal_eval for its native override values.
    tokens = [f"{key}={value!r}" for key, value in settings.items()]
    for token in tokens:
        ast.literal_eval(token.partition("=")[2])
    host, port = args.host or "127.0.0.1", args.port or 18000
    prefix = [python, "-B"]
    if args.model == "StarVLA" and args.mode == "closed":
        prefix.append(str(Path(__file__).with_name("StarVLA") / "closed_loop.py"))
    runtime_environment = {}
    if bundled:
        import_paths = [root.parent]
        openpi_sources = root / f"policy/{adapter}/openpi/src"
        if openpi_sources.is_dir():
            import_paths.insert(0, openpi_sources)
            if real:
                import_paths.insert(1, openpi_sources.parent / "packages/openpi-client/src")
        runtime_environment["pythonpath"] = os.pathsep.join(map(str, import_paths))
    return {
        **runtime_environment,
        "command": [
            *prefix,
            str(entry),
            "--config-path",
            str(native),
            "--protocol",
            "ws",
            "--host",
            host,
            "--port",
            str(port),
            "--overrides",
            *tokens,
        ],
        "cwd": str(root),
        "gpu": args.gpu if args.gpu is not None else 0,
        "endpoint": f"ws://{host}:{port}",
        "native_revision": revision,
        "native_config_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "expected_action_shape": [horizon, 14 if profile["action"] == "joint" else 16],
    }


def launch_plan(args: argparse.Namespace, *, profile: dict | None = None) -> dict:
    native_python = args.native_python
    if native_python is None:
        if args.model == "Pi_05":
            from policy.Pi_05.openpi import BUNDLED_PYTHON
            native_python = BUNDLED_PYTHON
        else:
            native_python = POLICY_ROOT / args.model / ".venv/bin/python"
    if native_python is None or args.checkpoint is None or not (args.checkpoint_id or "").strip():
        raise ValueError("Set --checkpoint and --checkpoint-id and select the model's Python environment")
    if args.gpu is not None and args.gpu < 0:
        raise ValueError("--gpu must be nonnegative")
    if args.port is not None and not 1 <= args.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if any(value is not None and value < 1 for value in (args.epoch, args.step)):
        raise ValueError("Epoch and optimizer update must be positive")
    if profile is None:
        profile = PROFILES[args.model]
    python = executable(native_python)
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    dedicated = getattr(args, "dedicated_endpoint", False)
    if dedicated:
        packaged = POLICY_ROOT / args.model / "runtime/XPolicyLab"
        if args.xpl_root is None or args.xpl_root.resolve() != packaged or not packaged.is_dir():
            raise ValueError("A dedicated model endpoint requires its bundled serving runtime")
    if getattr(args, "robot", "dual_yam") == "arx_x5" and args.mode != "open":
        raise ValueError("ARX X5 supports offline open-loop evaluation only")
    if args.mode == "closed" and profile.get("stateful") and not dedicated:
        launch = exclusive_plan(args, profile, checkpoint, python)
    else:
        launch = standard_plan(args, profile, checkpoint, python)
    return {
        "model": args.model,
        "mode": args.mode,
        "robot": getattr(args, "robot", "dual_yam"),
        "checkpoint": str(checkpoint),
        "checkpoint_id": args.checkpoint_id,
        **launch,
    }


def main(argv=None, *, prog=None, profile=None) -> None:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("model", choices=PROFILES, nargs="?", help="omit to print the model catalog")
    parser.add_argument("--native-details", action="store_true", help="show the full native registry in the catalog")
    parser.add_argument("--mode", choices=("open", "closed"), default="open")
    parser.add_argument("--robot", choices=("dual_yam", "arx_x5"), default="dual_yam",
                        help="use arx_x5 for recorded real-robot episodes with a matching checkpoint")
    parser.add_argument("--xpl-root", type=Path, help="native XPolicyLab checkout")
    parser.add_argument("--expected-revision", help="require an exact XPolicyLab Git revision")
    parser.add_argument("--native-python", type=Path)
    parser.add_argument("--deploy-config", type=Path, help="native deployment YAML")
    parser.add_argument("--checkpoint", type=Path, help="exact native checkpoint file or step directory")
    parser.add_argument("--checkpoint-id", help="immutable artifact identifier used by evaluation")
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--step", type=int, help="explicit native checkpoint step")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        type=override,
        metavar="NAME=VALUE",
        help="supply a model-specific dependency or native option",
    )
    parser.add_argument("--exclusive-runtime", type=Path, help="native isolated serving entry for WAMs")
    parser.add_argument("--exclusive-plan", type=Path, help="accepted native WAM endpoint plan")
    parser.add_argument("--dedicated-endpoint", action="store_true", help="use one bundled policy process per evaluator worker")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--dry-run", action="store_true", help="validate inputs and print the native command")
    args = parser.parse_args(argv)
    try:
        if args.model is None:
            catalog = PROFILES
            if not args.native_details:
                fields = ("action", "open", "closed", "steps")
                catalog = {name: {key: spec[key] for key in fields} for name, spec in PROFILES.items()}
            print(json.dumps(catalog, indent=2))
            return
        if args.native_details:
            parser.error("--native-details is only available when listing the catalog")
        plan = launch_plan(args, profile=profile)
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        command = plan["command"]
        if "cpus" in plan:
            os.sched_setaffinity(0, plan["cpus"])
        env = os.environ | {"CUDA_VISIBLE_DEVICES": str(plan["gpu"])}
        if "pythonpath" in plan:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (plan["pythonpath"], env.get("PYTHONPATH"))))
        os.chdir(plan["cwd"])
        os.execve(command[0], command, env)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
