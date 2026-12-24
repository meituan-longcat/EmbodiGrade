"""PhysX worker for the simulation evaluation coordinator."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys
from copy import deepcopy
from pathlib import Path

if diagnostics_file := os.environ.get("EVA_EVAL_DIAGNOSTICS_FILE"):
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    Path(diagnostics_file).write_text(str(os.getpid()), encoding="utf-8")
    print(f"evaluation diagnostics ready: SIM PID {os.getpid()} SIGUSR1", flush=True)

from eval import canonical_task
from eva_sim.content.robots import ROBOTS
from eva_sim.core import render
from eva_sim.core.seed import (
    DEFAULT_SIMULATION_SEED,
    configure_simulation_seed,
    ensure_process_seed_environment,
)
from eva_sim.core.launcher import AppLauncher

parser = argparse.ArgumentParser(
    description="Run the EVAClient simulation node.",
    allow_abbrev=False,
)

scene_args = parser.add_argument_group("scene")
scene_args.add_argument("--task", type=canonical_task, required=True, help="Task config name (e.g. sim).")
scene_args.add_argument("--split", choices=("eval",), default="eval")
scene_args.add_argument(
    "--robot",
    choices=ROBOTS.names,
    default=None,
    help="Robot for tasks without a YAML robot definition; default is arx_x5_dual.",
)
scene_args.add_argument("--start-task-item-index", type=int, default=0)
scene_args.add_argument("--start-layout-index", type=int, default=0)
scene_args.add_argument("--eval-manifest", required=True)
scene_args.add_argument("--eval-worker-rank", type=int, default=0)

execution_args = parser.add_argument_group("execution")
execution_args.add_argument(
    "--pacing",
    choices=("realtime", "unbounded", "lockstep"),
    default="realtime",
    help="Run in wall time, unbounded, or advance one control step per acknowledged action.",
)
execution_args.add_argument("--physics-hz", type=float, default=120.0)
execution_args.add_argument(
    "--control-hz",
    type=float,
    default=None,
    help="Override evaluation.control_hz from the task config.",
)
execution_args.add_argument(
    "--termination-policy",
    choices=("task", "external"),
    default="task",
    help="Complete on task conditions or run until reset/next/process shutdown.",
)
execution_args.add_argument(
    "--auto-start",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Enter formal evaluation after startup and every reset/next.",
)
execution_args.add_argument(
    "--start-paused",
    action="store_true",
    help="Construct the world at frame zero and wait for /api/start before stepping.",
)
execution_args.add_argument(
    "--max-control-steps",
    type=int,
    default=0,
    help="Stop after N executed control steps; zero runs forever.",
)
execution_args.add_argument(
    "--max-episode-steps",
    type=int,
    default=None,
    help="Override all task episode-step limits; zero disables the limit.",
)
execution_args.add_argument(
    "--action-timeout",
    type=float,
    default=10.0,
    help="Complete a task-terminated run after N seconds without motion; zero disables it.",
)
execution_args.add_argument(
    "--simulation-seed",
    type=int,
    default=DEFAULT_SIMULATION_SEED,
    help="Process-wide seed for Python, NumPy, PyTorch, CUDA, and Replicator.",
)

transport_args = parser.add_argument_group("transport")
transport_args.add_argument("--obs-endpoint", default="tcp://127.0.0.1:5555")
transport_args.add_argument("--action-endpoint", default="tcp://127.0.0.1:5556")
image_args = parser.add_argument_group("images")
image_args.add_argument(
    "--image-mode",
    choices=("always", "on-demand", "disabled"),
    default="always",
    help="Render images every step, only on request, or disable camera creation.",
)
image_args.add_argument(
    "--render-profile",
    choices=render.RENDER_PROFILE_NAMES,
    default=render.DEFAULT_RENDER_PROFILE,
    help="Named render profile (default: %(default)s).",
)

service_args = parser.add_argument_group("services")
service_args.add_argument(
    "--control-port",
    type=int,
    default=8093,
    help="Loopback HTTP control port for lifecycle and recording commands; zero disables it.",
)
service_args.add_argument("--heartbeat-timeout", type=float, default=15.0)
service_args.add_argument("--world-timeout", type=float, default=60.0)
if any(option in {"-h", "--help"} for option in sys.argv[1:]):
    parser.parse_args()
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device_explicit=False)
# AppLauncher needs these namespace defaults, while EmbodiGrade owns their public controls.
for action in parser._actions:
    if action.dest in {"headless", "enable_cameras", "rendering_mode", "deterministic"}:
        action.help = argparse.SUPPRESS
        for option in action.option_strings:
            parser._option_string_actions.pop(option)
args = parser.parse_args()
if args.heartbeat_timeout <= 0 or args.world_timeout <= 0:
    parser.error("heartbeat and world timeouts must be positive")
if args.physics_hz <= 0 or (args.control_hz is not None and args.control_hz <= 0):
    parser.error("--physics-hz and an explicit --control-hz must be positive")
if args.control_hz is not None and (
    args.physics_hz < args.control_hz or not (args.physics_hz / args.control_hz).is_integer()
):
    parser.error("--physics-hz must be an integer multiple of --control-hz")
if (
    args.max_control_steps < 0
    or (args.max_episode_steps is not None and args.max_episode_steps < 0)
    or args.action_timeout < 0
):
    parser.error(
        "--max-control-steps, --max-episode-steps, and --action-timeout must be non-negative"
    )
try:
    args.simulation_seed = ensure_process_seed_environment(args.simulation_seed)
    configure_simulation_seed(args.simulation_seed, replicator=False)
except ValueError as error:
    parser.error(str(error))
device_explicit = args.device_explicit
if not device_explicit:
    args.device = "cpu"
# Keep Kit/PhysX initialization identical when image capture is disabled.
args.enable_cameras = True
args.deterministic = True
selected_render_profile = render.get_render_profile(args.render_profile)
# Outside distributed launches multi_gpu stays True, which makes RTX ignore
# activeGpu and pile every concurrent process onto one card until it OOMs.
args.multi_gpu = False
args.rendering_mode = selected_render_profile["rendering_mode"]
args.kit_args = render.app_kit_args(selected_render_profile, args.kit_args)

if (args.headless or os.environ.get("HEADLESS") == "1") and not args.experience:
    args.experience = str(Path(__file__).resolve().parents[2] / "configs/kit/eva.headless.rendering.kit")
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app
configure_simulation_seed(args.simulation_seed, replicator=True)

import logging

from eva_sim.core.node import ControlServer, SceneManager
from eva_sim.tasks import load_task
from eva_sim.tasks.env import register_task


def main() -> None:
    """Initialize the selected world and run its action/observation transport."""
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", force=True)
    trials = json.loads(Path(args.eval_manifest).read_text())["trials"]
    indices = tuple(sorted({trial["task_item_index"] for trial in trials}))
    task = load_task(args.task, args.split, task_item_indices=indices)
    control_hz = task.control_hz if args.control_hz is None else args.control_hz
    if args.physics_hz < control_hz or not (args.physics_hz / control_hz).is_integer():
        parser.error("--physics-hz must be an integer multiple of the effective control_hz")
    render_profile = deepcopy(selected_render_profile)
    scene_ids = register_task(
        task,
        args.robot,
        physics_freq=args.physics_hz,
        device=args.device if device_explicit else "auto",
        studio_rendering=False,
        control_hz=control_hz,
        camera_observations=args.image_mode != "disabled",
        render_steps=False,
        render_on_reset=args.image_mode == "always",
        render_profile=render_profile,
        simulation_seed=args.simulation_seed,
        task_item_indices=indices,
    )
    manager = SceneManager(
        scene_ids,
        task.scenes,
        task_item_indices=indices,
        task_item_index=args.start_task_item_index,
        layout_index=args.start_layout_index,
        split=args.split,
        max_episode_steps_override=args.max_episode_steps,
        termination_policy=args.termination_policy,
    )
    control_server = (
        ControlServer(
            args.control_port,
            heartbeat_timeout_s=args.heartbeat_timeout,
            world_timeout_s=args.world_timeout,
        )
        if args.control_port > 0
        else None
    )
    if control_server is not None:
        control_server.start()

    from eval.evaluation.recording import create_evaluation_node

    node = create_evaluation_node(args, manager, control_server, task, render_profile)
    try:
        node.run(simulation_app)
    finally:
        node.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
