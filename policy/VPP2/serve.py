"""Launch a single VPP2 endpoint from the bundled native policy adapter."""

import argparse
import json
import os
from pathlib import Path

from policy.models import PROFILES, executable, require_file, standard_plan


RUNTIME = Path(__file__).resolve().parent / "runtime"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("open", "closed"), default="open")
    parser.add_argument("--robot", choices=("dual_yam", "arx_x5"), default="dual_yam")
    parser.add_argument("--native-python", type=Path, default=RUNTIME.parent / ".venv/bin/python")
    parser.add_argument("--checkpoint", type=Path, required=True, help="native action.pt")
    parser.add_argument("--checkpoint-id", required=True, help="immutable artifact identity")
    parser.add_argument("--wan-root", type=Path, required=True)
    parser.add_argument("--video-checkpoint", type=Path, help="defaults to video.pt beside the action checkpoint")
    parser.add_argument("--statistics", type=Path, help="defaults to dataset_stats.json beside the action checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        checkpoint = require_file(args.checkpoint)
        video = require_file(args.video_checkpoint or checkpoint.with_name("video.pt"))
        statistics = require_file(args.statistics or checkpoint.with_name("dataset_stats.json"))
        wan = args.wan_root.expanduser().resolve(strict=True)
        if not wan.is_dir():
            raise ValueError("Wan root must be a directory")
        if not args.checkpoint_id.strip() or args.gpu < 0 or not 1 <= args.port <= 65535:
            raise ValueError("Set a checkpoint ID, a nonnegative GPU and a valid port")
        xpl = RUNTIME / "XPolicyLab"
        native_source = RUNTIME / "VPP2" / "src"
        native_python = executable(args.native_python)
        options = argparse.Namespace(
            model="VPP2", mode=args.mode, robot=args.robot, xpl_root=xpl, expected_revision=None,
            exclusive_plan=None, exclusive_runtime=None, deploy_config=None,
            set=[
                ("native_source", str(native_source)),
                ("video_checkpoint_path", str(video)),
                ("dataset_stats_path", str(statistics)),
                ("wan_model_dir", str(wan)),
            ],
            epoch=None, step=None, gpu=args.gpu, host=args.host, port=args.port,
        )
        # Closed cadence is passed through the native adapter. One process
        # owns one endpoint, so closed evaluation workers do not share it.
        plan = standard_plan(options, PROFILES["VPP2"], checkpoint, native_python)
        plan.update(
            model="VPP2", mode=args.mode, robot=args.robot, checkpoint=str(checkpoint),
            checkpoint_id=args.checkpoint_id,
        )
        if args.dry_run:
            print(json.dumps(plan, indent=2))
            return
        command = plan["command"]
        import_roots = [str(native_source), str(xpl.parent), str(xpl)]
        if os.environ.get("PYTHONPATH"):
            import_roots.append(os.environ["PYTHONPATH"])
        environment = dict(os.environ,
                           PYTHONPATH=os.pathsep.join(import_roots),
                           CUDA_VISIBLE_DEVICES=str(args.gpu),
                           VPP2_TORCH_LOAD_MMAP="1", VPP2_LOAD_ASSIGN="1")
        os.chdir(plan["cwd"])
        os.execve(command[0], command, environment)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
