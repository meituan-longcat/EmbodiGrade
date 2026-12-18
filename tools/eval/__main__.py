"""Discover, prepare, run, or inspect a Zero-Shot evaluation."""

import argparse
import importlib
import json
import sys
from pathlib import Path

COMMANDS = {
    "tasks": ("tools.eval.run.task_config", "list the tasks in a benchmark suite"),
    "prepare-harness": ("tools.installation.prepare_harness", "install a pinned agent CLI runtime"),
    "run": ("tools.eval.cli", "start or resume an evaluation"),
    "status": (None, "read a run's progress and result paths"),
}


def read_run_file(run: Path, name: str) -> dict:
    path = run / name
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as file:
        document = json.load(file)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return document


def status(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.eval status", description=COMMANDS["status"][1])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        run = args.run_dir.resolve()
        progress = read_run_file(run, "progress.json")
        summary = read_run_file(run, "summary.json")
        manifest = read_run_file(run, "run.json")
        review = read_run_file(run, "review_status.json")
        if not (progress or summary or manifest):
            raise ValueError(f"No evaluation output found in {run}")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    result_fields = ("planned", "recorded", "scored", "successes", "success_rate", "average_normalized_score")
    result = {
        "run_dir": str(run),
        "run_id": manifest.get("run_id"),
        "status": summary.get("status", progress.get("status")),
        "phase": progress.get("phase"),
        "last_update": progress.get("updated_at"),
        **{field: summary[field] for field in result_fields if field in summary},
        "files": {
            name: str(run / name)
            for name in ("run.json", "progress.json", "summary.json", "meta/episode.jsonl")
            if (run / name).is_file()
        },
    }
    if review and review.get("attempt_id") == manifest.get("attempt_id"):
        result["review"] = review
        result["files"]["review_status.json"] = str(run / "review_status.json")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = sys.argv[1:]
    parser = argparse.ArgumentParser(prog="python -m tools.eval", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        subcommands.add_parser(name, help=help_text, add_help=False)
    command = parser.parse_args(args[:1]).command
    if command == "status":
        return status(args[1:])
    module, _ = COMMANDS[command]
    sys.argv = [f"python -m tools.eval {command}", *args[1:]]
    try:
        return importlib.import_module(module).main() or 0
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
