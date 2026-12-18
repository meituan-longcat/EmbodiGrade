"""Resolve the same authored task and layout identities in the coordinator and GPU worker.

Run as a subprocess by eval.py to expand a config into numbered task items (printed as JSON), and imported
by the worker to turn each planned trial back into a runnable task.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from math import isfinite

from bench.core.paths import SUITES, canonical_task_selector, config_file, task_configs
from tools.eval.rubrics import archived_rubrics

RECORDING_DEFAULTS = dict(
    record_calls=True,
    record_trajectory=True,
    record_rigid_state=True,
    record_particle_state=True,
    record_behavior_state=True,
    record_contacts=True,
    record_video=True,
    record_agent_images=True,
    video_fps=1,
    particle_state_stride=1,
)


class EvaluationTasks:
    def __init__(self, name, split, *, snapshot=None, authored=False):
        self.path = config_file(SUITES, name, split=split).resolve()
        if not self.path.exists():
            raise FileNotFoundError(
                f"Task or suite not found: {self.path}. "
                "Download the task release into bench/suites/ (see bench/suites/README.md), "
                "or pass the path to your task.toml."
            )
        paths = task_configs(self.path) if self.path.is_dir() else [self.path]
        if not paths:
            raise FileNotFoundError(
                f"No task packages in {self.path}. Copy each task directly into the suite."
            )
        if any(path.suffix != ".toml" for path in paths) or (snapshot and len(paths) != 1):
            raise ValueError("Select a task.toml or a suite directory of frozen tasks.")
        # Task discovery needs Newton. Keep it out of CLI help and missing-data diagnostics.
        from bench.core.task import TaskPackage  # noqa: PLC0415
        from bench.core.verify import load_scoring  # noqa: PLC0415

        self.package_sources = {path: (snapshot or path).read_bytes() for path in paths}
        packages = (TaskPackage.read(path, source=self.package_sources[path].decode()) for path in paths)
        self.packages = tuple(sorted(packages, key=_task_order))
        self.package_tasks = tuple(package.task() for package in self.packages)
        self.package_indices = {task.id: index for index, task in enumerate(self.package_tasks)}
        if len(self.package_indices) != len(paths):
            raise ValueError("Task IDs must be unique within an evaluation suite.")
        self.registrations, self.package_rubrics, self.items = {}, {}, []
        self.control_hz = max(task.control_hz for task in self.package_tasks)
        self.max_sim_steps = max(task.max_sim_steps for task in self.package_tasks)
        counts = Counter()
        for index, (package, task) in enumerate(zip(self.packages, self.package_tasks, strict=True)):
            rubric = package.rubrics_path
            source = (
                archived_rubrics(snapshot.parent)
                if snapshot and authored
                else rubric.read_bytes()
                if rubric
                else None
            )
            self.package_rubrics[task.id] = source
            self.registrations[task.id] = load_scoring(rubric, source=source) if rubric else None
            identity = package.config["task"]
            settings = package.config.get("evaluation", {})
            scene_id = identity.get("scene_id", task.id)
            counts[scene_id] += 1
            self.items.append(
                {
                    "collection": identity.get("collection"),
                    "task_item_index": index,
                    "task_item_id": task.id,
                    "config_sha256": sha256(self.package_sources[package.path]).hexdigest(),
                    "rubrics_sha256": sha256(source).hexdigest() if source is not None else None,
                    "scene_id": scene_id,
                    "layout_count": len(package.layout_uids),
                    "layout_uids": list(package.layout_uids),
                    "max_sim_steps": task.max_sim_steps,
                    "control_hz": task.control_hz,
                    "physics_hz": task.physics_hz,
                    "requires_gpu_physics": settings.get("requires_gpu_physics", bool(task.liquids)),
                    "group": scene_id.upper(),
                    "prompt_id": f"P{counts[scene_id]}",
                    "prompt": task.prompt,
                    "robot": {"preset": task.robot.id, "mobile": task.robot.mobile},
                    "reference_image": str(task.reference_image)
                    if task.reference_image is not None
                    else None,
                    "max_inference_steps": settings.get("max_inference_steps", 100),
                    "depth": settings.get("depth", False),
                    "evaluation_blockers": settings.get("blockers", []),
                    "recording_settings": {
                        key: _recording_value(settings, key, value)
                        for key, value in RECORDING_DEFAULTS.items()
                    },
                }
            )

    def resolve(self, trial):
        index, layout = self.item_index(trial), trial["layout_index"]
        item = self.items[index]
        if (item["task_item_id"], item["layout_uids"][layout], item["robot"], item["prompt"]) != (
            trial["task_item_id"],
            trial["layout_uid"],
            trial["robot"],
            trial["prompt"],
        ):
            raise ValueError("trial identity changed since planning")
        return self.task(index, layout)

    def task(self, index, layout):
        package = self.packages[index]
        task = package.task(layout) if layout else self.package_tasks[index]
        return task, package.delay(layout)

    def scoring(self, task):
        from bench.core.verify import Scoring, make_scoring  # noqa: PLC0415

        if task.scoring_path is None:
            return Scoring(task.params)
        return make_scoring(task, self.registrations[task.id])

    def item_index(self, trial):
        return self.package_indices[trial["task_item_id"]]

    def configuration(self, trial):
        package = self.packages[self.item_index(trial)]
        return package.path, self.package_sources[package.path]

    def capture_package(self, trial, output):
        package = self.packages[self.item_index(trial)]
        return package.copy_to(output / "meta" / "task_packages" / package.fingerprint)

    def authored_for(self, trial):
        return self.package_rubrics[trial["task_item_id"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    args.task = canonical_task_selector(args.task)
    tasks = EvaluationTasks(args.task, args.split)
    for index in range(len(tasks.items)):
        task, _ = tasks.task(index, 0)
        tasks.scoring(task)
    print(
        json.dumps(
            dict(
                config_name=args.task,
                task=args.task,
                control_hz=tasks.control_hz,
                split=args.split,
                items=tasks.items,
                max_sim_steps=tasks.max_sim_steps,
            )
        )
    )


def _task_order(package):
    identity = package.config["task"]
    return identity.get("collection", ""), identity.get("index", 0), package.path.parent.name


def _recording_value(settings, key, default):
    value = settings.get(key, default)
    if isinstance(default, bool):
        valid = type(value) is bool
    elif key == "particle_state_stride":
        valid = type(value) is int and value > 0
    else:
        valid = type(value) in (int, float) and isfinite(value) and value > 0
    if not valid:
        raise ValueError(f"Invalid evaluation.{key}: {value!r}")
    return value


if __name__ == "__main__":
    main()
