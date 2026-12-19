"""Registered EmbodiGrade manipulation tasks and scene configuration loading."""

from __future__ import annotations

from pathlib import Path

from eva_sim.tasks.base import (
    BaseTask,
    LiquidRegion,
    Pose,
    Scene,
    SceneLiquid,
    SceneObject,
    SceneObjectGroup,
    Task,
    ThirdPersonCameraConfig,
)
from eva_sim.tasks.layout import Layout

_DEFAULT_SPLIT = "eval"
_TASK_CACHE: dict[tuple[str, str, Path | None, tuple[int, ...] | None], Task] = {}


def load_task(
    name: str, split: str | None = None, config_root: Path | None = None,
    *, task_item_indices: tuple[int, ...] | None = None,
) -> Task:
    """Load a task config and build scenes with its configured success terms.

    Args:
        name: Config file name.
        split: Config split (``collect``, ``train`` or ``eval``); defaults to
            ``EVA_LAYOUT_SPLIT`` or ``collect``.
        config_root: Optional directory containing the split subdirectories.
        task_item_indices: Ordered catalog indices required by this evaluation worker.

    Returns:
        Task with scenes expanded from the YAML config.
    """
    split = split or _DEFAULT_SPLIT
    key = (name, split, None if config_root is None else config_root.resolve(), task_item_indices)
    if key not in _TASK_CACHE:
        io = Layout(name, split, config_root=config_root, task_item_indices=task_item_indices)
        _TASK_CACHE[key] = Task(
            name=name,
            scenes=BaseTask.build_scenes(io),
            max_episode_steps=io.max_episode_steps(),
            control_hz=io.control_hz(),
        )
    return _TASK_CACHE[key]


def task_catalog(name: str, split: str, config_root: Path | None = None) -> dict:
    """Return task items from a split under the default or supplied config root."""
    task = load_task(name, split, config_root=config_root)
    counts: dict[str, int] = {}
    items = []
    for index, scene in enumerate(task.scenes):
        counts[scene.scene_id] = counts.get(scene.scene_id, 0) + 1
        prompt_index = counts[scene.scene_id]
        item = {
            "task_item_index": index,
            "task_item_id": scene.task_id,
            "scene_id": scene.scene_id,
            "layout_count": len(scene.layouts),
            "layout_uids": [layout.uid for layout in scene.layouts],
            "max_episode_steps": scene.max_episode_steps,
            "requires_gpu_physics": scene.requires_gpu_physics,
            "group": scene.scene_id.upper(),
            "prompt_id": f"P{prompt_index}",
            "prompt": scene.prompt,
        }
        if scene.robot_config is not None:
            item["robot"] = {
                "arm": scene.robot_config.arm,
                "base": scene.robot_config.base,
            }
        items.append(item)
    return {
        "config_name": name,
        "task": name,
        "split": split,
        "max_episode_steps": task.max_episode_steps,
        "control_hz": task.control_hz,
        "items": items,
    }


__all__ = [
    "BaseTask",
    "LiquidRegion",
    "Pose",
    "Scene",
    "SceneLiquid",
    "SceneObject",
    "SceneObjectGroup",
    "Task",
    "ThirdPersonCameraConfig",
    "Layout",
    "task_catalog",
    "load_task",
]
