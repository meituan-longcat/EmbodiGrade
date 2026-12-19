"""Read the frozen simulation trial catalog without starting Isaac Sim."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from eval import SIM_TASK
from eva_sim.config import config_path, read_config
from eva_sim.content import OBJECTS

CONFIG = Path(__file__).resolve().parents[2] / "configs/eval" / f"{SIM_TASK}.yaml"


def task_catalog():
    """Expand the authored task order and select the PhysX device per scene."""
    source = read_config(config_path(CONFIG))
    config = yaml.load(source, Loader=yaml.CSafeLoader)
    evaluation = config["evaluation"]
    gpu, scene_assets = {}, {}
    for scene in config["scenes"]:
        environment = scene.get("environment", config["environment"])
        entities = scene["objects"] + scene.get("object_groups", []) + environment["objects"]
        scene_assets[scene["id"]] = sorted({obj["asset_id"] for obj in entities if "asset_path" not in obj})
        gpu[scene["id"]] = bool(scene.get("liquids")) or any(
            OBJECTS.get(obj["asset_id"]).load_type == "deformable" for obj in entities
        )
    counts = Counter()
    items = []
    for index, task in enumerate(config["tasks"]):
        scene = task["scene"]
        counts[scene] += 1
        uids = [layout["uid"] for layout in task["layouts"]]
        item = dict(task_item_index=index, task_item_id=task["id"], scene_id=scene,
                    layout_count=len(uids), layout_uids=uids,
                    max_episode_steps=task.get("max_episode_steps", evaluation["max_episode_steps"]),
                    requires_gpu_physics=gpu[scene], group=scene.upper(), prompt_id=f"P{counts[scene]}",
                    prompt=task["prompt"], robot=task.get("robot", config["robot"]))
        if blockers := task.get("metadata", {}).get("evaluation_blockers"):
            item["evaluation_blockers"] = blockers
        items.append(item)
    return dict(config_name=CONFIG.stem, task=CONFIG.stem, split="eval",
                config_sha256=sha256(source.encode("utf-8")).hexdigest(),
                max_episode_steps=evaluation["max_episode_steps"],
                control_hz=float(evaluation["control_hz"]), items=items, scene_assets=scene_assets)


def validate_assets(catalog, trials):
    """Check the registered USDs used after task, robot and trial filtering."""
    scenes = {trial["scene_id"] for trial in trials}
    asset_ids = {asset for scene in scenes for asset in catalog["scene_assets"][scene]}
    for asset_id in sorted(asset_ids):
        OBJECTS.require_file(asset_id)
