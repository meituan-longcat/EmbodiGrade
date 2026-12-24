"""Validate and enumerate the dual_yam generalization-v1 LeRobot subset views.

The split root is a collection of per-task LeRobot v2.1 datasets, not itself a
LeRobot dataset. Episode numbers remain local to each source task and may have
gaps. The top-level manifest, including its per-episode prompt, is authoritative.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LEGACY_SPLIT_CONTRACT = "dual_yam_generalization_v1"
SIM_V11_SPLIT_CONTRACT = "dual_yam_sim_v1_1"
# The complete Dual-YAM training dataset has its own reader. Keep it
# out of SPLIT_CONTRACTS so old train/eval index readers cannot silently accept it.
V12_TRAIN_CONTRACT = "dual_yam_sim_v1_2"
V12_TRAIN_TOTALS = {"episodes": 950, "frames": 627702, "tasks": 97}
SPLIT_CONTRACTS = (LEGACY_SPLIT_CONTRACT, SIM_V11_SPLIT_CONTRACT)
SIM_V11_DIMENSIONS = {
    "已见任务": 75, "物体泛化": 36, "场景泛化": 24, "位置泛化": 24,
    "左右手泛化": 18, "动作泛化": 18, "语言泛化": 36,
}
SIM_V11_LEAVES = {"id", "object", "scene", "position", "hand", "action", "language"}


def split_index_root(
    split_root: Path, split_contract: str = LEGACY_SPLIT_CONTRACT,
) -> Path:
    """Resolve indexes only through an explicit version contract, never fallback."""
    if split_contract not in SPLIT_CONTRACTS:
        raise ValueError(f"Unsupported dual_yam split contract: {split_contract}")
    root = Path(split_root)
    return root / "split_info" if split_contract == SIM_V11_SPLIT_CONTRACT else root


def expected_eval_episodes(domain: str, split_contract: str = LEGACY_SPLIT_CONTRACT) -> int:
    split_index_root(Path("."), split_contract)
    if split_contract == SIM_V11_SPLIT_CONTRACT:
        if domain != "eva_sim":
            raise ValueError("dual_yam_sim_v1_1 requires eva_sim domain")
        return 231
    return {"real_robot": 275, "eva_sim": 270}[domain]


CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
SIGNAL_DIMS = {
    "observations.state.qpos": 14,
    "action.qpos": 14,
    "observations.state.eef": 16,
    "action.eef": 16,
}
JOINT_NAMES = [
    *(f"left.j{i}" for i in range(6)),
    "left.gripper",
    *(f"right.j{i}" for i in range(6)),
    "right.gripper",
]
EEF_NAMES = [
    *(f"left.{name}" for name in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")),
    *(f"right.{name}" for name in ("x", "y", "z", "qw", "qx", "qy", "qz", "gripper")),
]


@dataclass(frozen=True)
class SplitEpisode:
    source_root: Path
    episode_index: int
    prompt: str
    length: int
    dataset_path: str
    domain: str
    source_dataset_path: str
    parent_dataset_id: str | None = None
    parent_episode_index: int | None = None


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _leaf_info(source_root: Path, robot="dual_yam") -> dict[str, Any]:
    info = _json(source_root / "meta/info.json")
    if info.get("codebase_version") != "v2.1" or info.get("robot_type") != robot:
        raise ValueError(f"{source_root}: expected {robot} LeRobot v2.1 subset")
    features = info.get("features", {})
    for name, width in SIGNAL_DIMS.items():
        feature = features.get(name, {})
        expected_names = JOINT_NAMES if width == 14 else EEF_NAMES
        if feature.get("dtype") != "float32" or feature.get("shape") != [width] or feature.get("names") != expected_names:
            raise ValueError(f"{source_root}: incompatible {name} schema")
    for name in CAMERAS:
        feature = features.get(name, {})
        video = feature.get("info", {})
        if (feature.get("dtype") != "video" or feature.get("shape") != [480, 640, 3]
                or video.get("video.codec") != "h264" or video.get("video.fps") != 30.0):
            raise ValueError(f"{source_root}: incompatible {name} video schema")
    if float(info.get("fps", -1)) != 30.0:
        raise ValueError(f"{source_root}: expected 30 fps")
    return info


def read_v12_train_episodes(
    root: Path, *, check_files: bool = True,
) -> list[SplitEpisode]:
    """Read the complete Dual-YAM training dataset without creating evaluation indexes.

    The archived ``splits/v1.2/train`` link resolves to ``train_v1.2``. Schema,
    published totals, episode indexes and prompts are checked before a caller
    optionally selects a bounded probe. Scene metadata's xyzw rotations refer
    to scene objects; action/state EEF uses the explicit wxyz feature contract.
    A tasks table may contain unused entries (97 declared, 95 used prompts).
    """
    root = Path(root).resolve(strict=True)
    if root.name != "train_v1.2":
        # This is a separate, audited text-only revision, not a basename alias
        # or permission to accept arbitrary TRAIN/eval directories.
        if os.environ.get("XPOLICYLAB_V12_DATA_REVISION") != "promptfix_20261101":
            raise ValueError(f"{root}: expected the train_v1.2 training directory")
        from .dual_yam_promptfix_v12 import validate_raw_root
        validate_raw_root(root)
    info = _leaf_info(root)
    for key, expected in (("total_episodes", 950), ("total_frames", 627702),
                          ("total_tasks", 97), ("total_videos", 2850)):
        if type(info.get(key)) is not int or info[key] != expected:
            raise ValueError(f"{root}: {key} differs from the published training total")
    if info.get("splits") != {"train": "0:950"}:
        raise ValueError(f"{root}: expected the complete training split with no additional splits")
    if (info.get("eef_links") != ["tcp", "tcp"]
            or info.get("eef_reference_frames") != ["arm_base", "arm_base"]
            or info.get("eef_quaternion_order") != "wxyz"):
        raise ValueError(f"{root}: unexpected end-effector coordinate convention")
    if type(info.get("chunks_size")) is not int or info["chunks_size"] <= 0:
        raise ValueError(f"{root}: invalid chunks_size")
    tasks = _jsonl(root / "meta/tasks.jsonl")
    if (len(tasks) != 97 or {row.get("task_index") for row in tasks} != set(range(97))
            or any(not isinstance(row.get("task"), str) or not row["task"] for row in tasks)
            or len({row["task"] for row in tasks}) != 97):
        raise ValueError(f"{root}: invalid training task table")
    prompts = {row["task"] for row in tasks}
    episodes = _jsonl(root / "meta/episodes.jsonl")
    if (len(episodes) != 950
            or any(type(row.get("episode_index")) is not int for row in episodes)
            or {row["episode_index"] for row in episodes} != set(range(950))):
        raise ValueError(f"{root}: expected one training episode per integer index from 0 through 949")

    def payload(template: str, **values: Any) -> Path:
        relative = Path(template.format(**values))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{root}: unsafe payload path {relative}")
        result = root / relative
        if not result.resolve().is_relative_to(root):
            raise ValueError(f"{root}: file path points outside the training dataset: {relative}")
        if not result.is_file():
            raise FileNotFoundError(result)
        return result

    result = []
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        index, length = episode["episode_index"], episode.get("length")
        if type(length) is not int or length <= 0:
            raise ValueError(f"{root}: invalid length at episode {index}")
        episode_tasks = episode.get("tasks")
        if (not isinstance(episode_tasks, list) or len(episode_tasks) != 1
                or episode_tasks[0] not in prompts):
            raise ValueError(f"{root}: invalid task prompt at episode {index}")
        prompt = episode_tasks[0]
        sim = episode.get("sim_metadata", {})
        # Re-rendered collection episodes use split=collect, not eval. Their
        # original scene configuration name does not identify the split.
        if not isinstance(sim, dict) or sim.get("split") not in {"train", "collect"}:
            raise ValueError(f"{root}: non-training source at episode {index}")
        sim_prompt = sim.get("task_item", {}).get("prompt")
        target = episode.get("collection_target")
        if target is not None:
            if (not isinstance(target, dict) or target.get("config_name") != "train_v1.2"
                    or target.get("split") != "collect" or target.get("prompt") != prompt):
                raise ValueError(f"{root}: collection prompt mismatch at episode {index}")
        # Re-rendered collection_target is authoritative over the embedded
        # source scene's old wording. Some published rows lack the optional
        # prompt_changed_since_source audit flag; do not rewrite their prompts.
        newline_equivalent = (
            isinstance(sim_prompt, str) and sim_prompt.replace("\\n", "\n") == prompt.replace("\\n", "\n")
        )
        if sim_prompt != prompt and target is None and not newline_equivalent:
            raise ValueError(f"{root}: unaccounted source prompt mismatch at episode {index}")
        if set(episode.get("video_keys", [])) != set(CAMERAS):
            raise ValueError(f"{root}: missing/extra cameras at episode {index}")
        if check_files:
            values = {"episode_chunk": index // info["chunks_size"], "episode_index": index}
            payload(str(info["data_path"]), **values)
            for camera in CAMERAS:
                payload(str(info["video_path"]), **values, video_key=camera)
        result.append(SplitEpisode(
            source_root=root, episode_index=index, prompt=prompt, length=length,
            dataset_path="train/train_v1.2", domain="eva_sim",
            source_dataset_path=str(root), parent_dataset_id=V12_TRAIN_CONTRACT,
            parent_episode_index=index,
        ))
    if sum(row.length for row in result) != info["total_frames"]:
        raise ValueError(f"{root}: training episode lengths do not sum to total_frames")
    return result


def read_split_episodes(
    split_root: Path, split: str, *, check_files: bool = True,
    split_contract: str = LEGACY_SPLIT_CONTRACT,
) -> list[SplitEpisode]:
    """Return selected episodes after checking manifest, metadata and payload paths.

    ``split_root`` is the directory containing ``train/`` and ``eval/``.
    Train and eval must be called separately; held-out is manifest-only.
    """
    if split not in {"train", "eval"}:
        raise ValueError("split must be train or eval")
    root = Path(split_root).resolve(strict=True)
    index_root = split_index_root(root, split_contract)
    summary = _json(index_root / "summary.json")
    if summary.get("format") != "lerobot_v2.1_subset_view":
        raise ValueError(f"{root}: not a LeRobot subset view")
    if split_contract == SIM_V11_SPLIT_CONTRACT:
        if root.name != "v1.1" or summary.get("domain", "eva_sim") != "eva_sim":
            raise ValueError(f"{root}: the legacy split requires the v1.1 directory and the eva_sim domain")
        domain = "eva_sim"
        expected_totals = {"train": (969, 469699), "eval": (231, 97164)}
        for name, (episodes, frames) in expected_totals.items():
            totals = summary.get("totals", {}).get(name, {})
            if totals.get("episodes") != episodes or totals.get("frames") != frames:
                raise ValueError(f"{root}: {name} totals differ from the published legacy split totals")
    else:
        domain = str(summary.get("domain") or root.parent.name)
    if domain not in {"real_robot", "eva_sim"}:
        raise ValueError(f"{root}: unrecognized data domain {domain!r}")
    rows = _jsonl(index_root / f"{split}.episodes.jsonl")
    if not rows:
        raise ValueError(f"{root}: empty {split} manifest")

    by_leaf: dict[Path, list[dict[str, Any]]] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"{root}: manifest row has wrong split: {row!r}")
        if split_contract == SIM_V11_SPLIT_CONTRACT:
            if split == "eval" and (
                not isinstance(row.get("parent_dataset_id"), str)
                or not row["parent_dataset_id"]
                or type(row.get("parent_episode_index")) is not int
                or row["parent_episode_index"] < 0
            ):
                raise ValueError(f"{root}: the legacy evaluation split requires the parent dataset ID and episode index")
            if split == "train" and not row.get("dataset_id"):
                raise ValueError(f"{root}: the legacy training split requires the original dataset ID")
        relative = Path(str(row["dataset_path"]))
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != split or len(relative.parts) != 2:
            raise ValueError(f"{root}: invalid leaf path {relative}")
        source_root = (root / relative).resolve(strict=True)
        if not source_root.is_relative_to(root / split):
            raise ValueError(f"{root}: leaf escapes split root: {relative}")
        episode_index = int(row["episode_index"])
        identity = (str(relative), episode_index)
        if identity in seen:
            raise ValueError(f"{root}: duplicate episode {identity}")
        seen.add(identity)
        by_leaf.setdefault(source_root, []).append(row)

    results: list[SplitEpisode] = []
    for source_root, selected in by_leaf.items():
        info = _leaf_info(source_root, "arx_x5" if domain == "real_robot" else "dual_yam")
        episodes = {int(row["episode_index"]): row for row in _jsonl(source_root / "meta/episodes.jsonl")}
        selected_ids = {int(row["episode_index"]) for row in selected}
        if selected_ids != set(episodes) or len(episodes) != int(info["total_episodes"]):
            raise ValueError(f"{source_root}: manifest does not exactly match leaf episodes")
        sim_prompts = {}
        if domain == "eva_sim":
            sim_prompts = {
                int(row["episode_index"]): str(row["sim_metadata"]["task_item"]["prompt"])
                for row in _jsonl(source_root / "meta/sim_metadata.jsonl")
            }
            if set(sim_prompts) != selected_ids:
                raise ValueError(f"{source_root}: sim metadata does not match selected episodes")
        total_frames = 0
        for row in selected:
            episode_index = int(row["episode_index"])
            episode = episodes[episode_index]
            length = int(episode["length"])
            if "length" in row and int(row["length"]) != length:
                raise ValueError(f"{source_root}: length mismatch at episode {episode_index}")
            prompt = str(row["prompt"])
            source_prompt = sim_prompts[episode_index] if domain == "eva_sim" else str(episode["tasks"][0])
            if not prompt or prompt != source_prompt:
                raise ValueError(f"{source_root}: prompt mismatch at episode {episode_index}")
            if check_files:
                chunk = episode_index // int(info["chunks_size"])
                values = {"episode_chunk": chunk, "episode_index": episode_index}
                parquet = source_root / str(info["data_path"]).format(**values)
                if not parquet.is_file():
                    raise FileNotFoundError(parquet)
                for camera in CAMERAS:
                    video = source_root / str(info["video_path"]).format(**values, video_key=camera)
                    if not video.is_file():
                        raise FileNotFoundError(video)
            results.append(SplitEpisode(
                source_root=source_root,
                episode_index=episode_index,
                prompt=prompt,
                length=length,
                dataset_path=str(row["dataset_path"]),
                domain=domain,
                source_dataset_path=str(row["source_dataset_path"]),
                parent_dataset_id=(
                    str(row["parent_dataset_id"]) if "parent_dataset_id" in row
                    else str(row["dataset_id"]) if split_contract == SIM_V11_SPLIT_CONTRACT
                    else None
                ),
                parent_episode_index=(
                    int(row["parent_episode_index"]) if "parent_episode_index" in row
                    else episode_index if split_contract == SIM_V11_SPLIT_CONTRACT else None
                ),
            ))
            total_frames += length
        if total_frames != int(info["total_frames"]):
            raise ValueError(f"{source_root}: selected frame count differs from info.json")

    expected = summary.get("totals", {}).get(split, {})
    if len(results) != int(expected.get("episodes", -1)) or sum(row.length for row in results) != int(expected.get("frames", -1)):
        raise ValueError(f"{root}: manifest totals differ from summary.json")
    return results


def validate_split_disjoint(
    split_root: Path, *, split_contract: str = LEGACY_SPLIT_CONTRACT,
) -> tuple[int, int]:
    """Reject train/eval leakage using original leaf path and episode index."""
    train = read_split_episodes(split_root, "train", check_files=False, split_contract=split_contract)
    eval_rows = read_split_episodes(split_root, "eval", check_files=False, split_contract=split_contract)
    if split_contract == SIM_V11_SPLIT_CONTRACT:
        if any(not row.parent_dataset_id or row.parent_episode_index is None for row in [*train, *eval_rows]):
            raise ValueError(f"{split_root}: the legacy split requires the original parent episode IDs")
        train_ids = {(row.parent_dataset_id, row.parent_episode_index) for row in train}
        eval_ids = {(row.parent_dataset_id, row.parent_episode_index) for row in eval_rows}
    else:
        train_ids = {(row.source_dataset_path, row.episode_index) for row in train}
        eval_ids = {(row.source_dataset_path, row.episode_index) for row in eval_rows}
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"{split_root}: train/eval overlap: {sorted(overlap)[:5]}")
    return len(train), len(eval_rows)
