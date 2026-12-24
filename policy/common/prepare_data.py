"""Select Few-Shot demonstrations from separate LeRobot exports."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).parents[1] / "configs" / "dual_yam_selection.toml"
CAMERAS = tuple(f"observation.images.{name}" for name in ("cam_high", "cam_left_wrist", "cam_right_wrist"))
QPOS = ("observations.state.qpos", "action.qpos")
SCHEMA = "embodigrade-few-shot-selection/1"


@dataclass(frozen=True)
class Episode:
    episode_index: int
    task_id: str
    prompt: str
    length: int
    source_id: str
    trajectory_sha256: str


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def write_json(path, value):
    """Publish an idempotent receipt without replacing a different result."""
    data = json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".json-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                os.link(temporary, path)
            finally:
                temporary.unlink()
    return hashlib.sha256(data).hexdigest()


def dataset_matches(actual, expected="dual-yam-sim"):
    """Accept older manifests for the same Dual-YAM simulation split."""
    aliases = ("dual-yam-sim", "dual-yam-v1.2-promptfix")
    return actual == expected or (actual in aliases and expected in aliases)


def dataset_robot(version):
    if dataset_matches(version):
        return "dual_yam"
    if version == "arx-x5-real":
        return "arx_x5"
    raise ValueError(f"Unknown training dataset: {version!r}")


def read_config(path):
    import tomllib

    with path.open("rb") as stream:
        return tomllib.load(stream)


def index_rows(rows, label):
    indexed = {}
    for row in rows:
        index = row["episode_index"]
        if type(index) is not int or index < 0 or index in indexed:
            raise ValueError(f"Invalid or duplicate episode index in {label}: {index!r}")
        indexed[index] = row
    return indexed


def payload(root, info, index, *, camera=None):
    key = "data_path" if camera is None else "video_path"
    path = Path(
        info[key].format(episode_chunk=index // info["chunks_size"], episode_index=index, video_key=camera)
    )
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative {key}: {path}")
    result = root / path
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


def trajectory_algorithm(robot_type):
    return f"{robot_type.replace('_', '-')}-qpos-float32-le-v1"


def trajectory_digest(path, length, robot_type="dual_yam"):
    """Hash the joint trajectory independently of prompt and prepared indexes."""
    import numpy as np
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=list(QPOS), use_threads=False)
    digest = hashlib.sha256(trajectory_algorithm(robot_type).encode() + b"\0")
    digest.update(length.to_bytes(8, "little"))
    for name in QPOS:
        values = np.asarray(table[name].to_pylist(), dtype="<f4")
        if values.shape != (length, 14) or not np.isfinite(values).all():
            raise ValueError(f"Invalid joint feature {name} in {path.name}")
        values[values == 0] = 0
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def check_split(info, rows, robot, split):
    if (
        info.get("codebase_version") != "v2.1"
        or info.get("robot_type") != robot
        or info.get("fps") != 30
        or type(info.get("chunks_size")) is not int
        or info["chunks_size"] < 1
    ):
        raise ValueError(f"{split} must use the 30 FPS {robot} LeRobot v2.1 layout")
    if robot == "arx_x5":
        valid = info["splits"] == {split: sorted(rows)}
    else:
        labels = {"train"} if split == "train" else {"test", "eval", "validation"}
        valid = set(rows) == set(range(len(rows))) and any(
            info["splits"] == {label: f"0:{len(rows)}"} for label in labels
        )
    if not valid or not rows or info["total_episodes"] != len(rows):
        raise ValueError(f"Expected a complete, separate {split} export")


def dataset_index(root, split, lineage=None, robot="dual_yam"):
    origins = index_rows(read_jsonl(lineage), f"{split} lineage") if lineage is not None else None
    exports = [(root, split)]
    if split == "eval" and robot == "arx_x5":
        groups = ("action_direction", "action_leftright", "object", "position")
        exports = [(root / group, f"eval_{group}") for group in groups]
    episodes = []
    for path, label in exports:
        episodes.extend(_read_export(path, label, robot, origins))
    ids = {row.episode_index for row in episodes}
    if len(ids) != len(episodes):
        raise ValueError(f"Duplicate episode index across {split} subsets")
    if origins is not None and ids != origins.keys():
        raise ValueError(f"{split} lineage must cover every prepared episode exactly once")
    return episodes


def _read_export(root, split, robot, origins):
    info = read_json(root / "meta/info.json")
    rows = index_rows(read_jsonl(root / "meta/episodes.jsonl"), split)
    check_split(info, rows, robot, split)
    for key in QPOS:
        feature = info["features"].get(key, {})
        if feature.get("dtype") != "float32" or feature.get("shape") != [14]:
            raise ValueError(f"Missing native 14D float32 joint feature: {key}")
    if any(info["features"].get(key, {}).get("dtype") != "video" for key in CAMERAS):
        raise ValueError("All three camera features must use video")

    tasks = read_jsonl(root / "meta/tasks.jsonl")
    prompts = {row["task"] for row in tasks}
    if len(prompts) != len(tasks) or len(tasks) != info["total_tasks"]:
        raise ValueError(f"{split} task table has duplicate or missing entries")

    episodes = []
    for index, row in sorted(rows.items()):
        length = row["length"]
        if type(length) is not int or length < 1 or len(row["tasks"]) != 1 or row["tasks"][0] not in prompts:
            raise ValueError(f"Invalid task or length for {split} episode {index}")
        prompt = row["tasks"][0]
        digest = trajectory_digest(payload(root, info, index), length, robot)
        origin = origins[index] if origins is not None else row
        source_id = origin.get("source_id")
        if origins is None and "source_id" not in origin:
            source_id = f"{robot.replace('_', '-')}-qpos-sha256:{digest}"
        task_id = origin.get("task_id", prompt)
        if any(not isinstance(value, str) or not value.strip() for value in (task_id, source_id)):
            raise ValueError(f"Invalid provenance for {split} episode {index}")
        episodes.append(Episode(index, task_id, prompt, length, source_id, digest))
    if sum(row.length for row in episodes) != info["total_frames"]:
        raise ValueError(f"{split} episode lengths differ from dataset frame count")
    return episodes


def select_episodes(training, evaluation, shots, seed):
    if type(shots) is not int or shots < 1 or type(seed) is not int:
        raise ValueError("K must be a positive integer and sampling seed an integer")
    if not training or not evaluation:
        raise ValueError("Both splits must contain episodes")
    for attribute in ("source_id", "trajectory_sha256"):
        train_ids = {getattr(row, attribute) for row in training}
        eval_ids = {getattr(row, attribute) for row in evaluation}
        if len(train_ids) != len(training):
            raise ValueError(f"Duplicate training trajectories by {attribute}")
        if train_ids & eval_ids:
            raise ValueError(f"Training and evaluation trajectories overlap by {attribute}")

    by_task = defaultdict(list)
    for row in training:
        by_task[row.task_id].append(row)

    def rank(row):
        return hashlib.sha256(json_bytes([seed, row.task_id, row.source_id])).digest(), row.source_id

    selected = []
    for task, candidates in sorted(by_task.items()):
        if len(candidates) < shots:
            raise ValueError(f"Task {task!r} has {len(candidates)} demonstrations; K={shots}")
        selected.extend(sorted(candidates, key=rank)[:shots])
    return sorted(selected, key=lambda row: row.episode_index)


def selection_manifest(training, evaluation, shots, seed, version, explicit_lineage=False):
    if not version.strip():
        raise ValueError("A dataset version is required")
    selected = select_episodes(training, evaluation, shots, seed)
    return {
        "schema": SCHEMA,
        "dataset_version": version,
        "shots_per_task": shots,
        "sampling_seed": seed,
        "identity": {
            "source_lineage": "original IDs plus joint trajectory fingerprint"
            if explicit_lineage
            else "provided metadata IDs or joint trajectory content IDs",
            "trajectory_algorithm": trajectory_algorithm(dataset_robot(version)),
            "unique_evaluation_source_ids": len({row.source_id for row in evaluation}),
        },
        "training_episodes": len(training),
        "evaluation_episodes": len(evaluation),
        "selected_episodes": len(selected),
        "selected_tasks": len({row.task_id for row in selected}),
        "selected_frames": sum(row.length for row in selected),
        "episodes": [asdict(row) for row in selected],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--robot", choices=("dual_yam", "arx_x5"))
    parser.add_argument("--train-root", type=Path)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument(
        "--train-lineage", type=Path, help="JSONL episode_index, original source_id and optional task_id"
    )
    parser.add_argument("--eval-lineage", type=Path, help="Same original identity namespace as train")
    parser.add_argument("--shots", type=int)
    parser.add_argument("--sampling-seed", type=int)
    parser.add_argument("--output", type=Path, default=Path("work_dirs/selection.json"))
    args = parser.parse_args(argv)
    try:
        if bool(args.train_lineage) != bool(args.eval_lineage):
            raise ValueError("Provide both original-ID lineage files or neither")
        robot = args.robot or (
            read_json(args.train_root / "meta/info.json")["robot_type"] if args.train_root else "dual_yam"
        )
        base = Path("datasets/real" if robot == "arx_x5" else "datasets/sim")
        config = read_config(args.config)["arx_x5" if robot == "arx_x5" else "selection"]
        if dataset_robot(config["dataset_version"]) != robot:
            raise ValueError("Selection configuration does not match the robot")
        shots = config["shots_per_task"] if args.shots is None else args.shots
        seed = config["sampling_seed"] if args.sampling_seed is None else args.sampling_seed
        train = dataset_index(args.train_root or base / "train", "train", args.train_lineage, robot)
        evaluation = dataset_index(args.eval_root or base / "eval", "eval", args.eval_lineage, robot)
        manifest = selection_manifest(
            train, evaluation, shots, seed, config["dataset_version"], bool(args.train_lineage)
        )
        digest = write_json(args.output, manifest)
        print(
            f"{manifest['selected_episodes']} episodes across "
            f"{manifest['selected_tasks']} tasks, SHA256 {digest}"
        )
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
