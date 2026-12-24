"""Map Dual-YAM collection metadata to native LeRobot episode fields.

Only the converted staging metadata is changed. Full source metadata remains at
the original root, and source_episodes.jsonl independently binds every episode.
"""

from __future__ import annotations

import json
from pathlib import Path


NATIVE_EPISODE_FIELDS = ("episode_index", "length", "tasks")


def native_episode_row(row: dict) -> dict:
    result = {key: row[key] for key in NATIVE_EPISODE_FIELDS}
    if (type(result["episode_index"]) is not int or result["episode_index"] < 0
            or type(result["length"]) is not int or result["length"] <= 0
            or not isinstance(result["tasks"], list) or len(result["tasks"]) != 1
            or not isinstance(result["tasks"][0], str) or not result["tasks"][0]):
        raise ValueError("Invalid Dual-YAM episode index, length or task list")
    return result


def project_staged_episode_metadata(staged: Path) -> None:
    path = staged / "meta/episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    projected = [native_episode_row(row) for row in rows]
    temporary = path.with_name("episodes.native.jsonl")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in projected))
    temporary.replace(path)
