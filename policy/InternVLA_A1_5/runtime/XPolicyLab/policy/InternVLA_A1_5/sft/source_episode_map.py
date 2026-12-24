"""Authoritative dual_yam v3 episode lineage from the split manifest.

Legacy per-leaf episode metadata has nullable provenance fields.  This map is
built from the independently validated top-level split manifest instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq


def expected_source_episodes(selected: list, manifest_path: Path) -> list[dict]:
    manifest = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    manifest_by_source: dict[tuple[str, int], tuple[int, dict]] = {}
    for manifest_row_index, raw in enumerate(manifest):
        key = (str(raw["dataset_path"]), int(raw["episode_index"]))
        if key in manifest_by_source:
            raise ValueError(f"duplicate source episode in manifest: {key}")
        manifest_by_source[key] = (manifest_row_index, raw)
    ordered = [
        row
        for leaf in sorted({row.source_root for row in selected})
        for row in sorted(
            (row for row in selected if row.source_root == leaf),
            key=lambda row: row.episode_index,
        )
    ]
    if len(ordered) != len(manifest_by_source):
        raise ValueError("selected episode count differs from source manifest")
    records = []
    for episode_index, row in enumerate(ordered):
        key = (row.dataset_path, row.episode_index)
        manifest_row_index, raw = manifest_by_source.pop(key)
        if (
            str(raw["source_dataset_path"]) != row.source_dataset_path
            or str(raw["prompt"]) != row.prompt
            # Some real-robot manifest rows omit length; read_split_episodes
            # has already checked the authoritative leaf metadata in that case.
            or int(raw.get("length", row.length)) != row.length
        ):
            raise ValueError(f"source manifest provenance differs at {key}")
        records.append({
            "episode_index": episode_index,
            "manifest_row_index": manifest_row_index,
            "dataset_path": row.dataset_path,
            "source_dataset_path": row.source_dataset_path,
            "source_episode_index": row.episode_index,
            "prompt": row.prompt,
            "length": row.length,
        })
    if manifest_by_source:
        raise ValueError(f"unmapped source episodes: {list(manifest_by_source)[:3]}")
    return records


def expected_v12_source_episodes(selected: list, manifest_path: Path) -> list[dict]:
    """Link every episode in the standalone Dual-YAM dataset to its native metadata."""
    native = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    by_index = {}
    for manifest_row_index, row in enumerate(native):
        episode_index = int(row["episode_index"])
        if episode_index in by_index:
            raise ValueError(f"duplicate source episode in the Dual-YAM training metadata: {episode_index}")
        by_index[episode_index] = (manifest_row_index, row)
    ordered = sorted(selected, key=lambda row: (row.source_root, row.episode_index))
    if len(ordered) != len(by_index) or len({row.source_root for row in ordered}) != 1:
        raise ValueError("Tracking Dual-YAM episode provenance requires the complete source dataset")
    records = []
    for episode_index, row in enumerate(ordered):
        manifest_row_index, native_row = by_index.pop(row.episode_index)
        if (int(native_row["length"]) != row.length
                or native_row.get("tasks") != [row.prompt]):
            raise ValueError(f"Dual-YAM source metadata differs at episode {row.episode_index}")
        records.append({
            "episode_index": episode_index,
            "manifest_row_index": manifest_row_index,
            "dataset_path": row.dataset_path,
            "source_dataset_path": row.source_dataset_path,
            "source_episode_index": row.episode_index,
            "prompt": row.prompt,
            "length": row.length,
        })
    return records


def verify_source_episodes(dataset: Path, expected: list[dict], *, required: bool) -> bool:
    """Check independent lineage and the native episode order before publication."""
    mapping_path = dataset / "meta/source_episodes.jsonl"
    if not mapping_path.is_file():
        if required:
            raise FileNotFoundError(f"independent source episode map absent: {mapping_path}")
        return False
    actual = [
        json.loads(line)
        for line in mapping_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if actual != expected:
        differing = next(
            (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
            min(len(actual), len(expected)),
        )
        raise ValueError(f"source episode map differs from train manifest at row {differing}")
    source_triples = [
        (row["dataset_path"], row["source_dataset_path"], row["source_episode_index"])
        for row in actual
    ]
    if len(set(source_triples)) != len(source_triples):
        raise ValueError("source episode map contains duplicate provenance triples")
    episode_files = sorted((dataset / "meta/episodes").glob("chunk-*/file-*.parquet"))
    if not episode_files:
        raise FileNotFoundError("native v3 episode metadata is absent")
    native = [
        row
        for path in episode_files
        for row in pq.read_table(path, columns=["episode_index", "length", "tasks"]).to_pylist()
    ]
    if len(native) != len(actual):
        raise ValueError("native v3 episode count differs from source map")
    for index, (episode, source) in enumerate(zip(native, actual, strict=True)):
        if (
            int(episode["episode_index"]) != index
            or int(episode["length"]) != source["length"]
            or episode["tasks"] != [source["prompt"]]
        ):
            raise ValueError(f"native episode {index} disagrees with independent source map")
    return True


def write_source_episodes(dataset: Path, expected: list[dict]) -> None:
    mapping_path = dataset / "meta/source_episodes.jsonl"
    if mapping_path.exists():
        raise FileExistsError(f"refusing to overwrite source episode map: {mapping_path}")
    mapping_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in expected),
        encoding="utf-8",
    )
    verify_source_episodes(dataset, expected, required=True)
