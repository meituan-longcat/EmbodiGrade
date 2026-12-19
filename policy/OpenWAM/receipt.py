"""Bind a converted OpenWAM training export to its demonstration selection."""

import argparse
import hashlib
from pathlib import Path

from policy.common.prepare_data import read_json, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("work_dirs/selection.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    output = args.output.resolve()
    summary = read_json(dataset / "meta/conversion_summary.json")
    if summary.get("action_target_protocol") != "dual_yam_full_command_v1":
        parser.error("Prepare the full-command target dataset before writing its receipt")
    manifest_bytes = args.manifest.read_bytes()
    selected = read_json(args.manifest)
    episodes = read_jsonl(dataset / "meta/source_episodes.jsonl")
    if (len(episodes), summary["frames_converted"]) != (selected["selected_episodes"], selected["selected_frames"]):
        parser.error("Converted data coverage differs from the demonstration selection")
    def identities(rows):
        return sorted((row["episode_index"], row["prompt"], row["length"]) for row in rows)

    if identities(episodes) != identities(selected["episodes"]):
        parser.error("Converted data contains different source episodes, prompts or lengths")
    if not dataset.is_relative_to(output.parent):
        parser.error("Place the receipt beside the converted dataset or in its parent")
    selection_hash = hashlib.sha256(manifest_bytes).hexdigest()
    provenance_hash = hashlib.sha256((dataset / "meta/source_episodes.jsonl").read_bytes()).hexdigest()
    write_json(output, {
        "schema": "embodigrade-native-training-data/1",
        "model": "OpenWAM",
        "dataset_id": f"openwam/full-command/{provenance_hash}",
        "dataset_path": str(dataset.relative_to(output.parent)),
        "selection_sha256": selection_hash,
        "episodes": len(episodes),
        "frames": summary["frames_converted"],
    })


if __name__ == "__main__":
    main()
