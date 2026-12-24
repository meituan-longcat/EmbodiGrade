"""Verify the released TRAIN export and build a fresh G05 input bundle on CPU."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dual_yam_config import BASE_REVISION, build_config
from training_contract import validate_data

MODEL = Path(__file__).resolve().parent
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def save(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def prepare_assets(source, destination, hashes):
    destination.mkdir()
    for name, expected in hashes.items():
        path = source / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(
                f"Unexpected G05 initializer file {name}, expected revision {BASE_REVISION}"
            )
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path.resolve(strict=True))
    save(
        destination / "SIDECAR_MANIFEST.json",
        {
            "repo_id": "OpenGalaxea/G05",
            "revision": BASE_REVISION,
            "sha256": hashes,
        },
    )


def prepare_raw(source, raw, inputs):
    """Bind the archived non-text comparison to this exact released export."""
    meta = raw / "meta"
    meta.mkdir(parents=True)
    digest = hashlib.sha256()
    for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "episodes_stats.jsonl"):
        content = (source / "meta" / name).read_bytes()
        (meta / name).write_bytes(content)
        digest.update(hashlib.sha256(content).digest())

    (raw / "data/chunk-000").mkdir(parents=True)
    for camera in CAMERAS:
        (raw / "videos/chunk-000" / f"observation.images.{camera}").mkdir(parents=True)

    def copy_episode(index):
        relative = Path(f"data/chunk-000/episode_{index:06d}.parquet")
        content = (source / relative).read_bytes()
        (raw / relative).write_bytes(content)
        row = hashlib.sha256(content)
        for camera in CAMERAS:
            relative = Path(f"videos/chunk-000/observation.images.{camera}/episode_{index:06d}.mp4")
            video = (source / relative).resolve(strict=True)
            if not video.is_file() or not video.is_relative_to(source):
                raise ValueError(f"Expected a TRAIN video under the split root: {relative}")
            row.update(video.stat().st_size.to_bytes(8, "little"))
            (raw / relative).symlink_to(video)
        return row.digest()

    acceptance = inputs["raw_acceptance"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row in pool.map(copy_episode, range(acceptance["episodes"])):
            digest.update(row)
    if digest.hexdigest() != inputs["accepted_export_sha256"]:
        raise ValueError(
            "TRAIN metadata, Parquet bytes or video sizes differ from the accepted export"
        )
    save(
        raw / "prompt_revision.json",
        {
            **acceptance,
            "destination": "raw",
            **({"archive_receipt_sha256": inputs["archive_receipt_sha256"]} if "archive_receipt_sha256" in inputs else {}),
            "accepted_export_sha256": digest.hexdigest(),
        },
    )


def check_arrow(cache, raw, expected_frames):
    import pyarrow.ipc as ipc

    tasks = {row["task_index"]: row["task"] for row in read_rows(raw / "meta/tasks.jsonl")}
    episodes = read_rows(raw / "meta/episodes.jsonl")
    files, starts = [], []
    episode = frames = in_episode = 0
    for file in sorted(cache.rglob("*.arrow")):
        count = 0
        with ipc.open_stream(file) as batches:
            for batch in batches:
                count += batch.num_rows
                for index, task, frame in zip(
                    *(
                        batch.column(name).to_pylist()
                        for name in ("episode_index", "task_index", "frame_index")
                    ),
                    strict=True,
                ):
                    if (
                        index != episode
                        or frame != in_episode
                        or [tasks[task]] != episodes[index]["tasks"]
                    ):
                        raise ValueError(f"Arrow row {frames} differs from TRAIN")
                    if not in_episode:
                        starts.append(frames)
                    in_episode += 1
                    frames += 1
                    if in_episode == episodes[index]["length"]:
                        episode += 1
                        in_episode = 0
        files.append(
            {
                "path": str(file.relative_to(cache.parent.parent)),
                "rows": count,
                "bytes": file.stat().st_size,
            }
        )
    if frames != expected_frames or episode != len(episodes) or in_episode:
        raise ValueError("Incomplete native Arrow cache")
    return files, starts, episodes


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def native_inputs(raw, data, assets, acceptance):
    native = MODEL / "runtime/G05"
    cache = data / "hf_datasets_cache"
    cache.mkdir()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_DATASETS_CACHE=str(cache),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
    )
    sys.path[:0] = [str(MODEL / "runtime/XPolicyLab"), str(native / "src")]
    os.chdir(native)
    import torch
    from g05.utils.data.data_utils import collate_fn_pad_sequences, to_json_serializable
    from g05.utils.data.processor_utils import build_processors, instantiate_dataset

    cfg = build_config(assets, data, native, data / "cpu", gate=False)
    dataset = instantiate_dataset(cfg, is_training_set=True)
    processor = build_processors(cfg)
    if len(dataset) != acceptance["frames"] or dataset.datasets[0].stats_downsample_rate != 1:
        raise ValueError("Expected every TRAIN frame for G05 statistics")
    files, starts, episodes = check_arrow(cache, data / "dataset_view_hf36/train", len(dataset))
    stats = dataset.get_dataset_stats(processor)
    save(data / "raw_dual_yam_dataset_stats.json", to_json_serializable(stats))
    processor.set_normalizer_from_stats(stats)
    dataset.set_processor(processor)
    checks = []
    for episode in (
        0,
        len(episodes) // 2,
        *acceptance["affected_episode_indices"],
        len(episodes) - 1,
    ):
        index = starts[episode]
        sample = dataset[index]
        images = {key: list(value.shape) for key, value in sample["pixel_values"].items()}
        if (
            int(sample["idx"]) != index
            or [sample["task"]] != episodes[episode]["tasks"]
            or list(sample["action"].shape) != [32, 20]
            or list(sample["proprio"].shape) != [1, 20]
            or set(images) != {"exterior", "wrist_left", "wrist_right"}
            or any(shape != [1, 3, 256, 256] for shape in images.values())
        ):
            raise ValueError(f"Native RGB, prompt or joint layout mismatch at {index}")
        batch = collate_fn_pad_sequences([sample], padding_input_id=processor.pad_token_id)
        if not torch.isfinite(batch["action"]).all() or not torch.isfinite(batch["proprio"]).all():
            raise ValueError(f"Invalid normalized data at {index}")
        checks.append({"episode_index": episode, "index": index, "images": images})
    if torch.cuda.is_initialized():
        raise RuntimeError("The preparation process must stay on CPU")
    return files, checks


def prepare(source, snapshot, output):
    inputs = json.loads((MODEL / "training_inputs.json").read_text())
    if output.is_relative_to(source) or output.is_relative_to(snapshot):
        raise ValueError("Choose an unused directory outside both input roots")
    output.mkdir(parents=True)
    assets, raw, data = (output / name for name in ("assets", "raw", "data"))
    real = json.loads((source / "meta/info.json").read_text())["robot_type"] == "arx_x5"
    export = inputs["arx_x5"] if real else inputs
    prepare_raw(source, raw, export)
    prepare_assets(snapshot, assets, inputs["assets_sha256"])
    (data / "dataset_view_hf36").mkdir(parents=True)
    if real:
        # The ARX export uses global task IDs. Compact the task table for
        # LeRobot and remove optional Arrow metadata from newer datasets.
        import pyarrow as pa
        import pyarrow.parquet as pq

        view = data / "dataset_view_hf36/train"
        shutil.copytree(raw, view, symlinks=True)
        tasks = {row["task_index"]: row["task"] for row in read_rows(raw / "meta/tasks.jsonl")}
        indices = {}
        for path in sorted(view.glob("data/chunk-*/*.parquet")):
            table = pq.read_table(path)
            field = table.schema.field("task_index")
            values = [indices.setdefault(tasks[i], len(indices)) for i in table["task_index"].to_pylist()]
            table = table.set_column(table.schema.get_field_index("task_index"), field, pa.array(values, type=field.type))
            pq.write_table(table.replace_schema_metadata(None), path, compression="zstd")
        info = json.loads((view / "meta/info.json").read_text())
        info.update(total_tasks=len(indices), splits={"train": f"0:{info['total_episodes']}"})
        (view / "meta/info.json").write_text(json.dumps(info))
        (view / "meta/tasks.jsonl").write_text("".join(
            json.dumps({"task_index": index, "task": task}) + "\n" for task, index in indices.items()
        ))
    else:
        (data / "dataset_view_hf36/train").symlink_to("../../raw", target_is_directory=True)
    shutil.copyfile(MODEL / "dual_yam_input_contract.yaml", data / "dual_yam_input_contract.yaml")
    raw_proof = export["raw_acceptance"]
    identity = {
        "policy": "G05",
        "source_raw": "raw",
        "destination": "data",
        **{
            key: raw_proof[key]
            for key in ("revision", "episodes", "frames", "affected_episode_indices")
        },
    }
    # The Hydra builder reads the destination while provisioning the new cache.
    save(data / "prompt_revision.json", identity)
    files, checks = native_inputs(raw, data, assets, raw_proof)
    identity["status"] = "已通过"
    pending = data / "prompt_revision.pending"
    save(
        pending,
        {
            **identity,
            "verified_prompt_episodes": raw_proof["episodes"],
            "instructions_all_match_new_raw": True,
        },
    )
    pending.replace(data / "prompt_revision.json")
    save(
        data / "CPU_STATS_ACCEPTANCE.json",
        {**identity, "statistics_recomputed": True, "stats_downsample_rate": 1},
    )
    loader = {
        **identity,
        "actual_native_RGB_processor_and_collate": True,
        "checks": checks,
        "cuda_initialized": False,
    }
    save(data / "CPU_LOADER_ACCEPTANCE.json", loader)
    save(
        data / "CPU_PROMPTFIX_CACHE_ACCEPTANCE.json",
        {
            **loader,
            "actual_native_arrow_cache_files": files,
            "fresh_cache_built": True,
            "old_arrow_reused": False,
        },
    )
    evidence = validate_data(data, raw)
    print(json.dumps({key: evidence[key] for key in ("policy", "episodes", "frames", "raw_root", "dataset_root")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", type=Path, default=Path("datasets/sim/train"))
    for name in ("assets", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(
        args.train_root.resolve(strict=True),
        args.assets.resolve(strict=True),
        args.output.resolve(),
    )


if __name__ == "__main__":
    main()
