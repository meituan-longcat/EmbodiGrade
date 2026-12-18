"""Evaluation trajectories, camera video and replayable state streams."""

from __future__ import annotations

import json
import os
import queue
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from enum import Enum
from fractions import Fraction
from operator import attrgetter
from pathlib import Path

import av
import msgpack
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import warp as wp

from sim.render.video import ObservationVideo
from sim.utils.state_arrays import frame_arrays, particle_frame_arrays
from tools.eval.run.runtime import durable_write, write_json

from .recording_data import (
    CONTAINER,
    PARTICLE_KEYFRAME_INTERVAL,
    PARTICLE_MAGIC,
    RECORD,
    ParticleCodec,
    pack_state,
    read_events,
)

CONTACT_EPSILON = 1e-6
REVIEW_DISPLACEMENT_M = 0.10
REVIEW_ANGULAR_SPEED_RAD_S = 100.0
STATE_SWITCHES = (
    ("rigid", "record_rigid_state"),
    ("particles", "record_particle_state"),
    ("behaviors", "record_behavior_state"),
    ("contacts", "record_contacts"),
)


def _trajectory_schema(analysis_metadata: dict, *, typed_commands: bool, attempt):
    return pa.schema(
        [
            ("observation.state", pa.list_(pa.float32())),
            ("action", pa.list_(pa.float32())),
            ("timestamp", pa.float64()),
            ("frame_index", pa.int64()),
            ("episode_index", pa.int64()),
            ("task_index", pa.int64()),
            ("index", pa.int64()),
            ("source_frame_id", pa.int64()),
            ("observation.image_frame_index", pa.int64()),
            ("next.source_frame_id", pa.int64()),
            ("next.timestamp", pa.float64()),
            ("next.sim_state_json", pa.string()),
            ("next.task_result_json", pa.string()),
            ("elapsed_wall_s", pa.float64()),
        ]
        + ([("move_sequence", pa.int64()), ("settling", pa.bool_())] if attempt is not None else [])
        + (
            [("command.type", pa.string()), ("command.values", pa.list_(pa.float64()))]
            if typed_commands
            else []
        ),
        metadata={
            b"eva.evaluation": json.dumps(
                analysis_metadata,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8"),
        },
    )


class EvaluationRecorder:
    """Write one episode without shared metadata or Client-side resampling."""

    def __init__(self) -> None:
        self._active = False
        self._info = {"status": "idle"}
        self._resources = ExitStack()
        self._videos = {}
        self._video_encoders = None
        self._rows = []
        self._writer = None
        self._action_log = None
        self._steps = 0
        self._first_frame = 0
        self._control_dt = 0.0
        self._episode_index = 0
        self._task_index = 0
        self._global_index_start = 0
        self._started_monotonic = 0.0
        self._attempt = None

    def start(
        self,
        runtime,
        output_dir: str,
        episode_index: int,
        task_index: int,
        global_index_start: int,
        *,
        metadata: dict,
        typed_commands: bool = False,
        global_index_stride: int = 1,
        attempt=None,
        scoring=None,
    ) -> dict:
        """Open distinct episode files assigned by the evaluation coordinator."""
        if self.active:
            raise ValueError("An evaluation recording is already active")
        root = Path(output_dir)
        if not root.is_absolute() or min(episode_index, task_index, global_index_start) < 0:
            raise ValueError("Recording requires an absolute output_dir and nonnegative indices")
        if not typed_commands and not runtime.camera_names:
            raise ValueError("Evaluation recording requires enabled cameras")
        chunk = f"chunk-{episode_index // 1000:03d}"
        filename = f"episode_{episode_index:06d}"
        if attempt is not None:
            data_path = Path("data/episode.parquet")
            video_paths = {f"observation.images.{name}": f"data/{name}.mp4" for name in runtime.camera_names}
        else:
            data_path = Path("data") / chunk / f"{filename}.parquet"
            video_paths = {
                f"observation.images.{name}": (
                    Path("videos") / chunk / f"observation.images.{name}" / f"{filename}.mp4"
                ).as_posix()
                for name in runtime.camera_names
            }
        action_log_path = data_path.with_suffix(".actions.jsonl")
        self._attempt = attempt
        self._scoring = scoring
        self._trajectory = attempt is None or attempt.settings["record_trajectory"]
        self._state_stream = None
        self._background = None
        self._video_writer = None
        self._video_encoders = None
        self._write_times = dict(
            trajectory_compression_s=0.0, trajectory_write_s=0.0, video_encode_write_s=0.0
        )
        if attempt is not None and not attempt.settings["record_video"]:
            video_paths = {}
        self._video_fps = Fraction(str(attempt.settings["video_fps"])) if attempt is not None else None
        prefix = attempt.path.relative_to(root) if attempt is not None else Path()
        index = 0
        while any(
            (root / prefix / path).exists() for path in (data_path, action_log_path, *video_paths.values())
        ):
            index += 1
            prefix = Path("attempts") / filename / f"recording_{index:04d}"
        data_path = prefix / data_path
        action_log_path = prefix / action_log_path
        video_paths = {key: (prefix / path).as_posix() for key, path in video_paths.items()}
        for relative in (data_path, *video_paths.values()):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
        self._steps = 0
        self._rows = []
        self._videos = {}
        self._control_dt = float(runtime.control_dt)
        self._first_frame = runtime.frame_id
        self._episode_index = episode_index
        self._task_index = task_index
        self._global_index_start = global_index_start
        self._global_index_stride = global_index_stride
        self._overflow_indices = metadata.get("overflow_indices")
        self._started_monotonic = time.monotonic()
        started_at_unix_s = time.time()
        initial_state = runtime.read_evaluation_state() if self._trajectory else {}
        version = 3 if typed_commands else 2
        analysis_metadata = {
            **metadata,
            "schema_version": version,
            "clock_host": socket.gethostname(),
            "started_at_unix_s": started_at_unix_s,
            "coordinate_frame": "world_x_forward_y_left_z_up",
            "pose_format": "xyz_quaternion_xyzw",
            "units": {"position": "m", "time": "s", "angular_velocity": "rad/s"},
            "eef_point": "configured_robot_eef_link",
            "sample_alignment": {
                "observation.state": "pre_action",
                "action": "applied_during_control_interval",
                "next.*": "post_action",
                "timestamp": "relative_to_recording_start",
                "elapsed_wall_s": "monotonic_elapsed_including_waits_and_recording",
            },
            "initial_state": initial_state,
            "initial_task_result": runtime.task_result(),
        }
        self._info = {
            "status": "recording",
            "episode_index": episode_index,
            "fps": 1.0 / self._control_dt,
            "video_frame_mode": "simulation_time_and_move_ends"
            if attempt is not None
            else "policy_observation_frames_and_terminal",
            "video_variable_frame_rate": True,
            "video_frame_indices": [],
            "control_dt": self._control_dt,
            "source_frame_id_start": self._first_frame,
            "observation_action_order": "observe_then_execute_action",
            "data_frame_mode": "all_control_steps",
            "data_schema_version": version,
            "data_metadata_key": "eva.evaluation",
            "data_path": data_path.as_posix() if self._trajectory else None,
            "video_paths": video_paths,
            "video_keys": list(video_paths),
            "terminal_state_qpos": initial_state.get("qpos"),
            "terminal_source_frame_id": runtime.frame_id,
        }
        schema = _trajectory_schema(analysis_metadata, typed_commands=typed_commands, attempt=attempt)
        self._schema = schema
        self._data_target = root / data_path
        self._schema_target = self._data_target.with_suffix(".schema.arrow")
        self._journal_target = root / action_log_path
        self._row_chunks = []
        self._prefix = prefix
        self._resources = ExitStack()
        with self._resources as resources:
            if self._trajectory:
                # Initialize Arrow's row conversion before it can block the control-step writer.
                pa.Table.from_pylist([], schema=schema)
                if attempt is None:
                    stream = resources.enter_context(self._data_target.open("xb"))
                    self._writer = pq.ParquetWriter(stream, schema, compression="zstd")
                    resources.callback(self._writer.close)
                self._action_log = resources.enter_context(
                    (root / action_log_path).open("x", encoding="utf-8")
                )
            for key, relative in video_paths.items():
                writer = ObservationVideo(root / relative, self._control_dt)
                resources.callback(lambda video=writer: video.close(self._steps))
                self._videos[key.removeprefix("observation.images.")] = writer
            if attempt is not None and len(self._videos) > 1:
                self._video_encoders = resources.enter_context(
                    ThreadPoolExecutor(
                        max_workers=min(4, len(self._videos)), thread_name_prefix="camera-encode"
                    )
                )
            self._resources = resources.pop_all()
        self._active = True
        if attempt is not None:
            physics = runtime.env.physics
            state_enabled = any(attempt.settings[flag] for _, flag in STATE_SWITCHES) or (
                self._trajectory and (physics.cloths or len(physics.drive_dofs))
            )
            if self._trajectory:
                durable_write(self._schema_target, schema.serialize())
            if scoring is not None or state_enabled or self._trajectory:
                self._background = BackgroundWriter()
            if self._videos:
                self._video_writer = BackgroundWriter()
            if state_enabled:
                self._state_stream = StateStream(attempt, physics, self._background)
                self._state_stream.capture(runtime.frame_id, runtime.task_result())
            if scoring is not None:
                if self._state_stream is None:
                    attempt.header["state_layout"] = state_layout(physics)
                scoring.start(self._background, runtime.task_result(), runtime.env.term)
                self._resources.callback(scoring.close)
            write_json(attempt.path / "attempt.json", attempt.header)
        return self.status

    def resume(
        self,
        runtime,
        output_dir: str,
        episode_index: int,
        task_index: int,
        global_index_start: int,
        *,
        checkpoint: dict,
        metadata: dict,
        typed_commands: bool = False,
        global_index_stride: int = 1,
        attempt,
        scoring=None,
    ) -> dict:
        """Reopen an interrupted attempt's streams in append mode at the checkpoint frame."""
        if self.active:
            raise ValueError("An evaluation recording is already active")
        if attempt is None:
            raise ValueError("EvaluationRecorder.resume requires an Attempt")
        root = Path(output_dir)
        checkpoint_frame = int(checkpoint["meta"]["frame"])
        if checkpoint_frame <= 0:
            raise ValueError(f"Cannot resume recording from frame {checkpoint_frame}")
        if runtime.frame_id != checkpoint_frame:
            raise ValueError(
                f"Runtime frame {runtime.frame_id} does not match checkpoint frame {checkpoint_frame}"
            )
        prefix = attempt.path.relative_to(root)
        data_path = prefix / Path("data/episode.parquet")
        action_log_path = data_path.with_suffix(".actions.jsonl")
        video_paths = (
            {
                f"observation.images.{name}": (prefix / f"data/{name}.mp4").as_posix()
                for name in runtime.camera_names
            }
            if attempt.settings["record_video"]
            else {}
        )
        self._attempt = attempt
        self._scoring = scoring
        self._trajectory = attempt.settings["record_trajectory"]
        self._state_stream = None
        self._background = None
        self._video_writer = None
        self._video_encoders = None
        self._write_times = dict(
            trajectory_compression_s=0.0, trajectory_write_s=0.0, video_encode_write_s=0.0
        )
        self._video_fps = Fraction(str(attempt.settings["video_fps"]))
        self._first_frame = 0
        self._steps = checkpoint_frame
        self._rows = []
        self._row_chunks = []
        self._videos = {}
        self._control_dt = float(runtime.control_dt)
        self._episode_index = episode_index
        self._task_index = task_index
        self._global_index_start = global_index_start
        self._global_index_stride = global_index_stride
        self._overflow_indices = metadata.get("overflow_indices")
        self._started_monotonic = time.monotonic()
        self._prefix = prefix
        self._data_target = root / data_path
        self._schema_target = self._data_target.with_suffix(".schema.arrow")
        self._journal_target = root / action_log_path
        self._data_target.parent.mkdir(parents=True, exist_ok=True)

        version = 3 if typed_commands else 2
        current_state = runtime.read_evaluation_state() if self._trajectory else {}
        self._info = {
            "status": "recording",
            "episode_index": episode_index,
            "fps": 1.0 / self._control_dt,
            "video_frame_mode": "simulation_time_and_move_ends",
            "video_variable_frame_rate": True,
            "video_frame_indices": [],
            "control_dt": self._control_dt,
            "source_frame_id_start": self._first_frame,
            "observation_action_order": "observe_then_execute_action",
            "data_frame_mode": "all_control_steps",
            "data_schema_version": version,
            "data_metadata_key": "eva.evaluation",
            "data_path": data_path.as_posix() if self._trajectory else None,
            "video_paths": video_paths,
            "video_keys": list(video_paths),
            "terminal_state_qpos": current_state.get("qpos"),
            "terminal_source_frame_id": runtime.frame_id,
        }

        self._resources = ExitStack()
        with self._resources as resources:
            originals = {}
            for key, relative in video_paths.items():
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                name = key.removeprefix("observation.images.")
                originals[name] = _archive_video(target)
                _archive_video(target.with_suffix(".recording.mp4"))
                writer = ObservationVideo(target, self._control_dt)
                resources.callback(lambda video=writer: video.close(self._steps))
                self._videos[name] = writer
            if self._videos:
                self._restore_video_prefix(originals, checkpoint["recording"]["video_frame_indices"])
            if self._trajectory:
                self._prepare_resumed_trajectory(checkpoint_frame, metadata, typed_commands)
                pa.Table.from_pylist([], schema=self._schema)
                self._action_log = resources.enter_context(self._journal_target.open("a", encoding="utf-8"))
            if len(self._videos) > 1:
                self._video_encoders = resources.enter_context(
                    ThreadPoolExecutor(
                        max_workers=min(4, len(self._videos)), thread_name_prefix="camera-encode"
                    )
                )
            self._resources = resources.pop_all()

        self._active = True
        physics = runtime.env.physics
        state_enabled = any(attempt.settings[flag] for _, flag in STATE_SWITCHES) or (
            self._trajectory and (physics.cloths or len(physics.drive_dofs))
        )
        if scoring is not None or state_enabled or self._trajectory:
            self._background = BackgroundWriter()
        if self._videos:
            self._video_writer = BackgroundWriter()
        if state_enabled:
            self._state_stream = StateStream(
                attempt, physics, self._background, resume_frame=checkpoint_frame
            )
        if scoring is not None:
            from tools.eval.rubrics import (  # noqa: PLC0415 Reopen rubrics stream on resume.
                RUBRIC_STREAM,
                RubricScene,
            )

            if self._state_stream is None:
                attempt.header["state_layout"] = state_layout(physics)
            rubric_path = attempt.path / RUBRIC_STREAM
            rubric_path.parent.mkdir(parents=True, exist_ok=True)
            last = _truncate_frames_stream(
                rubric_path, checkpoint_frame, is_particle=False, particles=scoring.particles
            )
            if last != checkpoint_frame:
                raise ValueError(f"Missing rubric input at checkpoint frame {checkpoint_frame}")
            scoring.writer = self._background
            scoring.output = rubric_path.open("ab")
            scoring.scene = RubricScene(runtime.env, recording=True)
            scoring.scene.samples = []
            self._resources.callback(scoring.close)
        write_json(attempt.path / "attempt.json", attempt.header)
        return self.status

    def _restore_video_prefix(self, originals, indices):
        """Reuse only the common decodable prefix. The live renderer supplies the checkpoint frame."""
        if not all(originals.values()):
            return
        with ExitStack() as stack:
            try:
                readers = {
                    name: stack.enter_context(av.open(str(path))).decode(video=0)
                    for name, path in originals.items()
                }
                previous = -1
                for frame in indices:
                    if not previous < frame < self._steps:
                        break
                    images = {
                        name: next(reader).to_ndarray(format="rgb24") for name, reader in readers.items()
                    }
                    self.record_images(images, frame)
                    previous = frame
            except (StopIteration, av.error.FFmpegError, OSError, IndexError):
                # An interrupted MP4 may end before the last checkpointed image.
                return

    def _prepare_resumed_trajectory(
        self, checkpoint_frame: int, metadata: dict, typed_commands: bool
    ) -> None:
        """Truncate prior Parquet/journal records to checkpoint_frame and prepare for append."""
        for chunk in self._data_target.parent.glob(f"{self._data_target.stem}.part-*.parquet"):
            chunk.unlink(missing_ok=True)
        self._data_target.with_suffix(".parquet.tmp").unlink(missing_ok=True)
        video_count = len(self._info["video_frame_indices"])
        if self._data_target.is_file():
            table = pq.read_table(self._data_target)
            self._schema = table.schema
            kept = table.filter(pc.less_equal(table["next.source_frame_id"], checkpoint_frame))
            if kept.num_rows != checkpoint_frame:
                raise ValueError("Incomplete trajectory before checkpoint")
            # Never let a missing pre-crash image silently refer to a post-resume image.
            image_key = "observation.image_frame_index"
            kept = kept.set_column(
                self._schema.get_field_index(image_key),
                self._schema.field(image_key),
                pc.if_else(pc.less(kept[image_key], video_count), kept[image_key], -1),
            )
            self._started_monotonic -= kept["elapsed_wall_s"][-1].as_py()
            durable_write(self._schema_target, self._schema.serialize())
            if kept.num_rows > 0:
                part0 = self._data_target.with_suffix(".part-000000.parquet")
                buffer = pa.BufferOutputStream()
                pq.write_table(kept, buffer, compression="zstd")
                durable_write(part0, buffer.getvalue())
                self._row_chunks = [part0]
            lines = []
            for row in kept.to_pylist():
                action = {
                    "step": row["frame_index"] + 1,
                    "source_frame_id": row["source_frame_id"],
                    "next.source_frame_id": row["next.source_frame_id"],
                    "timestamp": row["timestamp"],
                    "elapsed_wall_s": row["elapsed_wall_s"],
                    "observation.state": row["observation.state"],
                    "action": row["action"],
                    "index": row["index"],
                    "observation.image_frame_index": row["observation.image_frame_index"],
                    "task_result": json.loads(row["next.task_result_json"]),
                    "next_sim_state": json.loads(row["next.sim_state_json"]),
                }
                if "move_sequence" in row:
                    action["move_sequence"] = row["move_sequence"]
                if "settling" in row:
                    action["settling"] = row["settling"]
                if row.get("command.type") is not None:
                    action["command.type"] = row["command.type"]
                    action["command.values"] = row["command.values"]
                lines.append(json.dumps(action, separators=(",", ":")) + "\n")
            durable_write(self._journal_target, "".join(lines).encode("utf-8"))
            self._data_target.unlink()
            return

        if self._schema_target.is_file():
            self._schema = pa.ipc.read_schema(pa.BufferReader(self._schema_target.read_bytes()))
        else:
            # A crash during finalization can leave only the action journal.
            self._schema = _trajectory_schema(
                dict(metadata, schema_version=self._info["data_schema_version"]),
                typed_commands=typed_commands,
                attempt=self._attempt,
            )
            durable_write(self._schema_target, self._schema.serialize())
        kept_events = []
        if self._journal_target.is_file():
            for event in read_events(self._journal_target):
                if event.get("next.source_frame_id", event.get("step", 0)) <= checkpoint_frame:
                    if event["observation.image_frame_index"] >= video_count:
                        event["observation.image_frame_index"] = -1
                    kept_events.append(event)
        if len(kept_events) != checkpoint_frame:
            raise ValueError("Incomplete action journal before checkpoint")
        self._started_monotonic -= kept_events[-1]["elapsed_wall_s"]
        durable_write(
            self._journal_target,
            "".join(json.dumps(event, separators=(",", ":")) + "\n" for event in kept_events).encode("utf-8"),
        )
        if kept_events:
            rows = []
            for event in kept_events:
                frame = event["step"] - 1
                row = dict(event)
                row.update(
                    frame_index=frame,
                    episode_index=self._episode_index,
                    task_index=self._task_index,
                    index=event.get(
                        "index",
                        self._global_index_start + frame * self._global_index_stride,
                    ),
                )
                row["next.timestamp"] = (frame + 1) * self._control_dt
                row["next.sim_state_json"] = json.dumps(event["next_sim_state"], separators=(",", ":"))
                row["next.task_result_json"] = json.dumps(event["task_result"], separators=(",", ":"))
                rows.append(row)
            part0 = self._data_target.with_suffix(".part-000000.parquet")
            buffer = pa.BufferOutputStream()
            pq.write_table(pa.Table.from_pylist(rows, schema=self._schema), buffer, compression="zstd")
            durable_write(part0, buffer.getvalue())
            self._row_chunks = [part0]

    def flush_streams(self) -> None:
        """Wait for all queued background state/rubric/trajectory writes to hit disk."""
        for writer in (self._background, self._video_writer):
            if writer is None:
                continue
            done = threading.Event()
            writer.submit(done.set)
            while not done.wait(0.25):
                if writer.error is not None:
                    raise writer.error
                if not writer.thread.is_alive():
                    raise RuntimeError("Recording writer stopped during checkpoint")
        if self._scoring is not None:
            self._scoring.output.flush()
            os.fdatasync(self._scoring.output.fileno())

    def record_images(self, images: dict, source_frame_id: int) -> None:
        """Save a camera sample at its physical control timestamp."""
        if not self._videos:
            return
        frame_index = source_frame_id - self._first_frame
        indices = self._info["video_frame_indices"]
        if indices and indices[-1] == frame_index:
            return
        if images.keys() != self._videos.keys():
            raise ValueError("Evaluation recording is missing a camera frame")
        if self._video_writer is None:
            self._write_images(images, frame_index)
        else:
            self._video_writer.submit(
                self._write_images, {name: image.copy() for name, image in images.items()}, frame_index
            )
        indices.append(frame_index)

    def _write_images(self, images, frame_index):
        started = time.perf_counter()
        if self._video_encoders is None:
            for name, writer in self._videos.items():
                writer.append(images[name], frame_index)
        else:
            # The background writer waits for this frame before writing the next one to each stream.
            pending = [
                self._video_encoders.submit(writer.append, images[name], frame_index)
                for name, writer in self._videos.items()
            ]
            for frame in pending:
                frame.result()
        self._write_times["video_encode_write_s"] += time.perf_counter() - started

    def video_due(self, source_frame_id, *, boundary=False):
        if not self._videos:
            return False
        frame = source_frame_id - self._first_frame
        indices = self._info["video_frame_indices"]
        if indices and indices[-1] == frame:
            return False
        tick = self._video_fps * Fraction(self._control_dt).limit_denominator(1_000_000)
        return boundary or frame == 0 or frame * tick // 1 > (frame - 1) * tick // 1

    def record_delay_rng(self, rng):
        if self._state_stream is not None:
            self._state_stream.delay_rng = rng

    def start_settle(self, source_frame_id, steps):
        self._info["settle"] = self._attempt.header["settle"] = dict(
            start_frame=source_frame_id,
            end_frame=source_frame_id + steps,
            steps=steps,
            duration_s=steps * self._control_dt,
        )

    def record_step(
        self,
        runtime,
        state: np.ndarray,
        source_frame_id: int,
        task_result: dict,
        command=None,
        *,
        settling=False,
    ) -> None:
        """Pair the pre-action observation with the command actually applied this step.

        Args:
            state: External joint coordinates, shape [robot.action_dim], before stepping.
            source_frame_id: Runtime frame index of the pre-action observation.
            task_result: Cached post-action result, without another task update.
        """
        expected = self._first_frame + self._steps
        if source_frame_id != expected or runtime.frame_id != expected + 1:
            raise ValueError("Evaluation recording skipped a physical control step")
        snapshot = self._state_stream.capture(runtime.frame_id, task_result) if self._state_stream else None
        if self._scoring is not None:
            self._scoring.commit(runtime.frame_id)
        if not self._trajectory:
            self._steps += 1
            self._info["terminal_source_frame_id"] = runtime.frame_id
            return
        next_state = (
            runtime.read_evaluation_state(snapshot)
            if snapshot is not None
            else runtime.read_evaluation_state()
        )
        if len(self._rows) >= (16 if self._attempt is not None else 128):
            self._flush()
        index = self._global_index_start + self._steps * self._global_index_stride
        if self._overflow_indices is not None:
            start, stride, limit = self._overflow_indices
            if self._steps >= limit:
                index = start + (self._steps - limit) * stride
        self._rows.append(
            {
                "observation.state": np.asarray(state, dtype=np.float32).tolist(),
                "action": next_state["applied_action"],
                **(
                    {"command.type": command.type.value, "command.values": command.values.tolist()}
                    if command is not None
                    else {}
                ),
                "timestamp": self._steps * self._control_dt,
                "frame_index": self._steps,
                "episode_index": self._episode_index,
                "task_index": self._task_index,
                "index": index,
                "source_frame_id": source_frame_id,
                "observation.image_frame_index": len(self._info["video_frame_indices"]) - 1,
                "next.source_frame_id": runtime.frame_id,
                "next.timestamp": (self._steps + 1) * self._control_dt,
                "next.sim_state_json": json.dumps(next_state, separators=(",", ":")),
                "next.task_result_json": json.dumps(task_result, separators=(",", ":")),
                "elapsed_wall_s": time.monotonic() - self._started_monotonic,
            }
        )
        row = self._rows[-1]
        if self._attempt is not None:
            current = self._attempt.current
            row["move_sequence"] = current["sequence"] if current is not None else None
            row["settling"] = settling
        action = {
            "step": self._steps + 1,
            "source_frame_id": row["source_frame_id"],
            "next.source_frame_id": row["next.source_frame_id"],
            "timestamp": row["timestamp"],
            "elapsed_wall_s": row["elapsed_wall_s"],
            "observation.state": row["observation.state"],
            "action": row["action"],
            "next.qpos": next_state["qpos"],
        }
        if self._attempt is not None:
            action["index"] = index
            action["move_sequence"] = row["move_sequence"]
            action["settling"] = settling
            action["task_result"] = task_result
            action["next_sim_state"] = next_state
            action["observation.image_frame_index"] = row["observation.image_frame_index"]
        if command is not None:
            action["command.type"] = row["command.type"]
            action["command.values"] = row["command.values"]
        self._action_log.write(json.dumps(action, separators=(",", ":")) + "\n")
        self._action_log.flush()
        os.fdatasync(self._action_log.fileno())
        self._steps += 1
        # A reset may replace the runtime before the recorder is finalized.
        self._info.update(
            terminal_state_qpos=next_state["qpos"],
            terminal_source_frame_id=runtime.frame_id,
        )

    def _flush(self) -> None:
        if self._rows:
            if self._attempt is None:
                table = pa.Table.from_pylist(self._rows, schema=self._schema)
                self._writer.write_table(table)
            else:
                path = self._data_target.with_suffix(f".part-{len(self._row_chunks):06d}.parquet")
                self._row_chunks.append(path)
                self._background.submit(self._write_chunk, path, self._rows)
            self._rows = []

    def _write_chunk(self, path, rows):
        start = time.perf_counter()
        table = pa.Table.from_pylist(rows, schema=self._schema)
        buffer = pa.BufferOutputStream()
        pq.write_table(table, buffer, compression="zstd")
        compressed = time.perf_counter()
        durable_write(path, buffer.getvalue())
        self._write_times["trajectory_compression_s"] += compressed - start
        self._write_times["trajectory_write_s"] += time.perf_counter() - compressed

    def _join_chunks(self):
        if not self._row_chunks:
            with pq.ParquetWriter(self._data_target, self._schema, compression="zstd"):
                pass
            return
        if len(self._row_chunks) == 1:
            self._row_chunks[0].replace(self._data_target)
            return
        temporary = self._data_target.with_suffix(".parquet.tmp")
        with temporary.open("xb") as stream:
            with pq.ParquetWriter(stream, self._schema, compression="zstd") as writer:
                for path in self._row_chunks:
                    writer.write_table(pq.read_table(path))
            stream.flush()
            os.fdatasync(stream.fileno())
        temporary.replace(self._data_target)
        for path in self._row_chunks:
            path.unlink()

    def finish(self, *, complete: bool, final_result=None) -> dict:
        """Close all encoders and Parquet before acknowledging a completed recording."""
        if not self.active:
            if complete and self._info["status"] != "saved":
                raise ValueError("No completed evaluation recording is available")
            return self.status
        self._active = False
        self._info["status"] = "failed"
        with self._resources:
            with ExitStack() as writers:
                if self._state_stream is not None:
                    writers.callback(self._state_stream.close)
                if self._video_writer is not None:
                    writers.callback(self._video_writer.close)
                if self._background is not None:
                    writers.callback(self._background.close)
                if self._trajectory and final_result is not None:
                    final_json = json.dumps(final_result, separators=(",", ":"))
                    if self._rows:
                        self._rows[-1]["next.task_result_json"] = final_json
                    else:
                        self._schema = self._schema.with_metadata(
                            {**self._schema.metadata, b"eva.final_task_result": final_json.encode()}
                        )
                self._flush()
            if self._attempt is not None and self._trajectory:
                self._join_chunks()
                self._schema_target.unlink(missing_ok=True)
        if self._trajectory:
            # The journal only protects steps not yet in the Parquet; the final Parquet holds them all.
            self._journal_target.unlink()
        self._info.update(
            status="saved" if complete else ("incomplete" if self._attempt is not None else "cancelled"),
            terminal_sim_time=self._steps * self._control_dt,
        )
        if self._attempt is not None:
            self._attempt.header["video"] = dict(
                frame_indices=self._info["video_frame_indices"],
                paths={
                    key: Path(path).relative_to(self._prefix).as_posix()
                    for key, path in self._info["video_paths"].items()
                },
            )
            self._attempt.header["recording_io"] = self._write_times
        if complete and self._videos and not self._info["video_frame_indices"]:
            self._info["status"] = "failed"
            raise ValueError("Evaluation recording contains no policy observation frames")
        return self.status

    @property
    def active(self) -> bool:
        return self._active

    @property
    def status(self) -> dict:
        return {**self._info, "length": self._steps}


class BackgroundWriter:
    """Serialize disk work in order, with bounded back-pressure and error propagation."""

    def __init__(self):
        self.pending = queue.Queue(maxsize=8)
        self.error = None
        self.closed = False
        self.thread = threading.Thread(target=self.run, name="evaluation-recording")
        self.thread.start()

    def submit(self, operation, *args):
        while True:
            if self.error is not None:
                raise self.error
            try:
                self.pending.put((operation, args), timeout=0.25)
                return
            except queue.Full:
                continue

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.submit(None)
        finally:
            self.thread.join()
        if self.error is not None:
            raise self.error

    def run(self):
        try:
            while True:
                operation, args = self.pending.get()
                if operation is None:
                    return
                operation(*args)
        except BaseException as exc:
            self.error = exc


class HostArrays:
    """Reuse pinned buffers and submit every extra Warp read before one synchronization."""

    def __init__(self, device):
        self.device = device
        self.sources = []
        self.indices = {}
        self.buffers = {}
        self.copy_events = None
        self.measure_copy = False
        self.gpu_copy_s = 0.0

    def stage(self, array):
        if (index := self.indices.get(id(array))) is not None:
            return index
        index = len(self.sources)
        self.sources.append(array)
        self.indices[id(array)] = index
        return index

    def enqueue(self, stream):
        host = []
        self.measure_copy = stream is not None and any(
            array.size and array.device.is_cuda for array in self.sources
        )
        if self.measure_copy:
            if self.copy_events is None:
                self.copy_events = tuple(wp.Event(device=self.device, enable_timing=True) for _ in range(2))
            stream.record_event(self.copy_events[0])
        for index, array in enumerate(self.sources):
            if array.size == 0 or not array.device.is_cuda:
                host.append(array)
                continue
            key = index, array.shape, array.dtype
            destination = self.buffers.get(key)
            if destination is None:
                destination = self.buffers[key] = wp.empty(
                    array.shape, dtype=array.dtype, device="cpu", pinned=True
                )
            host.append(destination)
            wp.copy(destination, array, stream=stream)
        if self.measure_copy:
            stream.record_event(self.copy_events[1])
        self.sources.clear()
        self.indices.clear()
        return host

    def copied(self):
        if self.measure_copy:
            self.gpu_copy_s += wp.get_event_elapsed_time(*self.copy_events, synchronize=False) / 1000


def freeze(value, host):
    """Capture mutable host fields and defer Warp arrays to the shared copy batch."""
    if isinstance(value, wp.array):
        return wp.array, host.stage(value)
    if isinstance(value, np.ndarray):
        return np.ndarray, value.copy()
    if hasattr(value, "detach"):
        return np.ndarray, value.detach().cpu().numpy().copy()
    if isinstance(value, Enum):
        return None, value.name
    if isinstance(value, dict):
        return "mapping", [(freeze(k, host), freeze(v, host)) for k, v in value.items()]
    for container, tag in ((deque, "deque"), (tuple, "tuple"), (set, "set"), (list, "list")):
        if isinstance(value, container):
            return tag, [freeze(v, host) for v in value]
    if hasattr(type(value), "_wp_scalar_type_"):
        return "tuple", [freeze(v, host) for v in value]
    if value is None or isinstance(value, (bool, str, bytes, int, float, np.generic)):
        return None, value
    raise TypeError(f"Unsupported behavior state value {type(value).__name__}")


def resolve_value(frozen, arrays):
    kind, value = frozen
    if kind is wp.array:
        return arrays[value].copy()
    if kind in (None, np.ndarray):
        return value
    if kind == "list":
        return [resolve_value(item, arrays) for item in value]
    if kind == "mapping":
        value = [(resolve_value(k, arrays), resolve_value(v, arrays)) for k, v in value]
    else:
        value = [resolve_value(item, arrays) for item in value]
    return msgpack.ExtType(CONTAINER, pack_state((kind, value)))


class StateStream:
    def __init__(self, attempt, physics, writer, *, resume_frame: int | None = None):
        self.attempt = attempt
        self.physics = physics
        self.settings = attempt.settings
        directory = attempt.path / "data"
        directory.mkdir(exist_ok=True)
        self.streams = tuple(name for name, flag in STATE_SWITCHES if self.settings[flag])
        self.object_ids = np.array(
            sorted({body for _, bodies, _, _ in physics.objects for body in bodies}), dtype=np.intp
        )
        self.previous_positions = (
            physics.host_state[0][self.object_ids, :3].copy()
            if resume_frame is not None and self.object_ids.size
            else None
        )
        self.copier = HostArrays(physics.model.device)
        self.writer = writer
        self.particles = ParticleCodec()
        self.timings = {name: dict(compression_s=0.0, write_s=0.0) for name in self.streams}
        with ExitStack() as resources:
            if resume_frame is None:
                self.outputs = {
                    name: resources.enter_context((directory / f"{name}.frames").open("xb"))
                    for name in self.streams
                }
                if "particles" in self.outputs:
                    self.outputs["particles"].write(PARTICLE_MAGIC)
                    self.outputs["particles"].flush()
            else:
                self.outputs = {}
                for name in self.streams:
                    stream_path = directory / f"{name}.frames"
                    _truncate_frames_stream(
                        stream_path,
                        resume_frame,
                        is_particle=(name == "particles"),
                        particles=self.particles if name == "particles" else None,
                    )
                    self.outputs[name] = resources.enter_context(stream_path.open("ab"))
            self.resources = resources.pop_all()
        self.prepared = None
        self.delay_rng = None
        self.trajectory_arrays = ()
        if self.settings["record_trajectory"]:
            if physics.cloths:
                self.trajectory_arrays += ("particle_q",)
            if len(physics.drive_dofs):
                self.trajectory_arrays += ("joint_target_qd",)
        self.physics.recording_readback = self.prepare
        self.capture_s = self.copy_s = self.enqueue_s = 0.0
        attempt.header["state_layout"] = state_layout(physics)

    def stage_arrays(self, arrays):
        return [(name, self.copier.stage(array)) for name, array in arrays if array is not None]

    def prepare(self, has_forces, stream):
        started = time.perf_counter()
        physics, host = self.physics, self.copier
        frame = physics.frame
        values = []
        if "rigid" in self.streams:
            rigid = dict(
                applied_action=physics.applied_qpos.copy(),
                sim_time=physics.sim_time,
            )
            arrays = frame_arrays(physics)
            if isinstance(physics.wheel_angles, wp.array):
                arrays += (("wheel_angles", physics.wheel_angles),)
            else:
                rigid["wheel_angles"] = physics.wheel_angles.copy()
            if physics.base_binding is not None:
                rigid["base_command"] = physics.base_command.copy()
            values.append(("rigid", rigid, self.stage_arrays(arrays)))
        if records_particle_frame(physics, self.settings, frame):
            values.append(("particles", {}, self.stage_arrays(particle_frame_arrays(physics))))
        if "behaviors" in self.streams and physics.behaviors:
            behaviors = [
                (
                    b.obj.name,
                    [(name, freeze(attrgetter(name)(b), host)) for name in b.recording_fields],
                    self.stage_arrays(b.recording_arrays()),
                )
                for b in physics.behaviors
            ]
        else:
            behaviors = []
        if "contacts" in self.streams:
            cloth_forces = physics.cloth_contact_forces()
            extra = {"cloth_forces": cloth_forces.copy()} if cloth_forces is not None else {}
            values.append(("contacts", extra, self.stage_arrays(self.contact_arrays(has_forces))))
        trajectory = self.stage_arrays(
            (name, getattr(physics.state_0 if name == "particle_q" else physics.control, name))
            for name in self.trajectory_arrays
        )
        self.prepared = frame, values, behaviors, trajectory, host.enqueue(stream)
        self.copy_s += time.perf_counter() - started

    def capture(self, frame, result):
        started = time.perf_counter()
        physics = self.physics
        if self.prepared is None:  # reset was published before the recorder was opened
            stream = wp.get_stream(physics.model.device) if physics.model.device.is_cuda else None
            self.prepare(physics.host_state[-1] is not None, stream)
            if stream is not None:
                wp.synchronize_stream(stream)
        prepared_frame, values, behaviors, trajectory, hosts = self.prepared
        self.prepared = None
        if prepared_frame != frame:
            raise ValueError(f"Recorded readback is at frame {prepared_frame}, expected {frame}")
        self.copier.copied()
        arrays = [array.numpy() for array in hosts]
        states = []
        for name, value, slots in values:
            captured = {key: arrays[index] for key, index in slots}
            value.update(
                self.compact_contacts(captured)
                if name == "contacts"
                else {key: array.copy() for key, array in captured.items()}
            )
            states.append((name, value))
        if "rigid" in self.streams:
            rigid = next(value for name, value in states if name == "rigid")
            rigid.update(
                zip(("body_q", "body_qd", "joint_q", "joint_qd"), physics.host_state[:4], strict=True)
            )
            rigid["verification"] = result
            if self.object_ids.size:
                self.record_motion(frame, rigid["body_q"], rigid["body_qd"])
            if self.delay_rng is not None:
                rigid["action_delay_rng_json"] = json.dumps(self.delay_rng.bit_generator.state)
        if behaviors:
            states.append(
                (
                    "behaviors",
                    {
                        owner: dict(
                            fields={name: resolve_value(value, arrays) for name, value in fields},
                            arrays={name: arrays[i].copy() for name, i in slots},
                        )
                        for owner, fields, slots in behaviors
                    },
                )
            )
        submitted = time.perf_counter()
        if states:
            self.writer.submit(self.append, frame, states)
        finished = time.perf_counter()
        self.capture_s += finished - started
        self.enqueue_s += finished - submitted
        return {name: arrays[index] for name, index in trajectory}

    def record_motion(self, frame, positions, velocities):
        """Flag large horizontal or upward displacements and fast spin for review only."""
        current = positions[self.object_ids, :3]
        previous, self.previous_positions = self.previous_positions, current
        if previous is None:
            return
        delta = current - previous
        jumps = np.maximum(np.hypot(delta[:, 0], delta[:, 1]), delta[:, 2])
        velocity = velocities[self.object_ids]
        spin = np.linalg.norm(velocity[:, 3:], axis=1)
        motion = self.attempt.metrics.setdefault("rigid_motion", {})
        for kind, values, threshold in (
            ("displacement_m", jumps, REVIEW_DISPLACEMENT_M),
            ("angular_speed_rad_s", spin, REVIEW_ANGULAR_SPEED_RAD_S),
        ):
            index = int(values.argmax())
            peak = float(values[index])
            metric = motion.setdefault(kind, dict(threshold=threshold, flagged_steps=0))
            if peak >= threshold:
                metric["flagged_steps"] += 1
                metric.setdefault("first_frame", frame)
                metric.setdefault("first_body", self.physics.rigid_labels[self.object_ids[index]])
            if "peak" not in metric or peak > metric["peak"]:
                metric.update(
                    peak=peak,
                    frame=frame,
                    body=self.physics.rigid_labels[self.object_ids[index]],
                    speed_m_s=float(np.linalg.norm(velocity[index, :3])),
                )

    def contact_arrays(self, has_forces):
        physics = self.physics
        arrays = ()
        if has_forces:
            sensor = physics.contact_sensor
            arrays += (
                ("friction", sensor.force_matrix_friction),
                ("total_force", sensor.total_force),
                ("total_force_friction", sensor.total_force_friction),
            )
            arrays += rigid_contact_arrays(physics)
        if physics.history_sensor is not None:
            arrays += (("history", physics.contact_history), ("history_cursor", physics.history_cursor))
        return arrays

    def compact_contacts(self, entry):
        forces = self.physics.host_state[-1]
        if forces is not None:
            friction = entry.pop("friction").reshape(forces.shape)
            active = np.any(np.abs(forces) > CONTACT_EPSILON, axis=-1)
            active |= np.any(np.abs(friction) > CONTACT_EPSILON, axis=-1)
            pair = np.nonzero(active)
            entry.update(
                bodies=np.column_stack(pair).astype(np.int32), force=forces[pair], friction=friction[pair]
            )
        count = int(entry["point_count"][0]) if "point_count" in entry else 0
        return {
            name: (array[:count] if name.startswith("point.") else array).copy()
            for name, array in entry.items()
        }

    def append(self, frame, states):
        for name, value in states:
            started = time.perf_counter()
            if name == "particles":
                self.particles.begin(frame)
                value = {key: self.particles.encode(key, array) for key, array in value.items()}
            raw = pack_state(value)
            data = pa.compress(raw, codec="zstd")
            compressed = time.perf_counter()
            stream = self.outputs[name]
            stream.write(RECORD.pack(frame, len(data), len(raw)))
            stream.write(data)
            stream.flush()
            os.fdatasync(stream.fileno())
            self.timings[name]["compression_s"] += compressed - started
            self.timings[name]["write_s"] += time.perf_counter() - compressed

    def close(self):
        self.physics.recording_readback = None
        self.resources.close()
        self.attempt.header["state_io"] = dict(
            capture_s=self.capture_s,
            prepare_readback_s=self.copy_s,
            gpu_copy_s=self.copier.gpu_copy_s,
            queue_wait_s=self.enqueue_s,
            writer=self.timings,
        )


def records_particle_frame(physics, settings, frame):
    """Return whether a control boundary is available in the particle replay stream."""
    return (
        settings["record_particle_state"]
        and physics.model.particle_count > 0
        and frame % settings["particle_state_stride"] == 0
    )


def state_layout(physics):
    model = physics.model
    history = physics.history_sensor
    return dict(
        body_labels=list(model.body_label),
        joint_labels=list(model.joint_label),
        shape_body=model.shape_body.numpy().tolist(),
        shape_labels=list(model.shape_label),
        shape_frames=physics.shape_frames.tolist(),
        rigid_labels=list(physics.rigid_labels),
        joint_q_start=model.joint_q_start.numpy().tolist(),
        joint_qd_start=model.joint_qd_start.numpy().tolist(),
        contact_history=None
        if history is None
        else {
            "sensing": list(history.sensing_indices),
            "counterparts": [list(row) for row in history.counterpart_indices],
        },
        particle_groups={
            name: [spec[0].start, spec[0].stop] for name, spec in (*physics.cloths, *physics.particle_groups)
        },
        behaviors=[dict(object=b.obj.name, type=type(b).__name__) for b in physics.behaviors],
    )


def restore_frame(physics, frame, streams):
    """Assign recorded arrays directly. FK is intentionally bypassed for recorded body transforms."""
    state = physics.state_0
    if (rigid := streams.get("rigid")) is None:
        raise ValueError(f"No rigid state at frame {frame}")
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        getattr(state, name).assign(rigid[name])
    for name, array in frame_arrays(physics):
        if array is not None and name in rigid:
            array.assign(rigid[name])
    physics.applied_qpos = rigid["applied_action"].copy()
    if isinstance(physics.wheel_angles, wp.array):
        physics.wheel_angles.assign(rigid["wheel_angles"])
    else:
        physics.wheel_angles[:] = rigid["wheel_angles"]
    if "base_command" in rigid:
        physics.base_command = rigid["base_command"].copy()
    physics._wheel_frame = physics.frame = frame
    physics.sim_time = rigid["sim_time"]
    if (particles := streams.get("particles")) is not None:
        for name, array in particle_frame_arrays(physics):
            if array is not None and name in particles:
                array.assign(particles[name])
    observations = []
    restored = {}
    if (behaviors := streams.get("behaviors")) is not None:
        for behavior in physics.behaviors:
            values = behaviors[behavior.obj.name]
            derived = {}
            writable = {}
            for name, value in values["fields"].items():
                if _read_only_telemetry(behavior, name):
                    derived[name] = value
                else:
                    writable[name] = value
            writable.update({name: values["arrays"][name] for name, _ in behavior.recording_arrays()})
            restored[behavior.obj.name] = writable
            if derived:
                observations.append((behavior, derived))
    physics._sensed = None
    physics._cloth_forces = None
    physics.playback_forces = None
    physics.playback_cloth_forces = None
    if (contacts := streams.get("contacts")) is not None:
        if "cloth_forces" in contacts:
            physics.playback_cloth_forces = contacts["cloth_forces"]
        if "bodies" in contacts:
            sensor = physics.contact_sensor
            count = physics.model.body_count
            forces = np.zeros((count, sensor.force_matrix.size // count, 3), dtype=np.float32)
            friction = np.zeros_like(forces)
            pairs = tuple(contacts["bodies"].T)
            forces[pairs], friction[pairs] = contacts["force"], contacts["friction"]
            physics.playback_forces = forces
            sensor.force_matrix_friction.assign(friction.reshape(*sensor.force_matrix_friction.shape, 3))
            if "total_force" in contacts:
                sensor.total_force.assign(contacts["total_force"])
                sensor.total_force_friction.assign(contacts["total_force_friction"])
        for name, array in rigid_contact_arrays(physics):
            if name in contacts:
                value = contacts[name]
                array[: len(value)].assign(value)
        if "history" in contacts:
            physics.contact_history.assign(contacts["history"])
            physics.history_cursor.assign(contacts["history_cursor"])

    if behaviors is not None:
        physics.restore_behavior_states(restored)

    # Derived properties can read contacts and other restored behaviors.
    for behavior, derived in observations:
        actual = dict(behavior.privileged_state())
        for name, expected in derived.items():
            try:
                np.testing.assert_equal(actual[name], expected)
            except AssertionError as error:
                raise ValueError(
                    f"Recorded telemetry {behavior.obj.name}.{name} differs at frame {frame}"
                ) from error


def _read_only_telemetry(behavior, name):
    """Identify getter-only properties that cannot be restored through in-place assignment."""
    parents, _, field = name.rpartition(".")
    owner = attrgetter(parents)(behavior) if parents else behavior
    descriptor = getattr(type(owner), field, None)
    if not isinstance(descriptor, property) or descriptor.fset is not None:
        return False
    value = getattr(owner, field)
    return not isinstance(value, wp.array) and not hasattr(value, "detach")


def rigid_contact_arrays(physics):
    """The same Newton per-point observables used by contact-location checks."""
    observables = physics.rigid_observables
    contacts = observables.contacts
    if contacts is None or observables.contact_f is None:
        return ()
    return (
        ("point_count", contacts.rigid_contact_count),
        ("point.shape0", contacts.rigid_contact_shape0),
        ("point.shape1", contacts.rigid_contact_shape1),
        ("point.normal", contacts.rigid_contact_normal),
        ("point.local0", contacts.rigid_contact_point0),
        ("point.local1", contacts.rigid_contact_point1),
        ("point.force", observables.contact_f),
    )


def _archive_video(target):
    """Preserve the original MP4 before re-opening the live video path."""
    if not target.exists():
        return None
    part = 1
    while (archived := target.with_name(f"{target.stem}.before_resume_{part:04d}.mp4")).exists():
        part += 1
    return target.replace(archived)


def _truncate_frames_stream(
    path: Path,
    max_frame: int,
    *,
    is_particle: bool = False,
    particles: ParticleCodec | None = None,
) -> int:
    """Truncate a .frames stream to complete records <= max_frame and rebuild ParticleCodec state."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            if is_particle:
                stream.write(PARTICLE_MAGIC)
            stream.flush()
            os.fdatasync(stream.fileno())
        return -1
    target_block = max_frame // PARTICLE_KEYFRAME_INTERVAL
    with path.open("r+b") as stream:
        if is_particle:
            magic = stream.read(len(PARTICLE_MAGIC))
            if magic == b"":
                stream.write(PARTICLE_MAGIC)
                valid_offset = len(PARTICLE_MAGIC)
            elif magic == PARTICLE_MAGIC:
                valid_offset = len(PARTICLE_MAGIC)
            else:
                raise ValueError(f"Unsupported particle stream format in {path}")
        else:
            valid_offset = 0
        last_frame = -1
        while header := stream.read(RECORD.size):
            if len(header) != RECORD.size:
                break
            frame, length, raw_length = RECORD.unpack(header)
            if frame > max_frame or frame <= last_frame:
                break
            data = stream.read(length)
            if len(data) != length:
                break
            if particles is not None and frame // PARTICLE_KEYFRAME_INTERVAL == target_block:
                decoded = pa.decompress(data, decompressed_size=raw_length, codec="zstd")
                particles.begin(frame)
                msgpack.unpackb(decoded, ext_hook=particles.decode_extra)
            valid_offset = stream.tell()
            last_frame = frame
        stream.truncate(valid_offset)
        stream.flush()
        os.fdatasync(stream.fileno())
    return last_frame
