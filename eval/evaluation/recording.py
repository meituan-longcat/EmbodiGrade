"""Record action traces, policy and terminal images, and evaluation diagnostics."""
from __future__ import annotations

import json
import logging
import os
import socket
import time
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from eval.evaluation.runtime import append_trial


class EvaluationTrace:
    """Attach execution context to phase transitions without logging image payloads."""

    def __init__(self, node) -> None:
        self.node = node
        self.enabled = os.environ.get("EVA_EVAL_TRACE_STAGES") == "1"
        self.next_heartbeat = time.monotonic()
        if self.enabled:
            logging.getLogger("eva_sim.run").setLevel(logging.DEBUG)

    def stage(self, name: str, *, force: bool = False) -> None:
        """Log one stage with the accepted and acknowledged action timestamps."""
        if not self.enabled and not force:
            return
        node = self.node
        runtime = node.manager.env.runtime
        print(
            f"[EVAL_TRACE] stage={name} monotonic={time.monotonic():.9f} "
            f"task_item={node.manager.task_item_index} layout={node.manager.layout_index} "
            f"frame={runtime.frame_id} evaluation_steps={node.control.evaluation_steps} "
            f"state={node.control.state.value} reason={node.control.stop_reason} "
            f"received_t={None if node.motion is None else node.motion.t} "
            f"applied_t={node.applied_action_time} pending_t={node._pending_action_time} "
            f"recorded_frames={node._eval_recorder.status['length']} "
            f"world={node.manager.world_instance_id}",
            flush=True,
        )

    def heartbeat(self) -> None:
        """Publish a sparse heartbeat even when no new action arrives."""
        now = time.monotonic()
        if now >= self.next_heartbeat:
            self.stage("heartbeat", force=True)
            self.next_heartbeat = now + 30.0


class ObservationVideo:
    """Encode policy observations and the terminal image at their capture times."""

    def __init__(self, path: Path, control_dt: float) -> None:
        self._time_base = Fraction(control_dt).limit_denominator(1_000_000)
        self._container = av.open(str(path), "w")
        self._stream = self._container.add_stream("libx264", rate=1 / self._time_base)
        self._stream.pix_fmt = "yuv420p"
        self._stream.thread_count = 1
        self._stream.codec_context.time_base = self._time_base
        self._stream.codec_context.max_b_frames = 0
        self._stream.options = {"crf": "18"}
        self._frame: av.VideoFrame | None = None
        self._durations: dict[int, int] = {}

    def append(self, image: np.ndarray, frame_index: int) -> None:
        """Append one RGB image; each stored frame plays exactly once."""
        if self._frame is None:
            self._stream.height, self._stream.width = image.shape[:2]
        else:
            self._encode(frame_index)
        self._frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        self._frame.pts = frame_index
        self._frame.time_base = self._time_base

    def _encode(self, end_frame: int) -> None:
        self._durations[self._frame.pts] = end_frame - self._frame.pts
        self._mux(self._stream.encode(self._frame))

    def _mux(self, packets) -> None:
        for packet in packets:
            # x264 does not propagate VideoFrame.duration to its encoded packets.
            packet.duration = self._durations.pop(packet.pts)
            self._container.mux(packet)

    def close(self, end_frame: int) -> None:
        """Keep the terminal image visible for at least one control interval."""
        try:
            if self._frame is not None:
                self._encode(max(end_frame, self._frame.pts + 1))
            if self._stream.codec_context.is_open:
                self._mux(self._stream.encode())
        finally:
            self._container.close()


class EvaluationRecorder:
    """Write one episode without shared metadata or Client-side resampling."""

    def __init__(self) -> None:
        self._active = False
        self._info = {"status": "idle"}
        self._resources = ExitStack()
        self._videos = {}
        self._rows = []
        self._writer = None
        self._steps = 0
        self._first_frame = 0
        self._control_dt = 0.0
        self._episode_index = 0
        self._task_index = 0
        self._global_index_start = 0
        self._started_monotonic = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def status(self) -> dict:
        return {**self._info, "length": self._steps}

    def start(
        self,
        runtime,
        output_dir: str,
        episode_index: int,
        task_index: int,
        global_index_start: int,
        *,
        metadata: dict,
    ) -> dict:
        """Open distinct episode files assigned by the evaluation coordinator."""
        if self.active:
            raise ValueError("An evaluation recording is already active")
        root = Path(output_dir)
        if not root.is_absolute() or min(episode_index, task_index, global_index_start) < 0:
            raise ValueError("Recording requires an absolute output_dir and nonnegative indices")
        if not runtime.camera_names:
            raise ValueError("Evaluation recording requires enabled cameras")
        chunk = f"chunk-{episode_index // 1000:03d}"
        filename = f"episode_{episode_index:06d}"
        data_path = Path("data") / chunk / f"{filename}.parquet"
        video_paths = {
            f"observation.images.{name}": (
                Path("videos") / chunk / f"observation.images.{name}" / f"{filename}.mp4"
            ).as_posix()
            for name in runtime.camera_names
        }
        prefix = Path()
        attempt = 0
        while any((root / prefix / path).exists() for path in (data_path, *video_paths.values())):
            attempt += 1
            prefix = Path("attempts") / filename / f"recording_{attempt:04d}"
        data_path = prefix / data_path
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
        self._started_monotonic = time.monotonic()
        started_at_unix_s = time.time()
        initial_state = runtime.read_evaluation_state()
        analysis_metadata = {
            **metadata,
            "schema_version": 2,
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
            "initial_task_result": runtime.task.task_result(),
        }
        self._info = {
            "status": "recording",
            "episode_index": episode_index,
            "fps": 1.0 / self._control_dt,
            "video_frame_mode": "policy_observation_frames_and_terminal",
            "video_variable_frame_rate": True,
            "video_frame_indices": [],
            "control_dt": self._control_dt,
            "source_frame_id_start": self._first_frame,
            "observation_action_order": "observe_then_execute_action",
            "data_frame_mode": "all_control_steps",
            "data_schema_version": 2,
            "data_metadata_key": "eva.evaluation",
            "data_path": data_path.as_posix(),
            "video_paths": video_paths,
            "video_keys": list(video_paths),
            "terminal_state_qpos": initial_state["qpos"],
            "terminal_source_frame_id": runtime.frame_id,
        }
        schema = pa.schema([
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
        ], metadata={
            b"eva.evaluation": json.dumps(
                analysis_metadata, ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8"),
        })
        self._resources = ExitStack()
        with self._resources as resources:
            stream = resources.enter_context((root / data_path).open("xb"))
            self._writer = pq.ParquetWriter(stream, schema, compression="zstd")
            resources.callback(self._writer.close)
            for key, relative in video_paths.items():
                writer = ObservationVideo(root / relative, self._control_dt)
                resources.callback(lambda video=writer: video.close(self._steps))
                self._videos[key.removeprefix("observation.images.")] = writer
            self._resources = resources.pop_all()
        self._active = True
        return self.status

    def record_images(self, images: dict, source_frame_id: int) -> None:
        """Save a policy or terminal image at its physical control timestamp."""
        frame_index = source_frame_id - self._first_frame
        indices = self._info["video_frame_indices"]
        if indices and indices[-1] == frame_index:
            return
        if images.keys() != self._videos.keys():
            raise ValueError("Evaluation recording is missing a camera frame")
        for name, writer in self._videos.items():
            writer.append(images[name], frame_index)
        indices.append(frame_index)

    def record_step(
        self, runtime, state: np.ndarray, source_frame_id: int, task_result: dict,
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
        next_state = runtime.read_evaluation_state()
        self._rows.append({
            "observation.state": np.asarray(state, dtype=np.float32).tolist(),
            "action": next_state["applied_action"],
            "timestamp": self._steps * self._control_dt,
            "frame_index": self._steps,
            "episode_index": self._episode_index,
            "task_index": self._task_index,
            "index": self._global_index_start + self._steps,
            "source_frame_id": source_frame_id,
            "observation.image_frame_index": len(self._info["video_frame_indices"]) - 1,
            "next.source_frame_id": runtime.frame_id,
            "next.timestamp": (self._steps + 1) * self._control_dt,
            "next.sim_state_json": json.dumps(next_state, separators=(",", ":")),
            "next.task_result_json": json.dumps(task_result, separators=(",", ":")),
            "elapsed_wall_s": time.monotonic() - self._started_monotonic,
        })
        self._steps += 1
        # A reset may replace the runtime before the recorder is finalized.
        self._info.update(
            terminal_state_qpos=next_state["qpos"],
            terminal_source_frame_id=runtime.frame_id,
        )
        if len(self._rows) >= 128:
            self._flush()

    def _flush(self) -> None:
        if self._rows:
            self._writer.write_table(pa.Table.from_pylist(self._rows, schema=self._writer.schema))
            self._rows = []

    def finish(self, *, complete: bool) -> dict:
        """Close all encoders and Parquet before acknowledging a completed recording."""
        if not self.active:
            if complete and self._info["status"] != "saved":
                raise ValueError("No completed evaluation recording is available")
            return self.status
        self._active = False
        self._info["status"] = "failed"
        with self._resources:
            self._flush()
        self._info.update(
            status="saved" if complete else "cancelled",
            terminal_sim_time=self._steps * self._control_dt,
        )
        if complete and not self._info["video_frame_indices"]:
            self._info["status"] = "failed"
            raise ValueError("Evaluation recording contains no policy observation frames")
        return self.status


def create_evaluation_node(args, manager, control_server, task, render_profile):
    """Attach direct episode recording at the evaluation script entry point."""
    from eva_sim.core.control import SimulationState
    from eva_sim.core.node import SimulationNode

    class EvaluationNode(SimulationNode):
        """Record formal control steps without changing the shared runtime node."""

        def __init__(self) -> None:
            super().__init__(args, manager, control_server, task, render_profile)
            manifest = json.loads(Path(args.eval_manifest).read_text())
            self._output_dir = manifest["recording_output_dir"]
            self._cases = {
                (trial["task_item_index"], trial["layout_index"]): trial
                for trial in manifest["trials"]
            }
            self._recordings_path = (
                Path(args.eval_manifest).parent / "workers"
                / f"worker_{args.eval_worker_rank:03d}" / "recordings.jsonl"
            )
            self._eval_recorder = EvaluationRecorder()
            self._case = None
            self._trace = EvaluationTrace(self)

        def _finish_recording(self, *, complete: bool) -> None:
            self._trace.stage("finish_recording_enter", force=True)
            if complete:
                runtime = self.manager.env.runtime
                self._eval_recorder.record_images(runtime.refresh_render(), runtime.frame_id)
            recording = self._eval_recorder.finish(complete=complete)
            append_trial(self._recordings_path, {
                "episode_index": self._case["episode_index"], "recording": recording,
            })
            self._trace.stage("finish_recording_exit", force=True)

        def receive(self):
            """Close cancelled or timed-out recordings before accepting the next case."""
            routed, reset_applied = super().receive()
            self._trace.heartbeat()
            if self._eval_recorder.active and (reset_applied or not self.control.running):
                self._finish_recording(complete=self.control.state is SimulationState.COMPLETED)
            return routed, reset_applied

        def step(self) -> None:
            """Record every physical action without rendering for video capture."""
            if not self.control.running:
                super().step()
                return
            if self.args.pacing == "lockstep" and self.motion is None:
                return
            runtime = self.manager.env.runtime
            self._start_recording()
            delayed_action = self._pending_action is not None
            intervals = 1 + (self._pending_delay_steps if delayed_action else 0)
            if self.args.max_control_steps > 0:
                intervals = min(intervals, self.args.max_control_steps - self.step_count)
            action_applied = False
            for interval in range(intervals):
                if delayed_action and interval == self._pending_delay_steps:
                    self.manager.qpos_action = self._pending_action
                    action_applied = True
                capture_started = time.perf_counter()
                frame_id = runtime.frame_id
                self._trace.stage("read_state_enter")
                state = runtime.task.robot.runtime_to_external_qpos(runtime.read_qpos())
                self._trace.stage("read_state_exit")
                self.control.exclude_action_timeout_duration(time.perf_counter() - capture_started)
                self._trace.stage("physics_enter")
                self.observation = runtime.step(
                    self.manager.qpos_action, render_observation=False, evaluate_task=True,
                )
                self._trace.stage("physics_exit")
                write_started = time.perf_counter()
                self._trace.stage("record_step_enter")
                self._eval_recorder.record_step(
                    runtime, state, frame_id, self.observation.task_result,
                )
                self._trace.stage("record_step_exit")
                self.control.exclude_action_timeout_duration(time.perf_counter() - write_started)
                self.step_count += 1
                self.control.note_physics_step()
                terminal_reason = self.control.task_terminal_reason(
                    self.observation.success, self.control.evaluation_steps,
                    self.manager.max_episode_steps,
                )
                if terminal_reason is not None:
                    self.control.complete(terminal_reason)
                    self._trace.stage("terminal", force=True)
                    self.terminal_publish_pending = True
                    break
            if delayed_action and action_applied:
                self.applied_action_time = self._pending_action_time
            self._pending_action = None
            self._pending_action_time = None
            self._pending_delay_steps = 0
            if self.control.state is SimulationState.COMPLETED:
                self._finish_recording(complete=True)

        def _start_recording(self) -> None:
            if self._eval_recorder.active:
                return
            self._case = self._cases[(self.manager.task_item_index, self.manager.layout_index)]
            self._eval_recorder.start(
                self.manager.env.runtime, self._output_dir, self._case["episode_index"],
                self._case["task_index"], self._case["global_index_start"],
                metadata={
                    "trial": self._case,
                    "evaluation": {
                        "max_episode_steps": self.manager.max_episode_steps,
                        "pacing": self.args.pacing,
                    },
                    "sim_metadata": self.manager.env.runtime.metadata(
                        split=self._case["split"],
                        task_item_index=self._case["task_item_index"],
                        layout_index=self._case["layout_index"],
                    ),
                },
            )

        def render_observation(self, routed, reset_applied):
            """Record only frames rendered to answer a policy image request."""
            observation = super().render_observation(routed, reset_applied)
            if (
                self.control.running
                and routed.render_requested
                and not reset_applied
                and observation.images
            ):
                self._start_recording()
                self._eval_recorder.record_images(observation.images, observation.frame_id)
            return observation

        def close(self) -> None:
            try:
                if self._eval_recorder.active:
                    self._finish_recording(complete=False)
            finally:
                super().close()

    return EvaluationNode()
