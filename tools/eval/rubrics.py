"""Archive and replay inputs to evaluation Rubrics, and compare recorded outcomes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import stat
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache, partial
from hashlib import new
from io import BytesIO
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from subprocess import check_output
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import msgpack
import numpy as np

from bench.core.paths import REAL_TABLETOP_50, canonical_task_selector, official_suite_path
from tools.agent.core.settings import API

BENCH = Path("bench")
AUTHORED_RUBRICS = Path("authored/rubrics.py")
RUBRICS_ARCHIVE = "rubrics_source.zip"
SOURCES = (
    Path("bench/core"),
    Path("sim/world/env.py"),
    Path("sim/world/privileged.py"),
    Path("sim/world/scene_graph.py"),
    Path("sim/physics/simulation.py"),
    Path("sim/physics/contacts.py"),
    Path("sim/physics/usd.py"),
    Path("sim/objects/behaviors.py"),
    Path("sim/objects/obj.py"),
    Path("sim/objects/package.py"),
    Path("sim/objects/materials"),
    Path("sim/physics/solvers/rigid.py"),
    Path("sim/utils/__init__.py"),
    Path("sim/utils/geometry.py"),
)


UNKNOWN_CONFIG = "Unknown config"
UNKNOWN_MODEL = "Unknown model"
ATTEMPT_PATTERN = "attempts/episode_*/recording_*/attempt.json"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_PRICE_CACHE: tuple[tuple[tuple[str, int, int, int], ...], dict[str, dict[str, float]]] = ((), {})


RUBRIC_STREAM = "data/rubrics.frames"
RUBRIC_INPUT_SCHEMA = 2
RUBRIC_PARTICLE_FIELDS = frozenset(("state/particle_q", "state/particle_qd", "model/particle_flags"))
# RubricScene uses text keys for reads. Reserve a binary key for encoding metadata.
TENSOR_INPUTS = b"tensor_inputs"

# Scene topology and authored geometry are reconstructed by replay.open_scene.
# Live reads below come only from the archive on replay.
ENV_METHODS = frozenset(
    (
        "binding",
        "part",
        "link_body",
        "link_pose",
        "eef_pose",
        "eef_velocity",
        "fingers",
        "gripper",
        "bodies",
        "rigid_links",
        "rigid_labels",
        "root_body",
        "rigid_pose",
        "rigid_velocity",
        "root_pose",
        "lin_vel",
        "ang_vel",
        "joint_indices",
        "joint_state",
        "particle_positions",
        "particle_velocities",
        "bounds_local",
        "bounds_corners_world",
        "contact_force",
        "finger_contacts",
        "object_contact",
        "robot_base_pose",
        "body_masses",
        "attached_body_pose",
        "body_center_of_mass",
        "normal_contact_pairs",
        "normal_contact_history",
        "rigid_contact_arrays",
        "total_normal_contact_force",
        "rigid_contact_normal_loads",
        "object_joints",
        "cloth_positions",
    )
)
HOST_FIELDS = frozenset(("body_q", "body_qd", "joint_q", "joint_qd", "forces"))
PHYSICS_METHODS = frozenset(
    (
        "base_pose",
        "base_velocity",
        "body_q",
        "body_qd",
        "bodies",
        "cloth",
        "cloth_contact_force",
        "contact_force",
        "has_cloth",
        "fingers",
        "fixed_contact_pairs",
        "inactive_bodies",
        "joint",
        "liquid_activity",
        "normal_contact_force",
        "object_contact",
        "object_joints",
        "particles",
        "rigid_contact_rows",
        "rigid_shape_contact_rows",
        "rigid_links",
        "rigid_masses",
        "rigid_pose",
        "rigid_velocity",
    )
)
PHYSICS_STATIC = frozenset(
    (
        "base_body",
        "base_binding",
        "bindings",
        "body_com",
        "chassis_body",
        "chassis_to_rig",
        "_cloth_index",
        "cloth_contact",
        "cloths",
        "control_dt",
        "decimation",
        "free_components",
        "history_sensor",
        "joint_child",
        "objects",
        "particle_groups",
        "q_start",
        "qd_start",
        "rigid_labels",
        "robot_bodies",
        "shape_frames",
        "static_frames",
        "task",
    )
)
CONTACT_ARRAYS = (
    ("rigid_contact_count", "point_count"),
    ("rigid_contact_shape0", "point.shape0"),
    ("rigid_contact_shape1", "point.shape1"),
    ("rigid_contact_normal", "point.normal"),
    ("rigid_contact_point0", "point.local0"),
    ("rigid_contact_point1", "point.local1"),
)


@dataclass(frozen=True)
class RubricSource:
    """The bytes and Git tree IDs of the sources used by the worker."""

    files: tuple[tuple[Path, bytes, str], ...]
    tree: str
    verification_tree: str
    dirty: bool
    algorithm: str
    authored_blob: str | None = None
    authored_path: str | None = None

    @classmethod
    def read(cls, root):
        root = Path(root)
        algorithm = object_format(root)
        source_paths = tuple(str(path) for path in SOURCES)
        names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *source_paths)
        paths = sorted({Path(name.decode()) for name in names.split(b"\0")[:-1]})
        files = tuple(
            (path, (root / path).read_bytes(), "100755" if (root / path).stat().st_mode & 0o111 else "100644")
            for path in paths
            if "__pycache__" not in path.parts
            and path.suffix not in (".pyc", ".pyo")
            and (root / path).is_file()
        )
        blobs = tuple((path, mode, oid(algorithm, "blob", data)) for path, data, mode in files)
        committed = git(root, "ls-tree", "-rz", "HEAD", "--", *source_paths)
        head_blobs = set()
        for row in committed.split(b"\0")[:-1]:
            metadata, name = row.split(b"\t", 1)
            mode, kind, digest = metadata.split()
            if kind == b"blob":
                head_blobs.add((Path(name.decode()), mode.decode(), bytes.fromhex(digest.decode())))
        verification = tuple(
            (path.relative_to(BENCH), mode, digest)
            for path, mode, digest in blobs
            if path.is_relative_to(BENCH)
        )
        return cls(
            files,
            tree_oid(algorithm, blobs).hex(),
            tree_oid(algorithm, verification).hex(),
            set(blobs) != head_blobs,
            algorithm,
        )

    def with_authored(self, data, path=None):
        """Add the task's fixed Rubric input to the repository source archive."""
        if data is None:
            return self
        if self.authored_blob is not None:
            raise ValueError("Rubric source already contains a task script")
        return replace(
            self,
            files=(*self.files, (AUTHORED_RUBRICS, data, "100644")),
            authored_blob=oid(self.algorithm, "blob", data).hex(),
            authored_path=str(path) if path is not None else None,
        )

    def matches(self, version):
        """Compare the complete identities of shared code and the task script, including legacy records."""
        return self.tree == version.get("tree") and self.authored_blob == version.get("authored_blob")

    @property
    def authored(self):
        return next((data for path, data, _ in self.files if path == AUTHORED_RUBRICS), None)

    def version(self, snapshot=None):
        version = dict(
            tree=self.tree, verification_tree=self.verification_tree, dirty=self.dirty, snapshot=snapshot
        )
        if self.authored_blob is not None:
            version["authored_blob"] = self.authored_blob
        if self.authored_path is not None:
            version["authored_path"] = self.authored_path
        version["id"] = rubric_version_id(version)
        return version

    def archive_bytes(self):
        """Serialize the exact files used for scoring, including the task script."""
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            for name, data, mode in self.files:
                entry = ZipInfo(name.as_posix())
                entry.external_attr = int(mode, 8) << 16
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
        return buffer.getvalue()

    def archive(self, attempt):
        snapshot = None
        if self.authored_blob is not None or self.dirty or attempt.header["repository"]["dirty"]:
            snapshot = RUBRICS_ARCHIVE
            with (attempt.path / snapshot).open("xb") as stream:
                stream.write(self.archive_bytes())
        return self.version(snapshot)


@dataclass(frozen=True)
class Attempt:
    path: Path
    record: dict
    reward_valid: bool | None
    error_type: str | None

    @classmethod
    def read(cls, path: Path) -> Attempt:
        record = json.loads(path.read_text())
        return cls(path, record, record.get("reward_valid"), record.get("error_type"))

    @property
    def score(self) -> float | None:
        return (self.record.get("final_term_result") or {}).get("score")

    @property
    def success(self) -> bool:
        if not self.reward_valid:
            return False
        result = self.record.get("final_term_result") or {}
        if "success" in result:
            return result["success"] is True
        if "outcome" in result:
            return result["outcome"] == "success"
        # Legacy records may contain only the node credits and norm traces.
        checks = result.get("checks", ())
        return (
            bool(checks)
            and all(check["credit"] == 1 for check in checks)
            and not any(norm.get("violated_step") is not None for norm in result.get("norms", ()))
        )

    @property
    def duration_s(self) -> float | None:
        end = self.record.get("ended_at_unix_s")
        start = self.record.get("started_at_unix_s")
        return end - start if end is not None and start is not None else None

    def usage(self) -> tuple[float | None, int | None]:
        path = self.path.parent / "agent/usage.json"
        if not path.is_file():
            return None, None
        data = json.loads(path.read_text())
        return usage_cost(data), sum(data["tokens"].values())


@dataclass(frozen=True)
class TaskStats:
    config: str
    model: str
    task: str
    average_score: float | None
    success_rate: float | None
    successes: int
    valid: int
    invalid: int
    cost_usd: float | None
    tokens: float | None
    duration_s: float | None


@dataclass
class ModelStats:
    config: str
    model: str
    average_score: float | None
    success_rate: float | None
    score_ci: tuple[float, float] | None
    success_ci: tuple[float, float] | None
    pass_at_k: dict[int, float]
    average_cost_usd: float | None
    valid: int
    invalid: int
    pareto: bool = False


@dataclass(frozen=True)
class Comparison:
    rows: list[TaskStats]
    summaries: list[ModelStats]


class MissingRubricInput(ValueError):
    """The archive has no value for a read made by the current verifier."""


class ArrayRead:
    """An array whose NumPy read is scoped to the current score sample."""

    def __init__(self, read, name, source, span=None):
        self.read = read
        self.name = name
        self.source = source
        self.span = span

    def __getitem__(self, span):
        return ArrayRead(self.read, self.name, self.source, span)

    def __len__(self):
        # Lengths describe the scene's array layout, including authored particle spans.
        array = self.source()
        return len(array if self.span is None else array[self.span])

    def numpy(self):
        def fetch():
            array = self.source()
            sliced = array if span is None else array[span]
            return sliced if isinstance(sliced, np.ndarray) else sliced.numpy()

        span = self.span
        return self.read(self.name, span, fetch)


class ArrayFields:
    """Expose the supported Warp arrays of a state, model, or sensor."""

    def __init__(self, read, prefix, source, names, live_sources=None):
        self.read = read
        self.prefix = prefix
        self.source = source
        self.names = names
        self.live_sources = live_sources or {}

    def __getattr__(self, name):
        if name in self.names:
            source = self.live_sources.get(name) or (lambda: getattr(self.source(), name))
            return ArrayRead(self.read, f"{self.prefix}/{name}", source)
        raise MissingRubricInput(f"Unsupported Rubric input {self.prefix}/{name}")


class RubricPhysics:
    """Use the normal Physics queries with the archived array inputs."""

    playback_forces = None
    playback_cloth_forces = None
    _cpu_substep_live = False

    def __init__(self, scene):
        self.scene = scene
        self.source = scene.env.physics
        read = scene.read_array
        physics = self.source
        self._fixed_contact_cache = None
        self.state_0 = ArrayFields(
            read,
            "state",
            lambda: physics.state_0,
            (*HOST_FIELDS - {"forces"}, "particle_q", "particle_qd"),
            live_sources={
                "body_q": lambda: (
                    physics.substep_body_q() if physics._cpu_substep_live else physics.state_0.body_q
                ),
                "body_qd": lambda: (
                    physics.substep_body_qd() if physics._cpu_substep_live else physics.state_0.body_qd
                ),
                "joint_q": lambda: (
                    physics.substep_joint_q() if physics._cpu_substep_live else physics.state_0.joint_q
                ),
                "joint_qd": lambda: (
                    physics.substep_joint_qd() if physics._cpu_substep_live else physics.state_0.joint_qd
                ),
            },
        )
        self.contact_sensor = ArrayFields(
            read,
            "contact_sensor",
            lambda: physics.contact_sensor,
            ("force_matrix_friction", "total_force", "total_force_friction"),
        )
        for name in ("contact_history", "history_cursor"):
            setattr(self, name, ArrayRead(read, f"physics/{name}", partial(getattr, physics, name)))

    @property
    def model(self):
        # Only particle flags can change at runtime among the model fields used by scoring.
        return RubricModel(self.scene)

    @property
    def frame(self):
        control, phase, _ = self.scene.sample
        return control - 1 if phase == "substep" else control

    def substep_body_q(self):
        return self.state_0.body_q.numpy()

    def substep_body_qd(self):
        return self.state_0.body_qd.numpy()

    def substep_joint_q(self):
        return self.scene.read(
            "physics/substep_joint_q", lambda: _isolated_numpy(self.source.substep_joint_q())
        )

    def substep_joint_qd(self):
        return self.scene.read(
            "physics/substep_joint_qd", lambda: _isolated_numpy(self.source.substep_joint_qd())
        )

    @property
    def rigid_observables(self):
        from tools.eval.record.recording import rigid_contact_arrays  # noqa: PLC0415

        def capture():
            arrays = dict(rigid_contact_arrays(self.source))
            count = _isolated_numpy(arrays["point_count"])
            count.setflags(write=False)
            n = int(count[0])
            captured = {"point_count": count}
            for name, array in arrays.items():
                if name != "point_count":
                    item = _isolated_numpy(array[:n])
                    item.setflags(write=False)
                    captured[name] = item
            return captured

        # capture() owns one isolated read-only host copy per array; shallow-copy only the container.
        values = self.scene.read("contacts/points", capture, snapshot=dict)
        for item in values.values():
            if isinstance(item, np.ndarray) and item.flags.writeable:
                item.setflags(write=False)
        return SimpleNamespace(
            contacts=SimpleNamespace(
                **{
                    field: SimpleNamespace(numpy=partial(values.__getitem__, key))
                    for field, key in CONTACT_ARRAYS
                }
            ),
            contact_f=SimpleNamespace(numpy=partial(values.__getitem__, "point.force")),
        )

    def active_attachment_pairs(self):
        return self.scene.read("physics/active_attachment_pairs", self.source.active_attachment_pairs)

    def joint_target(self, subject, joint):
        return self.scene.read(
            f"physics/joint_target/{subject}/{joint}", lambda: self.source.joint_target(subject, joint)
        )

    def inactive_components(self):
        if not self.source.cut_solvers:
            return frozenset()
        names = self.scene.read(
            "physics/inactive_components", lambda: tuple(sorted(self.source.inactive_components()))
        )
        return frozenset(names)

    def contact_forces(self):
        return self.scene.read("contacts/forces", self.source.contact_forces)

    def fluid_collider_reactions(self):
        return self.scene.read("fluid/collider_reactions", self.source.fluid_collider_reactions)

    def cloth_contact_forces(self):
        return self.scene.read("contacts/cloth_forces", self.source.cloth_contact_forces)

    def _contact_force_buffer(self):
        available = self.scene.read(
            "contacts/available",
            lambda: (
                self.source._contact_force_buffer() is not None
                or (self.source.playback_forces is not None and self.source.contact_sensor is not None)
            ),
        )
        return available or None

    def __getattr__(self, name):
        if name in PHYSICS_STATIC:
            return getattr(self.source, name)
        if name in PHYSICS_METHODS:
            from sim.physics.simulation import Physics  # noqa: PLC0415

            return getattr(Physics, name).__get__(self, type(self))
        if name == "_relation_scene":
            # The relation cache belongs to the view so it uses recorded poses and contacts.
            raise AttributeError(name)
        raise MissingRubricInput(f"Unsupported Rubric input physics/{name} at {self.scene.sample}")


class RubricModel:
    """Route runtime particle flags separately from immutable model topology."""

    def __init__(self, scene):
        self.scene = scene
        self.source = scene.env.physics.model
        self.particle_flags = ArrayRead(
            scene.read_array, "model/particle_flags", lambda: self.source.particle_flags
        )

    @property
    def mujoco(self):
        """Expose compiled weld topology and read its enable flags from the score sample."""
        model = self.source.mujoco
        enabled = (
            None
            if model.equality_constraint_enabled is None
            else ArrayRead(
                self.scene.read_array,
                "model/mujoco/equality_constraint_enabled",
                lambda: model.equality_constraint_enabled,
            )
        )
        return SimpleNamespace(
            equality_constraint_enabled=enabled,
            equality_constraint_type=model.equality_constraint_type,
            equality_constraint_body1=model.equality_constraint_body1,
            equality_constraint_body2=model.equality_constraint_body2,
        )

    def __getattr__(self, name):
        if name in (
            "body_count",
            "body_flags",
            "body_label",
            "body_mass",
            "device",
            "gravity",
            "joint_articulation",
            "joint_child",
            "joint_enabled",
            "joint_label",
            "joint_limit_lower",
            "joint_limit_upper",
            "joint_mimic_joint",
            "joint_parent",
            "joint_q_start",
            "joint_qd_start",
            "joint_type",
            "particle_contact_material_id",
            "particle_contact_material_properties",
            "particle_radius",
            "shape_body",
            "shape_collision_aabb_lower",
            "shape_collision_aabb_upper",
            "shape_flags",
            "shape_label",
            "shape_scale",
            "shape_source",
            "shape_transform",
            "shape_type",
        ):
            return getattr(self.source, name)
        raise MissingRubricInput(f"Unsupported Rubric input model/{name}")


class RubricBehavior:
    """Capture each mechanism field when a scoring predicate reads it."""

    def __init__(self, scene, behavior):
        self.scene = scene
        self.source = behavior

    def privileged_state(self):
        return self.scene.read(f"behavior/{self.source.obj.name}/published", self.source.privileged_state)

    def named_states(self, physics):
        return self.scene.read(
            f"behavior/{self.source.obj.name}/named",
            lambda: self.source.named_states(physics.source),
        )

    def __getattr__(self, name):
        return self.scene.read(
            f"behavior/{self.source.obj.name}/{name}",
            lambda: getattr(self.source, name),
            snapshot=deepcopy,
        )


class RubricScene:
    """Supply the same scene query methods to live and offline scoring."""

    def __init__(self, env, *, recording):
        self.env = env
        self.recording = recording
        self.task = env.task
        self.labels = env.labels
        self.physics = RubricPhysics(self)
        self.samples = []
        self.capture_s = 0.0
        self.published = None
        self.host_values = {}

    def begin(self, control, phase, substep, values=None, *, particle_frame=False):
        self.sample = control, phase, substep
        self.particle_frame = particle_frame
        self.refreshes = 0
        if phase in ("reset", "update"):
            self.publish((control, "boundary", 0))
        self.values = {} if values is None else decode_rubric_reads(values, self.env.device)
        self.live_values = {}
        self.physics._fixed_contact_cache = None
        if self.recording:
            self.samples.append((phase, substep, self.values))
        return self

    def publish(self, origin):
        if self.published != origin:
            self.published = origin
            self.host_values.clear()

    def refresh(self, *, recording=False):
        if self.recording:
            self.env.refresh(recording=recording)
        self.refreshes += 1
        self.physics._fixed_contact_cache = None
        self.publish(self.sample if self.refreshes == 1 else (*self.sample, self.refreshes))

    def behavior(self, name):
        return RubricBehavior(self, self.env.behavior(name))

    def read(self, key, source, *, snapshot=None):
        if self.recording:
            try:
                return self.live_values[key]
            except KeyError:
                started = perf_counter()
                value = source()
                self.live_values[key] = value
                if self.particle_frame and particle_field(key):
                    # The control frame already carries the full array, in original particle order.
                    self.values[key] = None
                else:
                    self.values[key] = _snapshot_value(snapshot(value) if snapshot else value)
                self.capture_s += perf_counter() - started
                return value
        try:
            return self.values[key]
        except KeyError:
            raise MissingRubricInput(f"Missing Rubric input {key!r} at {self.sample}") from None

    def read_array(self, name, span, source):
        """Read a complete array or a view of the same array at this sample."""
        if span is None:
            return self.read(name, source)
        if not self.recording and name in self.values:
            return self.values[name][span]
        return self.read(f"{name}/{span.start}:{span.stop}:{span.step}", source)

    def host(self, name):
        key = f"host/{self.published}/{name}"
        value = self.read(key, lambda: getattr(self.env, name))
        if self.recording:
            return value
        return self.host_values.setdefault(name, value)

    def __getattr__(self, name):
        if name in HOST_FIELDS:
            return self.host(name)
        if name in ENV_METHODS:
            from sim import Env  # noqa: PLC0415 Resolve native scene methods on demand.

            method = getattr(Env, name)
            return method.__get__(self, type(self))
        if name in (
            "_normal_contact_cache",
            "_normal_contact_history_cache",
            "_rigid_contact_pose",
            "_rigid_contact_arrays",
        ):
            return getattr(self.env, name, None) if self.recording else None
        raise MissingRubricInput(f"Unsupported Rubric input env/{name} at {self.sample}")

    def __setattr__(self, name, value):
        if (
            name
            in (
                "_normal_contact_cache",
                "_normal_contact_history_cache",
                "_rigid_contact_pose",
                "_rigid_contact_arrays",
            )
            and self.recording
        ):
            setattr(self.env, name, value)
        else:
            super().__setattr__(name, value)


class RubricStream:
    """Write a compressed Rubric input record for each complete control frame."""

    def __init__(self, attempt):
        from tools.eval.record.recording_data import ParticleCodec  # noqa: PLC0415

        self.attempt = attempt
        self.scene = None
        self.particles = ParticleCodec()
        self.enqueue_s = self.compression_s = self.write_s = self.step_s = 0.0
        self.max_step_s = 0.0
        self.writer = self.output = None

    def sample(self, env, phase, substep=0):
        from tools.eval.record.recording import records_particle_frame  # noqa: PLC0415

        substep_sample = phase == "substep"
        step = env.physics.frame + substep_sample
        if self.scene is None:
            self.scene = RubricScene(env, recording=True)
        if step == 0 and self.scene.samples:
            phase = f"initial_{phase}"
        particle_frame = not substep_sample and records_particle_frame(
            env.physics, self.attempt.settings, step
        )
        return self.scene.begin(step, phase, substep, particle_frame=particle_frame)

    def score_call(self, method, episode, args):
        return method(self.scene, episode, *args)

    def start(self, writer, initial_result, term):
        self.writer = writer
        self.output = (self.attempt.path / RUBRIC_STREAM).open("xb")
        self.attempt.header["rubric_inputs"] = dict(
            schema=RUBRIC_INPUT_SCHEMA,
            path=RUBRIC_STREAM,
            substeps=self.scene.physics.decimation if term.physics_substep is not None else 0,
        )
        self.commit(0, initial_result)

    def commit(self, frame, initial_result=None):
        started = perf_counter()
        samples, self.scene.samples = self.scene.samples, []
        self.writer.submit(self.append, frame, samples, initial_result)
        self.enqueue_s += perf_counter() - started

    def append(self, frame, samples, initial_result):
        import pyarrow as pa  # noqa: PLC0415 Load only while writing compressed frames.

        from tools.eval.record.recording_data import (  # noqa: PLC0415 Load the frame wire format.
            RECORD,
            pack_state,
        )

        started = perf_counter()
        self.particles.begin(frame)
        raw = pack_state(
            dict(
                samples=[
                    (phase, substep, encode_rubric_reads(values, self.particles))
                    for phase, substep, values in samples
                ],
                initial_result=initial_result,
            )
        )
        data = pa.compress(raw, codec="zstd")
        compressed = perf_counter()
        self.output.write(RECORD.pack(frame, len(data), len(raw)))
        self.output.write(data)
        self.compression_s += compressed - started
        self.write_s += perf_counter() - compressed

    def close(self):
        self.output.flush()
        os.fdatasync(self.output.fileno())
        self.output.close()
        path = self.attempt.path / RUBRIC_STREAM
        self.attempt.header["rubric_io"] = dict(
            bytes=path.stat().st_size,
            read_s=self.scene.capture_s,
            queue_s=self.enqueue_s,
            compression_s=self.compression_s,
            write_s=self.write_s,
            control_step_s=self.step_s,
            max_control_step_s=self.max_step_s,
        )


def rubric_version_id(version):
    """Identify the scoring sources and any subsequent review of the recorded verdict."""
    source = f"{(version.get('authored_blob') or '?')[:12]}@{(version.get('tree') or '?')[:12]}"
    review = version.get("review_version")
    return f"{source}+{review}" if review else source


def archived_rubrics(attempt_path, expected_blob=None):
    try:
        with ZipFile(attempt_path / RUBRICS_ARCHIVE) as archive:
            data = archive.read(AUTHORED_RUBRICS.as_posix())
    except (BadZipFile, KeyError) as exc:
        raise MissingRubricInput(f"Invalid {RUBRICS_ARCHIVE} in {attempt_path}") from exc
    if expected_blob and script_blob(data) != expected_blob:
        raise MissingRubricInput(f"Archived task script differs from authored_blob in {attempt_path}")
    return data


def git(root, *args):
    return check_output(("git", "-C", str(root), *args))


@cache
def object_format(root):
    return git(root, "rev-parse", "--show-object-format").strip().decode()


def script_blob(data):
    return oid(object_format(Path(__file__).resolve().parents[2]), "blob", data).hex()


def oid(algorithm, kind, data):
    digest = new(algorithm)
    digest.update(f"{kind} {len(data)}\0".encode())
    digest.update(data)
    return digest.digest()


def tree_oid(algorithm, blobs):
    nested = {}
    entries = []
    for path, mode, digest in blobs:
        if len(path.parts) == 1:
            entries.append((path.name.encode(), mode.encode(), digest))
        else:
            nested.setdefault(path.parts[0], []).append((Path(*path.parts[1:]), mode, digest))
    for name, children in nested.items():
        entries.append((name.encode(), b"40000", tree_oid(algorithm, children)))
    entries.sort(key=lambda entry: entry[0] + (b"/" if entry[1] == b"40000" else b""))
    return oid(
        algorithm, "tree", b"".join(mode + b" " + name + b"\0" + digest for name, mode, digest in entries)
    )


def _read_task_map(path: Path) -> dict[tuple[str, str], str]:
    """Index both generations of IDs within each official suite, never by trial position."""
    aliases = {}
    positions = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"collection", "index", "old_id", "new_id"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected collection,index,old_id,new_id columns")
        for row in rows:
            suite = canonical_task_selector(row["collection"] or "")
            old, new_id = row["old_id"], row["new_id"]
            position = suite, int(row["index"] or "-1")
            if (
                suite not in {"basic_skills_60", REAL_TABLETOP_50}
                or position[1] < 0
                or position in positions
                or not old
                or not new_id
                or (suite, old) in aliases
                or (suite, new_id) in aliases
            ):
                raise ValueError(f"{path}:{rows.line_num}: invalid or ambiguous task mapping")
            positions.add(position)
            aliases[suite, old] = aliases[suite, new_id] = new_id
    return aliases


def _report_task(trial: dict, sim_root: str | None, aliases: dict[tuple[str, str], str]) -> tuple[str, str]:
    selector, split, task = trial["task"], trial["split"], trial["task_item_id"]
    original = config_id(selector, split), task
    if not aliases or split != "eval":
        return original
    path = Path(canonical_task_selector(selector))
    # Keep an unrelated config with the same basename and current ID out of the suite.
    if aliases.get((original[0].removeprefix("eval/"), task)) == task:
        original = f"{split}/{selector}", task
    if path.is_absolute():
        path = official_suite_path(selector, sim_root) or official_suite_path(
            str(path / "task.toml"), sim_root
        )
        if path is None:
            return original
    elif path.parts[:2] == ("bench", "suites"):
        path = path.relative_to("bench/suites")
    if len(path.parts) == 3 and path.name == "task.toml":
        path = path.parent
    if len(path.parts) not in (1, 2):
        return original
    suite = path.parts[0]
    mapped = aliases.get((suite, task))
    if not mapped or (len(path.parts) == 2 and aliases.get((suite, path.name)) != mapped):
        return original
    return f"{split}/{suite}", mapped


def compare_runs(roots: Iterable[Path], *, task_map: Path | None = None) -> Comparison:
    """Merge attempts by benchmark, model and task, then summarize tasks with equal weight."""
    aliases = _read_task_map(task_map) if task_map is not None else {}
    attempts = defaultdict(list)
    for root in sorted({path.resolve(strict=True) for path in roots}):
        manifest = json.loads((root / "run.json").read_text())
        model = run_model(manifest)
        for path in sorted(root.glob(ATTEMPT_PATTERN)):
            attempt = Attempt.read(path)
            if attempt.record["ended_at_unix_s"] is None:
                continue
            trial = attempt.record["trial"]
            config, task = _report_task(trial, manifest.get("sim_root"), aliases)
            key = config, model, task
            attempts[key].append(attempt)
    rows = []
    tasks = defaultdict(list)
    for (config, model, task), records in sorted(attempts.items()):
        valid = [attempt for attempt in records if attempt.reward_valid]
        successes = sum(attempt.success for attempt in valid)
        costs, tokens = zip(*(attempt.usage() for attempt in valid), strict=True) if valid else ((), ())
        row = TaskStats(
            config,
            model,
            task,
            mean(attempt.score for attempt in valid) if valid else None,
            successes / len(valid) if valid else None,
            successes,
            len(valid),
            sum(attempt.reward_valid is False for attempt in records),
            _complete_mean(costs),
            _complete_mean(tokens),
            mean(attempt.duration_s for attempt in valid) if valid else None,
        )
        rows.append(row)
        tasks[config, model].append(row)
    summaries = [_model_stats(config, model, group) for (config, model), group in tasks.items()]
    priced = [summary for summary in summaries if summary.average_cost_usd is not None]
    for point in priced:
        point.pareto = not any(
            other.config == point.config
            and other.average_cost_usd <= point.average_cost_usd
            and other.average_score >= point.average_score
            and (other.average_cost_usd < point.average_cost_usd or other.average_score > point.average_score)
            for other in priced
        )
    return Comparison(rows, summaries)


def config_id(value: str, split: str) -> str:
    # A run keeps its original config path as provenance. Group runs by the YAML name.
    path = Path(value)
    name = path.stem if path.suffix in {".yaml", ".yml"} else path.name
    return f"{split}/{name or UNKNOWN_CONFIG}"


def run_model(manifest: dict) -> str:
    return (manifest.get("agent") or {}).get("model") or manifest["model"] or UNKNOWN_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-map", type=Path, metavar="PATH", help="CSV mapping historical task IDs to current report IDs"
    )
    parser.add_argument("runs", type=Path, nargs="+", metavar="RUN", help="evaluation run directories")
    parser.add_argument(
        "--versions", action="store_true", help="list recorded and recomputed scoring versions"
    )
    args = parser.parse_args()
    if args.versions:
        print("Task\tRecorded version\tArchived script\tRegrades\tRecord")
        for root in args.runs:
            header = root / "attempt.json"
            paths = [header] if header.is_file() else sorted(root.glob(ATTEMPT_PATTERN))
            if not paths:
                parser.error(f"No evaluation records in {root}")
            for path in paths:
                _print_version(path)
        return
    comparison = compare_runs(args.runs, task_map=args.task_map)
    print(
        "Config\tModel\tTask\tMean score\tSuccess rate\tValid\tInvalid\t"
        "USD/episode\tTokens/episode\tSeconds/episode"
    )
    for row in comparison.rows:
        print(
            row.config,
            row.model,
            row.task,
            _number(row.average_score),
            _number(row.success_rate, ".1%"),
            row.valid,
            row.invalid,
            _number(row.cost_usd, ".6f"),
            _number(row.tokens, ".1f"),
            _number(row.duration_s, ".2f"),
            sep="\t",
        )
    print(
        "\nConfig\tModel\tMean score [95% CI]\tSuccess rate [95% CI]\t"
        "Valid\tInvalid\tUSD/task\tpass@k\tPareto frontier"
    )
    for summary in comparison.summaries:
        print(
            summary.config,
            summary.model,
            _number(summary.average_score, interval=summary.score_ci),
            _number(summary.success_rate, ".1%", summary.success_ci),
            summary.valid,
            summary.invalid,
            _number(summary.average_cost_usd, ".6f"),
            " ".join(f"pass@{k}={value:.1%}" for k, value in summary.pass_at_k.items()) or "—",
            "Yes" if summary.pareto else "No" if summary.average_cost_usd is not None else "—",
            sep="\t",
        )


def _print_version(path):
    header = json.loads(path.read_bytes())
    version = header.get("rubrics_version") or {}
    script = "missing"
    try:
        data = archived_rubrics(path.parent)
    except (OSError, MissingRubricInput):
        pass
    else:
        actual = script_blob(data)
        script = actual[:12]
        if version.get("authored_blob") != actual:
            script += " (differs from record)" if version.get("authored_blob") else " (unrecorded)"
    revisions = []
    latest = path.parent / "regrade.json"
    for regrade in (latest, *sorted(path.parent.glob("regrades/*/regrade.json"))):
        if regrade.is_file():
            record = json.loads(regrade.read_bytes())
            revisions.append(rubric_version_id(record.get("rubrics_version") or record))
    print(
        header["trial"]["task_item_id"],
        rubric_version_id(version),
        script,
        ",".join(dict.fromkeys(revisions)) or "—",
        path,
        sep="\t",
    )


def _model_stats(config: str, model: str, rows: list[TaskStats]) -> ModelStats:
    valid = [row for row in rows if row.valid]
    pass_at_k = {}
    min_samples = min(row.valid for row in rows)
    k = 1
    while k <= min_samples:
        pass_at_k[k] = mean(1 - comb(row.valid - row.successes, k) / comb(row.valid, k) for row in valid)
        k *= 2
    score_ci, success_ci = _bootstrap(valid) if valid else (None, None)
    return ModelStats(
        config,
        model,
        mean(row.average_score for row in valid) if valid else None,
        mean(row.success_rate for row in valid) if valid else None,
        score_ci,
        success_ci,
        pass_at_k,
        _complete_mean(tuple(row.cost_usd for row in valid)),
        sum(row.valid for row in rows),
        sum(row.invalid for row in rows),
    )


def _bootstrap(rows: list[TaskStats]) -> tuple[tuple[float, float], tuple[float, float]]:
    random = Random(BOOTSTRAP_SEED)
    scores, rates = [], []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = random.choices(rows, k=len(rows))
        scores.append(mean(row.average_score for row in draw))
        rates.append(mean(row.success_rate for row in draw))
    score_bounds = quantiles(scores, n=40, method="inclusive")
    rate_bounds = quantiles(rates, n=40, method="inclusive")
    return (score_bounds[0], score_bounds[-1]), (rate_bounds[0], rate_bounds[-1])


def _complete_mean(values: tuple) -> float | None:
    return mean(values) if values and None not in values else None


def _number(value: float | None, spec: str = ".3f", interval: tuple[float, float] | None = None) -> str:
    if value is None:
        return "—"
    bounds = f" [{interval[0]:{spec}}, {interval[1]:{spec}}]" if interval else ""
    return f"{value:{spec}}{bounds}"


def price_signature() -> tuple[tuple[str, int, int, int], ...]:
    """Return a cache signature for the local model pricing configuration files."""
    return _configured_prices()[0]


def usage_cost(data: dict) -> float | None:
    """Return recorded USD cost, or compute it from token counts using configured model prices."""
    recorded = data.get("cost")
    if recorded is not None:
        return recorded
    _, prices_by_model = _configured_prices()
    if not prices_by_model:
        return None
    by_model = data.get("usage_by_model")
    if isinstance(by_model, dict) and by_model:
        total = 0.0
        priced_any = False
        for model, entry in by_model.items():
            entry_cost = entry.get("cost")
            if entry_cost is not None:
                total += entry_cost
                priced_any = True
                continue
            tokens = entry.get("tokens") or {}
            if not any(tokens.get(key, 0) for key in TOKEN_FIELDS):
                continue
            computed = _token_cost(prices_by_model.get(model), tokens)
            if computed is None:
                return None
            total += computed
            priced_any = True
        if priced_any:
            return total
        model = data.get("model") or data.get("provider")
        return 0.0 if data.get("requests") == 0 and model in prices_by_model else None
    model = data.get("model") or data.get("provider")
    tokens = data.get("tokens") or {}
    prices = prices_by_model.get(model) if model else None
    if not any(tokens.get(key, 0) for key in TOKEN_FIELDS):
        return 0.0 if data.get("requests") == 0 and prices else None
    return _token_cost(prices, tokens)


def particle_field(key):
    """Return the replay field corresponding to a scoring array key."""
    source, _, read = key.partition("/")
    field = read.partition("/")[0]
    if f"{source}/{field}" in RUBRIC_PARTICLE_FIELDS:
        return field


@dataclass(frozen=True)
class _TensorSnapshot:
    """CPU-resident snapshot of a captured Torch tensor with its original device kind."""

    tensor: object
    on_accelerator: bool


def encode_rubric_reads(values, particles):
    """Encode Rubric inputs and store tensor descriptors alongside their NumPy values."""
    import torch  # noqa: PLC0415 Preserve tensors in recorded callback inputs.

    tensors = []
    encoded = {
        key: particles.encode(key, value)
        if value is not None
        and not isinstance(value, (torch.Tensor, _TensorSnapshot))
        and particle_field(key)
        else _encode_sample(value, tensors, (key,), torch)
        for key, value in values.items()
    }
    if tensors:
        encoded[TENSOR_INPUTS] = tensors
    return encoded


def decode_rubric_reads(values, device):
    """Restore tensors on CPU or on the replay device for inputs captured on an accelerator."""
    metadata = values.get(TENSOR_INPUTS)
    if metadata is None:
        return values
    tensors = {tuple(path): (on_accelerator, dtype, shape) for path, on_accelerator, dtype, shape in metadata}
    return {
        key: _decode_sample(value, tensors, (key,), device)
        for key, value in values.items()
        if key != TENSOR_INPUTS
    }


def _isolated_numpy(array):
    """Return a single host copy detached from live CPU Warp or NumPy buffers."""
    if isinstance(array, np.ndarray):
        return array.copy()
    values = array.numpy()
    if getattr(getattr(array, "device", None), "is_cpu", True):
        return values.copy()
    return values


def _snapshot_value(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if type(value).__module__.startswith("torch") and hasattr(value, "detach") and hasattr(value, "device"):
        if value.is_quantized or str(value.layout) != "torch.strided":
            raise TypeError(f"cannot encode Rubric tensor with layout {value.layout} and dtype {value.dtype}")
        on_accelerator = value.device.type != "cpu"
        tensor = value.detach().cpu().resolve_conj().resolve_neg().clone()
        return _TensorSnapshot(tensor, on_accelerator)
    if isinstance(value, dict):
        return {key: _snapshot_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot_value(item) for item in value]
    if isinstance(value, tuple):
        items = (_snapshot_value(item) for item in value)
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    return value


def _encode_sample(value, tensors, path, torch):
    from tools.eval.record.recording_data import CONTAINER, pack_state  # noqa: PLC0415 Encode nested values.

    if isinstance(value, (torch.Tensor, _TensorSnapshot)):
        if isinstance(value, _TensorSnapshot):
            tensor, on_accelerator = value.tensor, value.on_accelerator
        else:
            if value.layout != torch.strided or value.is_quantized:
                raise TypeError(
                    f"cannot encode Rubric tensor with layout {value.layout} and dtype {value.dtype}"
                )
            tensor = value.detach().cpu().resolve_conj().resolve_neg()
            on_accelerator = value.device.type != "cpu"
        dtype = None
        try:
            array = tensor.numpy()
        except TypeError:
            # NumPy has no native dtype for types such as bfloat16. Store their bits losslessly.
            dtype = str(tensor.dtype).removeprefix("torch.")
            array = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
        tensors.append((path, on_accelerator, dtype, tensor.shape))
        return array
    if isinstance(value, np.generic):
        return msgpack.ExtType(CONTAINER, pack_state(("scalar", [np.asarray(value)])))
    if isinstance(value, tuple):
        items = [_encode_sample(item, tensors, (*path, index), torch) for index, item in enumerate(value)]
        return msgpack.ExtType(CONTAINER, pack_state(("tuple", items)))
    if isinstance(value, list):
        return [_encode_sample(item, tensors, (*path, index), torch) for index, item in enumerate(value)]
    if isinstance(value, dict):
        return {key: _encode_sample(item, tensors, (*path, key), torch) for key, item in value.items()}
    return value


def _decode_sample(value, tensors, path, device):
    if path in tensors:
        import torch  # noqa: PLC0415 Restore tensors only when present.

        on_accelerator, dtype, shape = tensors[path]
        tensor = torch.from_numpy(value.copy())
        if dtype is not None:
            dtype = getattr(torch, dtype)
            tensor = tensor.view(dtype) if tensor.numel() else torch.empty(0, dtype=dtype)
            tensor = tensor.reshape(shape)
        return tensor.to(device) if on_accelerator else tensor
    if isinstance(value, tuple):
        return tuple(
            _decode_sample(item, tensors, (*path, index), device) for index, item in enumerate(value)
        )
    if isinstance(value, list):
        return [_decode_sample(item, tensors, (*path, index), device) for index, item in enumerate(value)]
    if isinstance(value, dict):
        return {key: _decode_sample(item, tensors, (*path, key), device) for key, item in value.items()}
    return value


def _configured_prices() -> tuple[tuple[tuple[str, int, int, int], ...], dict[str, dict[str, float]]]:
    from tools.agent.core.agent import private_json, provider_files  # noqa: PLC0415 Local price lookup.

    global _PRICE_CACHE
    if not API.is_dir():
        return (), {}
    files = []
    entries = []
    for path in provider_files(API):
        try:
            info = path.lstat()
        except OSError:
            continue
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            continue
        files.append(path)
        entries.append((path.name, info.st_ino, info.st_size, info.st_mtime_ns))
    current = tuple(entries)
    cached_sig, cached_table = _PRICE_CACHE
    if current == cached_sig:
        return cached_sig, cached_table
    table: dict[str, dict[str, float]] = {}
    for path in files:
        try:
            data = private_json(path)
        except (OSError, ValueError):
            continue
        file_prices = data.get("prices") if isinstance(data, dict) else None
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, dict):
            continue
        for model, entry in models.items():
            if not isinstance(entry, dict):
                continue
            prices = entry.get("prices") or file_prices
            if isinstance(prices, dict) and prices:
                table[model] = prices
    _PRICE_CACHE = (current, table)
    return _PRICE_CACHE


def _token_cost(prices: dict[str, float] | None, tokens: dict[str, int]) -> float | None:
    if not prices or any(tokens.get(key, 0) and key not in prices for key in TOKEN_FIELDS):
        return None
    return sum(tokens.get(key, 0) * prices.get(key, 0) for key in TOKEN_FIELDS) / 1_000_000


if __name__ == "__main__":
    main()
