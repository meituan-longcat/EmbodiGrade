"""Pure data-plane routing and simulator execution lifecycle state."""

from __future__ import annotations

import enum
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

import msgpack
import numpy as np


class ControlMessage(StrEnum):
    """Control messages understood by the EmbodiGrade runtime."""

    RESET = "reset"
    RENDER = "render"
    IMAGE_REQUEST = "image_request"
    EPISODE_STOP = "episode_stop"
    COLLECTION_START = "collect_start"
    COLLECTION_STOP = "collect_stop"


def _pack_array(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_array(value):
    if b"__ndarray__" in value:
        return np.ndarray(
            buffer=value[b"data"],
            dtype=np.dtype(value[b"dtype"]),
            shape=value[b"shape"],
        )
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def packb(value) -> bytes:
    """Serialize a msgpack value with the EVA NumPy extension."""
    return msgpack.packb(value, default=_pack_array)


def unpackb(payload: bytes):
    """Deserialize a msgpack value with the EVA NumPy extension."""
    return msgpack.unpackb(payload, object_hook=_unpack_array)


@dataclass(frozen=True)
class WireAction:
    """Timestamped policy action sent to the simulation bridge."""

    t: float
    action: np.ndarray
    target: str | ControlMessage = "real"
    mode: str | None = None
    world_instance_id: str | None = None

    def pack(self) -> bytes:
        """Serialize this action for the local probe or another client."""
        payload = {
            "t": float(self.t),
            "action": np.asarray(self.action),
            "target": (
                self.target.value
                if isinstance(self.target, ControlMessage)
                else self.target
            ),
        }
        if self.mode is not None:
            payload["mode"] = self.mode
        if self.world_instance_id is not None:
            payload["world_instance_id"] = self.world_instance_id
        return packb(payload)

    @classmethod
    def unpack(cls, payload: bytes) -> WireAction:
        """Deserialize an EmbodiGrade action payload."""
        raw = unpackb(payload)
        return cls(
            t=float(raw["t"]),
            action=np.asarray(raw["action"], dtype=np.float32),
            target=str(raw.get("target", "real")),
            mode=None if raw.get("mode") is None else str(raw["mode"]),
            world_instance_id=raw.get("world_instance_id"),
        )


@dataclass(frozen=True)
class WireObservation:
    """Timestamped execution observation shared with the real robot transport."""

    t: float
    images: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    action: np.ndarray | None = None
    eef: dict[str, np.ndarray] | None = None
    action_eef: np.ndarray | None = None
    hil_supported: bool = False
    hil_active: bool = False
    hil_error: str = ""
    sim_state: dict | None = None

    def pack(self) -> bytes:
        """Serialize the common observation wire schema used by EVA Client."""
        payload = {
            "t": float(self.t),
            "images": self.images,
            "state": {
                key: np.asarray(value, dtype=np.float32) for key, value in self.state.items()
            },
        }
        if self.action is not None:
            payload["action"] = np.asarray(self.action, dtype=np.float32)
        if self.eef is not None:
            payload["eef"] = {
                key: np.asarray(value, dtype=np.float32) for key, value in self.eef.items()
            }
        if self.action_eef is not None:
            payload["action_eef"] = np.asarray(self.action_eef, dtype=np.float32)
        payload["hil_supported"] = bool(self.hil_supported)
        payload["hil_active"] = bool(self.hil_active)
        if self.hil_error:
            payload["hil_error"] = str(self.hil_error)
        if self.sim_state is not None:
            payload["sim_state"] = self.sim_state
        return packb(payload)

    @classmethod
    def unpack(cls, payload: bytes) -> WireObservation:
        """Deserialize one common execution observation."""
        raw = unpackb(payload)
        eef = raw.get("eef")
        return cls(
            t=float(raw["t"]),
            images={key: np.asarray(value) for key, value in raw["images"].items()},
            state={key: np.asarray(value, dtype=np.float32) for key, value in raw["state"].items()},
            action=None if "action" not in raw else np.asarray(raw["action"], dtype=np.float32),
            eef=(
                None
                if eef is None
                else {key: np.asarray(value, dtype=np.float32) for key, value in eef.items()}
            ),
            action_eef=(
                None
                if raw.get("action_eef") is None
                else np.asarray(raw["action_eef"], dtype=np.float32)
            ),
            hil_supported=bool(raw.get("hil_supported", False)),
            hil_active=bool(raw.get("hil_active", False)),
            hil_error=str(raw.get("hil_error", "")),
            sim_state=raw.get("sim_state"),
        )


class SceneRebuildRequired(RuntimeError):
    """The requested world needs a fresh managed simulator process."""


class RecordingActiveError(RuntimeError):
    """A world transition was rejected because a raw recording is active."""


@dataclass(frozen=True)
class RoutedActions:
    """One drained socket batch split into rendering, lifecycle, and motion messages."""

    render_requested: bool
    lifecycle_messages: tuple[WireAction, ...]
    motion_messages: tuple[WireAction, ...]


def route_actions(
    messages: Iterable[WireAction], world_instance_id: str | None = None
) -> RoutedActions:
    """Route requests and discard motion computed from a previous world."""
    render_requested = False
    lifecycle_messages: list[WireAction] = []
    motion_messages: list[WireAction] = []
    lifecycle_targets = {
        ControlMessage.RESET,
        ControlMessage.EPISODE_STOP,
        ControlMessage.COLLECTION_START,
        ControlMessage.COLLECTION_STOP,
    }
    for message in messages:
        if message.target in {ControlMessage.RENDER, ControlMessage.IMAGE_REQUEST}:
            render_requested = True
        elif message.target in lifecycle_targets:
            lifecycle_messages.append(message)
        elif message.target == "real":
            if (
                world_instance_id is None
                or message.world_instance_id is None
                or message.world_instance_id == world_instance_id
            ):
                motion_messages.append(message)
        elif message.target == "sim":
            continue
        else:
            raise ValueError(f"unknown action target: {message.target!r}")
    return RoutedActions(
        render_requested=render_requested,
        lifecycle_messages=tuple(lifecycle_messages),
        motion_messages=tuple(motion_messages),
    )


class SimulationState(enum.Enum):
    """Stable states of one initialized simulator world."""

    READY = "ready"
    PAUSED = "paused"
    RUNNING = "running"
    COMPLETED = "completed"


@dataclass
class ExecutionControlState:
    """Simulator-owned execution state independent of Client collection state."""

    termination_policy: str
    state: SimulationState = SimulationState.READY
    stop_reason: str | None = None
    last_motion_received: float | None = None
    evaluation_steps: int = 0

    @property
    def physics_active(self) -> bool:
        """Whether physics should advance on the current world."""
        return self.state in {SimulationState.READY, SimulationState.RUNNING}

    @property
    def evaluating(self) -> bool:
        """Whether formal episode accounting and termination are active."""
        return self.state is SimulationState.RUNNING

    @property
    def running(self) -> bool:
        """Whether formal episode evaluation is running."""
        return self.evaluating

    @property
    def task_evaluation_enabled(self) -> bool:
        """Whether task success and episode step limits terminate execution."""
        return self.evaluating and self.termination_policy == "task"

    def reset(self, *, auto_start: bool, now: float, start_paused: bool = False) -> None:
        """Clear the previous result and enter the requested initial lifecycle state."""
        if start_paused:
            self.state = SimulationState.PAUSED
        else:
            self.state = SimulationState.RUNNING if auto_start else SimulationState.READY
        self.stop_reason = None
        self.last_motion_received = now if self.state is SimulationState.RUNNING else None
        self.evaluation_steps = 0

    def start(self, now: float) -> bool:
        """Start formal evaluation from READY or PAUSED; return whether state changed."""
        if self.state is SimulationState.RUNNING:
            return False
        if self.state not in {SimulationState.READY, SimulationState.PAUSED}:
            raise RuntimeError(f"cannot start simulation from {self.state.value}")
        was_paused = self.state is SimulationState.PAUSED
        self.state = SimulationState.RUNNING
        self.stop_reason = None
        self.last_motion_received = now
        if not was_paused:
            self.evaluation_steps = 0
        return True

    def pause(self) -> bool:
        """Freeze the current world without changing its episode progress."""
        if self.state is SimulationState.PAUSED:
            return False
        if self.state not in {SimulationState.READY, SimulationState.RUNNING}:
            raise RuntimeError(f"cannot pause simulation from {self.state.value}")
        self.state = SimulationState.PAUSED
        self.last_motion_received = None
        return True

    def accept_motion(self, received_at: float) -> bool:
        """Refresh action liveness only during formal evaluation."""
        if not self.evaluating:
            return False
        self.last_motion_received = received_at
        return True

    def note_physics_step(self) -> None:
        """Count a physics step only when formal evaluation is active."""
        if self.evaluating:
            self.evaluation_steps += 1

    def complete(self, reason: str) -> None:
        """Finish task-driven execution with a terminal result."""
        self.state = SimulationState.COMPLETED
        self.stop_reason = reason

    def action_timed_out(self, now: float, timeout_s: float) -> bool:
        """Whether RUNNING exceeded its configured motion-message timeout."""
        return (
            self.running
            and timeout_s > 0.0
            and self.last_motion_received is not None
            and now - self.last_motion_received >= timeout_s
        )

    def exclude_action_timeout_duration(self, duration_s: float) -> None:
        """Exclude synchronous rendering time from action liveness."""
        if self.running and self.last_motion_received is not None:
            self.last_motion_received += duration_s

    def task_terminal_reason(
        self,
        success: bool | None,
        evaluation_steps: int,
        max_episode_steps: int,
    ) -> str | None:
        """Return the task-driven terminal reason for the current frame."""
        if self.termination_policy != "task":
            return None
        if success:
            return "success"
        if max_episode_steps > 0 and evaluation_steps >= max_episode_steps:
            return "max_steps"
        return None


__all__ = [
    "ControlMessage",
    "ExecutionControlState",
    "RoutedActions",
    "SimulationState",
    "WireAction",
    "WireObservation",
    "packb",
    "route_actions",
    "unpackb",
]
