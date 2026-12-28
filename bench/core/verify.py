"""Evaluate and export task graphs and hold the state of each scoring episode.

Declaring a task
    Each task is one frozen ``Scoring`` subclass, registered with ``@register`` under the
    configuration's ``success.func`` and built from the immutable ``success.params``. Its class
    attribute ``graph = Graph(...)`` declares the conditions. Every condition name is also a method
    ``(self, env, episode)`` that reads the simulation and returns a truth value, a credit in [0, 1]
    or, for a quantified condition, the amount achieved. ``reset``, ``observe`` and
    ``observe_substep`` keep start snapshots and accumulators in ``episode.state``.

Layers
    goal   A state that must hold when the task ends. It is judged on the current state at every
           control step and nothing is remembered: a goal that is undone loses its credit until it
           holds again.
    step   A milestone of the required process. Once effectively achieved it stays achieved and
           keeps its highest credit, whatever happens to the scene afterwards.
    norm   A rule that must hold throughout. Norms are checked at every physics substep and the
           first violation is recorded. They carry no credit; any violation forbids success.

Kinds of goal and step nodes
    single       The method's value is the credit.
    quantified   ``Graph.quantities`` gives the required amount. Credit is the amount over the
                 requirement, capped at 1; the node is achieved only at the full amount.
    any_of       ``Graph.alternatives`` lists interchangeable members; the required count comes from
                 ``Graph.quantities`` (default 1).
    A method that calls ``episode.count_objects(slots)`` hands its candidate objects to a maximum
    matching across all nodes, so one object never satisfies two slots. Credit is then the number
    of matched slots over the required count.

Units and events
    ``Graph.units`` expands a goal, step or norm into one node per unit, with id ``"<name>/<unit>"``; the
    method receives the unit as its last argument. Unit conditions cannot also be quantified,
    alternative or event-driven.
    ``Graph.events`` binds a goal or step to a detector method that runs at physics substeps and
    returns true only when the event happens. State prerequisites are read at that instant, and an
    event step is achieved as soon as it fires with its prerequisites met.

Prerequisites (``Graph.requires``)
    State(a)    a must hold at the moment the dependent node is achieved.
    History(a)  a must have been achieved earlier in the episode, even if it has since been undone.
    A requirement naming a unit condition covers all its units; ``"<name>/<unit>"`` names one.
    History edges must be acyclic. Prerequisites gate only the moment of achievement: once a node is
    achieved, losing its prerequisites does not revoke it.

Effective achievement (``GraphScore.update``)
    A node is eligible while its prerequisites are met and it is not still in its start state.
    A node that already held at reset earns nothing until it has stopped holding and holds again,
    unless it has a History prerequisite or is an event. An eligible node that fully holds must keep
    holding for its ``Graph.confirmations`` control steps before it counts; during that window its
    credit is 0. A node that only partly holds earns its partial credit meanwhile.

Score and success
    The episode score is the equally weighted mean credit of all goal and step nodes; norms and
    diagnostics are excluded. Graph.goal_norms can require a clean execution for specific goals.
    Violations invalidate their credit without erasing the physical history used by other nodes.
    Success requires every current goal, every step in the history and no norm violations.
    During the episode, all goals must also hold together for
    ``required_stable_steps`` control steps; ``goals_settled`` then ends the episode early. The final
    record, ``result(final=True)``, is taken after the robot holds its command for
    ``SETTLE_SECONDS`` and judges success without that stability count.

Export
    ``task_graph`` and ``task_graph_from_config`` export the static graph consumed by the evaluator.
    ``GraphScore.result`` produces the per-step ``task_result`` record.
"""

from __future__ import annotations

import ast
import linecache
import sys
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from importlib.util import decode_source
from inspect import getdoc, getsource
from itertools import pairwise
from math import isfinite
from textwrap import dedent
from threading import Lock
from types import ModuleType, SimpleNamespace
from typing import ClassVar, Literal

import numpy as np

from bench.core.task import Task
from sim.physics.contacts import normal_contact_force, supported_by_upward_load
from sim.utils import SETTLE_SECONDS, get, plain
from sim.utils.geometry import inside_bounds, inverse_rotate_vectors, pose_spans, quat_angle, quat_multiply
from sim.utils.registry import Registry
from sim.world.privileged import (
    body_pose_snapshot,
    center_of_mass,
    frame_poses,
    local_bounds,
    motion_speeds,
    object_body_ids,
    physics_substeps,
    point_coordinates,
    rigid_centers_in_frame,
    root_pose,
    root_poses,
    rotated,
)
from sim.world.scene_graph import held_by, is_released

record_score_inputs = ContextVar("record_score_inputs", default=None)


_registrations = ContextVar("scoring_registrations")
_scoring_lock = Lock()


type ConditionSource = Literal["prompt", "reference", "common_sense"]
type Params = tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class State:
    """Require the named condition to hold when the dependent node is achieved."""

    node: str


@dataclass(frozen=True)
class History:
    """Require an earlier effective achievement of the named node."""

    node: str


@dataclass(frozen=True)
class RubricBox:
    """A closed world-space box, in metres, for a measured point or point set."""

    label: str
    lower_world_m: tuple[float, float, float]
    upper_world_m: tuple[float, float, float]

    def __post_init__(self):
        if (
            not self.label.strip()
            or len(self.lower_world_m) != 3
            or len(self.upper_world_m) != 3
            or not all(
                isfinite(low) and isfinite(high) and low < high
                for low, high in zip(self.lower_world_m, self.upper_world_m, strict=True)
            )
        ):
            raise ValueError("A RubricBox needs a label and finite, ordered XYZ bounds in metres.")

    def contains(self, points):
        """Check XYZ containment for each world-space point, including the boundary."""
        return inside_bounds(np.asarray(points), self.lower_world_m, self.upper_world_m)

    def json(self):
        return {"shape": "box", **plain(asdict(self))}


@dataclass(frozen=True)
class RubricDisk:
    """A closed XY station or distance limit, projected at the given world Z for display."""

    label: str
    center_world_m: tuple[float, float, float]
    radius_m: float

    def __post_init__(self):
        if (
            not self.label.strip()
            or len(self.center_world_m) != 3
            or not all(map(isfinite, self.center_world_m))
            or not isfinite(self.radius_m)
            or self.radius_m <= 0
        ):
            raise ValueError(
                "A RubricDisk needs a label, a finite XYZ center, and a positive radius in metres."
            )

    def contains(self, points):
        """Check horizontal distance for each world-space point, including the boundary."""
        delta = np.asarray(points)[..., :2] - self.center_world_m[:2]
        return np.hypot(delta[..., 0], delta[..., 1]) <= self.radius_m

    def json(self):
        return {"shape": "disk", **plain(asdict(self))}


@dataclass(frozen=True)
class RubricCorridor:
    """A closed XY corridor within a radius of a finite world-space line segment."""

    label: str
    start_xy_world_m: tuple[float, float]
    end_xy_world_m: tuple[float, float]
    radius_m: float
    z_world_m: float = 0.0

    def __post_init__(self):
        if (
            not self.label.strip()
            or len(self.start_xy_world_m) != 2
            or len(self.end_xy_world_m) != 2
            or tuple(self.start_xy_world_m) == tuple(self.end_xy_world_m)
            or not all(
                map(isfinite, (*self.start_xy_world_m, *self.end_xy_world_m, self.radius_m, self.z_world_m))
            )
            or self.radius_m <= 0
        ):
            raise ValueError(
                "A RubricCorridor needs distinct finite XY endpoints and a positive radius in metres."
            )

    def contains(self, points):
        """Check the XY distance to the finite segment, including both end caps."""
        start = np.asarray(self.start_xy_world_m)
        direction = np.asarray(self.end_xy_world_m) - start
        delta = np.asarray(points)[..., :2] - start
        fraction = np.clip((delta @ direction) / (direction @ direction), 0, 1)
        offset = delta - fraction[..., None] * direction
        return np.hypot(offset[..., 0], offset[..., 1]) <= self.radius_m

    def json(self):
        return {"shape": "corridor", **plain(asdict(self))}


type RubricRegions = tuple[RubricBox | RubricDisk | RubricCorridor, ...]


@dataclass(frozen=True)
class Graph:
    """Declare the conditions and causal relationships of one task."""

    goals: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    # Keys and requirements name a condition (all its units) or one "<name>/<unit>" node; a function
    # of the config params may build the mapping when the units come from the config.
    requires: (
        Mapping[str, State | History | tuple[State | History, ...]]
        | Callable[[Params], Mapping[str, State | History | tuple[State | History, ...]]]
    ) = field(default_factory=dict)
    norms: tuple[str, ...] = ()
    quantities: Mapping[str, float | Callable[[Params], float]] = field(default_factory=dict)
    # One node per unit: method(self, env, episode, unit) becomes nodes "<name>/<unit>". A unit given
    # as (name, argument) names the node readably and passes the argument, such as a scene label.
    units: Mapping[
        str, tuple[str | tuple[str, object], ...] | Callable[[Params], tuple[str | tuple[str, object], ...]]
    ] = field(default_factory=dict)
    alternatives: Mapping[str, tuple[str, ...] | Callable[[Params], tuple[str, ...]]] = field(
        default_factory=dict
    )
    sources: Mapping[str, ConditionSource] = field(default_factory=dict)
    prompts: Mapping[str, str] = field(default_factory=dict)
    events: Mapping[str, str] = field(default_factory=dict)
    confirmations: Mapping[str, int | str] = field(default_factory=dict)
    diagnostic_names: tuple[str, ...] = ()
    regions: Mapping[str, RubricRegions | Callable[[Params], RubricRegions]] = field(default_factory=dict)
    # Opt in to rigid pose history only for conditions that use the placement measurements.
    placement_window: bool = False
    # Only linked norms invalidate goal credit. All norms still gate episode success.
    goal_norms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


class ClothMotion:
    """Track the excursion of each material point over a full placement window."""

    def __init__(self, task, points, *, quantile=1.0):
        self._steps = get(task.params, "placement_motion_steps", 5)
        if type(self._steps) is not int or self._steps < 1:
            raise ValueError("placement_motion_steps must be a positive integer")
        self._frames = (points.copy(),)
        self._quantile = quantile
        self._hz = task.control_hz
        self.rate = 0.0

    @property
    def ready(self):
        """Require all control intervals before accepting a placement."""
        return len(self._frames) > self._steps

    def observe(self, points):
        """Measure node spans in metres divided by the elapsed time in seconds."""
        self._frames = (*self._frames[-self._steps :], points.copy())
        # Include intermediate positions so a moving fold cannot pass merely
        # by returning to its starting position at the end of the window.
        squared = np.zeros(len(points))
        for i, frame in enumerate(self._frames[:-1]):
            for other in self._frames[i + 1 :]:
                delta = other - frame
                np.maximum(squared, np.einsum("ij,ij->i", delta, delta), out=squared)
        spans = np.sqrt(squared)
        distance = spans.max() if self._quantile == 1 else np.quantile(spans, self._quantile)
        self.rate = float(distance * self._hz / (len(self._frames) - 1))


@dataclass(frozen=True)
class Scoring:
    """Bind a suite's conditions to the immutable verification parameters."""

    params: Params
    graph: ClassVar[Graph] = Graph()
    SOURCE: ClassVar[str | None] = None

    def reset(self, env, episode):
        """Capture the initial observations for one episode."""

    def observe(self, env, episode):
        """Accumulate measurements at a control boundary."""

    def observe_substep(self, env, episode, substep):
        """Accumulate measurements during a physics substep."""


@dataclass(frozen=True)
class Edge:
    """Connect a condition to the node that requires it."""

    source: str
    target: str
    type: Literal["state", "history"]


@dataclass(frozen=True)
class Node:
    """Bind one executable condition to its place in the episode graph."""

    id: str
    layer: Literal["goal", "step", "norm"]
    method: Callable
    source: ConditionSource = "prompt"
    prompt: str = ""
    kind: Literal["single", "quantified", "any_of"] = "single"
    amount_required: float = 1
    members: tuple[str, ...] = ()
    confirmation_steps: int = 1
    event: bool = False
    unit: str | None = None
    regions: RubricRegions = ()
    norms: tuple[str, ...] = ()

    def json(self, task, requires):
        keys = _method_parameter_keys(self.method.__func__)
        values = tuple((name, value) for name, value in task.condition_params if keys is None or name in keys)
        return {
            "id": self.id,
            "layer": self.layer,
            "prompt": self.prompt
            or (task.prompt if self.source == "prompt" and self.layer != "norm" else ""),
            "source": self.source,
            "kind": self.kind,
            "amount_required": self.amount_required,
            "members": list(self.members),
            "predicate": self.method.__name__,
            "unit": None if self.unit is None else self.id.split("/", 1)[1],
            "description": getdoc(self.method).splitlines()[0],
            "params": _parameter_json(values),
            "subjects": list(_scene_subjects(task, values)),
            "requires": [{"id": edge.source, "type": edge.type} for edge in requires],
            **({"norms": list(self.norms)} if self.norms else {}),
            **({"regions": [region.json() for region in self.regions]} if self.regions else {}),
        }


@dataclass(frozen=True)
class _EpisodeGraph:
    """The executable nodes, edges and diagnostics of one task instance."""

    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    norms: tuple[Node, ...]
    diagnostics: tuple[Callable, ...]
    events: tuple[tuple[str, Callable], ...]
    confirmation_steps: int

    def json(self, task):
        return {
            "nodes": [
                node.json(task, (edge for edge in self.edges if edge.target == node.id))
                for node in self.nodes
            ],
            "norms": [norm.json(task, ()) for norm in self.norms],
            "settle_s": SETTLE_SECONDS,
        }


@dataclass(frozen=True)
class Reading:
    """The credit and available object bindings for one condition at this instant."""

    node: Node
    credit: float
    bound_objects: tuple[str, ...] = ()
    amount: float | None = None
    object_slots: tuple[tuple[str, ...], ...] = ()


@dataclass
class _NodeState:
    streak: int = 0
    passed: bool = False
    reached_step: int | None = None
    holds: bool = False
    eligible: bool = False
    credit: float = 0.0
    credit_before_norms: float | None = None
    amount: float = 0.0
    bound_objects: tuple[str, ...] = ()
    event_eligible: bool = False
    initially_holds: bool = False


class GraphScore:
    """Run a task's condition methods and accumulate scores for one episode."""

    def __init__(self, task: Task, scoring: Scoring | None = None):
        self.task = task
        self.scoring = scoring if scoring is not None else make_scoring(task)
        self._graph = _bind_graph(task, self.scoring)
        self._nodes = {node.id: node for node in self._graph.nodes}
        self._incoming = {
            name: tuple(edge for edge in self._graph.edges if edge.target == name) for name in self._nodes
        }
        self._event_requirements = {
            name: tuple(self._nodes[edge.source] for edge in self._incoming[name] if edge.type == "state")
            for name, _ in self._graph.events
        }

    @property
    def physics_substep(self):
        if (
            self._graph.events
            or self._graph.norms
            or type(self.scoring).observe_substep is not Scoring.observe_substep
        ):
            return self._physics_substep
        return None

    def graph(self):
        return self._graph

    def reset(self, env):
        if (record := record_score_inputs.get()) is not None:
            env = record.sample(env, "reset")
        self.step = self._stable = 0
        self.success = self.failed = False
        self._required_met = False
        self.first_success_step = None
        self.score = self.reward = 0.0
        self.outcome = "running"
        self.diagnostics = ()
        self._states = {name: _NodeState() for name in self._nodes}
        self._violations = {norm.id: (None, None) for norm in self._graph.norms}
        self.state = SimpleNamespace()
        self._placement_frames = ()
        if self.scoring.graph.placement_window:
            self._placement_steps = get(self.task.params, "placement_motion_steps", 5)
            if type(self._placement_steps) is not int or self._placement_steps < 1:
                raise ValueError("placement_motion_steps must be a positive integer")
            self._placement_frames = (body_pose_snapshot(env),)
        self._substep = 0
        self.scoring.reset(env, self)
        self.readings = self._read_nodes(env)
        for reading in self.readings:
            node = reading.node
            self._states[node.id].initially_holds = (
                reading.credit == 1
                and not node.event
                and all(edge.type != "history" for edge in self._incoming[node.id])
            )

    def count_objects(self, slots):
        """Count eligible slots and submit their candidate objects for exclusive matching."""
        self._object_slots = tuple(tuple(slot) for slot in slots)
        return sum(bool(slot) for slot in self._object_slots)

    def placement_stable(self, env, subject):
        """Require the same body to stay within the placement position and rotation tolerances."""
        poses = self._placement_poses(env, subject)
        return recent_pose_stable(
            poses,
            self._placement_steps,
            get(self.task.params, "position_stability_threshold_m", 0.01),
            get(self.task.params, "orientation_stability_threshold_rad", np.pi / 18),
        )

    def placed_on_support(self, env, subject, support, minimum_n=0.01, *, grip_n=0.05):
        """Require stable placement, release and a direct upward support force in newtons."""
        return (
            self.placement_stable(env, subject)
            and is_released(env, subject, grip_n)
            and normal_contact_force(env, subject, support)[2] > minimum_n
        )

    def placement_rates(self, env, subject, *, substep=False, relative_to=None):
        """Return pose spans over the observed window divided by its duration, in m/s and rad/s."""
        poses = self._placement_poses(env, subject, substep)
        if relative_to is not None:
            parent = self._placement_poses(env, relative_to, substep)
            poses[:, :3] = inverse_rotate_vectors(parent[:, 3:], poses[:, :3] - parent[:, :3])
            parent[:, 3:6] *= -1
            poses[:, 3:] = quat_multiply(parent[:, 3:], poses[:, 3:])
        intervals = len(poses) - 1
        if substep and self._substep:
            intervals = len(poses) - 2 + self._substep / physics_substeps(env)
        if not intervals:
            return 0.0, 0.0  # The opening pose is the reference at reset.
        distance, angle = pose_spans(poses, len(poses) - 1)
        seconds = intervals / self.task.control_hz
        return float(distance.max() / seconds), float(angle.max() / seconds)

    def _placement_poses(self, env, subject, substep=False):
        if not self._placement_frames:
            raise ValueError("Placement measurements require Graph(placement_window=True)")
        body = object_body_ids(env, subject)[0] if isinstance(subject, str) else subject
        poses = [frame[body] for frame in self._placement_frames]
        if substep and self._substep:
            # An intermediate sample must not advance the shared control history.
            poses = poses[-self._placement_steps :]
            poses.extend(frame_poses(env, (body,), substep=True))
        return np.asarray(poses, dtype=float)

    def _read(self, node, env):
        self._object_slots = ()
        args = () if node.unit is None else (node.unit,)
        value = float(self._score_call(env, node.method, *args))
        amount = value if node.kind != "single" else None
        credit = value if amount is None else min(1.0, amount / node.amount_required)
        return Reading(node, credit, amount=amount, object_slots=self._object_slots)

    def _read_nodes(self, env):
        return self._read_conditions(env, self._graph.nodes)

    def _read_conditions(self, env, nodes):
        return _match_objects(nodes, tuple(self._read(node, env) for node in nodes))

    def _score_call(self, env, method, *args):
        if (record := record_score_inputs.get()) is not None:
            return record.score_call(method, self, args)
        return method(env, self, *args)

    def _observe(self, env, method, *args):
        self._score_call(env, method, *args)

    def _triggered_events(self, env):
        return tuple(name for name, detect in self._graph.events if self._score_call(env, detect))

    def _check_norm(self, env, norm, substep):
        args = () if norm.unit is None else (norm.unit,)
        if not self._score_call(env, norm.method, *args):
            self._violations[norm.id] = (self.step + 1, substep)

    def _physics_substep(self, env, substep):
        if (record := record_score_inputs.get()) is not None:
            env = record.sample(env, "substep", substep)
        self._substep = substep
        self._observe(env, self.scoring.observe_substep, substep)
        triggered = self._triggered_events(env)
        if triggered:
            self._record_events(env, triggered)
        for norm in self._graph.norms:
            if self._violations[norm.id][0] is None:
                self._check_norm(env, norm, substep)
        self._substep = 0

    def _record_events(self, env, triggered):
        if any(self._event_requirements[name] for name in triggered):
            env.refresh(recording=False)
        reached = {name for name, state in self._states.items() if state.reached_step is not None}
        for name in triggered:
            self._record_event(env, name, reached)

    def _record_event(self, env, name, reached):
        readings = self._read_conditions(env, self._event_requirements[name])
        holds = {reading.node.id for reading in readings if reading.credit == 1}
        state = self._states[name]
        state.event_eligible = self._prerequisites(name, holds, reached)
        if self._nodes[name].layer == "step" and state.event_eligible and state.reached_step is None:
            state.reached_step = self.step + 1

    def _read_diagnostics(self, env):
        return tuple((method.__name__, self._score_call(env, method)) for method in self._graph.diagnostics)

    def _prerequisites(self, name, holds, reached):
        return all(
            edge.source in (holds if edge.type == "state" else reached) for edge in self._incoming[name]
        )

    def update(self, env):
        if (record := record_score_inputs.get()) is not None:
            env = record.sample(env, "update")
        self.step += 1
        if self._placement_frames:
            self._placement_frames = (
                *self._placement_frames[-self._placement_steps :],
                body_pose_snapshot(env),
            )
        self._observe(env, self.scoring.observe)
        self.readings = self._read_nodes(env)
        self.diagnostics = self._read_diagnostics(env)
        reached = {name for name, state in self._states.items() if state.reached_step is not None}
        holds = {reading.node.id for reading in self.readings if reading.credit == 1}
        for reading in self.readings:
            node = reading.node
            state = self._states[node.id]
            state.holds = node.id in holds
            state.initially_holds &= state.holds
            prerequisites = (
                state.event_eligible if node.event else self._prerequisites(node.id, holds, reached)
            )
            state.eligible = prerequisites and not state.initially_holds
            qualified = state.eligible or node.id in reached
            state.streak = state.streak + 1 if qualified and state.holds else 0
            if node.event and node.layer == "step":
                complete = node.id in reached
                credit = float(complete)
            else:
                complete = (
                    qualified
                    and state.holds
                    and (node.id in reached or state.streak >= node.confirmation_steps)
                )
                credit = reading.credit if qualified and (complete or not state.holds) else 0.0
            state.passed = complete or (node.layer == "step" and state.passed)
            if complete and state.reached_step is None:
                state.reached_step = self.step
            state.amount = reading.amount if reading.amount is not None else reading.credit
            state.bound_objects = reading.bound_objects
            state.credit = max(state.credit, credit) if node.layer == "step" else credit
            if node.norms and any(self._violations[name][0] is not None for name in node.norms):
                # Preserve physical achievement for History and the unmodified credit for review.
                state.credit_before_norms = state.credit
                state.credit = 0.0
                state.passed = False

        goals_hold = all(
            state.passed for name, state in self._states.items() if self._nodes[name].layer == "goal"
        )
        self._stable = self._stable + 1 if goals_hold else 0
        self._required_met = (
            bool(self._nodes)
            and all(state.passed for state in self._states.values())
            and all(step is None for step, _ in self._violations.values())
        )
        self.success = self._required_met and self._stable >= self._graph.confirmation_steps
        first_success = self.success and self.first_success_step is None
        if first_success:
            self.first_success_step = self.step
        self.outcome = "success" if self.success else "running"
        score = (
            sum(state.credit for state in self._states.values()) / len(self._nodes) if self._nodes else 0.0
        )
        self.reward = score - self.score + float(first_success)
        self.score = score

    def goals_settled(self):
        return self.success

    def result(self, *, final=False):
        success, outcome = self.success, self.outcome
        if final:
            success = self._required_met
            outcome = "success" if success else "failure"
        return {
            "outcome": outcome,
            "success": success,
            "score": self.score,
            "checks": [
                {
                    "name": node.id,
                    "credit": state.credit,
                    **(
                        {"credit_before_norms": state.credit_before_norms}
                        if state.credit_before_norms is not None
                        else {}
                    ),
                    "weight": 1.0,
                    "required": True,
                    "passed": state.passed,
                    "step": state.reached_step,
                    "layer": node.layer,
                    "holds": state.holds,
                    "eligible": state.eligible,
                    "amount": state.amount,
                    "amount_required": node.amount_required,
                    "bound_objects": list(state.bound_objects),
                }
                for node in self._graph.nodes
                for state in (self._states[node.id],)
            ],
            "diagnostics": {name: plain(value) for name, value in self.diagnostics},
            "source": self.scoring.SOURCE,
            "norms": [
                {"id": name, "violated_step": step, "violated_substep": substep}
                for name, (step, substep) in self._violations.items()
            ],
            "final": final,
        }

    def passed_nodes(self):
        return {name for name, state in self._states.items() if state.passed}

    def inspect(self):
        """Export the current result with the parameters of each bound condition."""
        result = self.result()
        graph = self._graph.json(self.task)
        for check, node in zip(result["checks"], graph["nodes"], strict=True):
            state = self._states[node["id"]]
            check.update(
                params=node["params"],
                description=node["description"],
                requires=node["requires"],
                unit=node["unit"],
                streak=state.streak,
                confirmation_steps=self._nodes[node["id"]].confirmation_steps,
            )
            if "norms" in node:
                check["norms"] = node["norms"]
        for check, node in zip(result["norms"], graph["norms"], strict=True):
            check.update(params=node["params"], description=node["description"])
        return dict(
            result,
            step=self.step,
            failed=self.failed,
            first_success_step=self.first_success_step,
            settle_streak=self._stable,
            settle_steps=self._graph.confirmation_steps,
        )

    def clone(self):
        """Copy mutable episode state while keeping its bound task and graph."""
        episode = copy(self)
        episode._states = deepcopy(self._states)
        episode._violations = self._violations.copy()
        episode.state = deepcopy(self.state)
        episode.diagnostics = deepcopy(self.diagnostics)
        return episode

    def descriptions(self):
        """Expose condition descriptions to the robot tools."""
        return {node.id: node.json(self.task, ())["description"] for node in self._graph.nodes}

    def cue_target(self):
        for node in self._graph.nodes:
            if not self._states[node.id].passed:
                keys = _method_parameter_keys(node.method.__func__)
                if keys is not None:
                    values = tuple(
                        (name, value) for name, value in self.task.condition_params if name in keys
                    )
                    subjects = _scene_subjects(self.task, values)
                    if len(subjects) == 1:
                        return subjects[0]
        return None


def register(*names, task_id=None):
    """Register suite scoring, with task-specific declarations taking precedence."""
    if task_id is not None:
        names = tuple(f"{name}/{task_id}" for name in names)

    def decorate(scoring_type):
        if not isinstance(scoring_type, type) or not issubclass(scoring_type, Scoring):
            raise TypeError("Verification register requires a Scoring subclass")
        return _registrations.get().register(*names)(scoring_type)

    return decorate


def load_scoring(path, *, source=None):
    """Load registrations from one configured Python file or its archived bytes."""
    path = path.resolve()
    data = path.read_bytes() if source is None else source
    with _scoring_lock:
        return _load_scoring(path, data)


def make_scoring(task: Task, registrations=None) -> Scoring:
    """Select the task-specific scoring class, then the configured shared criterion."""
    if registrations is None and task.scoring_path is not None:
        registrations = load_scoring(task.scoring_path)
    name = task.success_func
    if not name:
        return Scoring(task.params)
    criteria = registrations or {}
    scoring_type = criteria.get(f"{name}/{task.id}", criteria.get(name))
    if scoring_type is None:
        raise ValueError(f"Task {task.id!r} has no registered verification for {name!r}")
    return scoring_type(task.params)


def task_graph(task: Task, scoring: Scoring | None = None) -> dict:
    """Serialize the task's graph without constructing an environment or episode."""
    scoring = scoring if scoring is not None else make_scoring(task)
    return {"description": getdoc(type(scoring)), **_bind_graph(task, scoring).json(task)}


def task_graph_from_config(config_path, task_id: str) -> dict:
    """Load a task by case ID, then serialize its evaluation graph."""
    return task_graph(Task.load(config_path, task_id))


def rubric_contains(scoring: Scoring, node_id: str, points, region: int = 0):
    """Check world-space points against a region declared for the Rubric node."""
    return _rubric_regions(scoring, node_id)[region].contains(points)


def _rubric_regions(scoring, node_id):
    mapping = scoring.graph.regions
    regions = mapping.get(node_id, mapping.get(node_id.partition("/")[0], ()))
    regions = tuple(regions(scoring.params) if callable(regions) else regions)
    if not all(isinstance(region, (RubricBox, RubricDisk, RubricCorridor)) for region in regions):
        raise ValueError(f"Invalid Rubric regions for {node_id}.")
    return regions


@cache
def _load_scoring(path, data):
    # Use a content-qualified module so independent snapshots can coexist.
    digest = sha256(str(path).encode() + b"\0" + data).hexdigest()
    filename = f"{path}#{digest}"
    code = compile(data, filename, "exec")
    module = ModuleType(f"_bench_scoring_{digest}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    linecache.cache[filename] = (len(data), None, decode_source(data).splitlines(keepends=True), filename)
    criteria = Registry()
    token = _registrations.set(criteria)
    try:
        exec(code, module.__dict__)
    except BaseException:
        del sys.modules[module.__name__]
        del linecache.cache[filename]
        raise
    finally:
        _registrations.reset(token)
    return criteria


def _bind_graph(task, scoring):
    """Resolve the condition methods and quantities for an authored scene."""
    graph = scoring.graph
    names = (*graph.goals, *graph.steps)
    conditions = (*names, *graph.norms, *graph.diagnostic_names)
    units = {}
    for name, members in graph.units.items():
        if name not in names and name not in graph.norms:
            raise ValueError(f"Unknown conditions in {type(scoring).__name__}: {[name]}")
        if name in graph.quantities or name in graph.alternatives or name in graph.events:
            raise ValueError(
                f"Unit condition {name!r} cannot also be quantified, alternative or event-driven"
            )
        members = tuple(
            member if isinstance(member, tuple) else (member, member)
            for member in (members(task.params) if callable(members) else members)
        )
        if not members or len({unit for unit, _ in members}) != len(members):
            raise ValueError(f"Invalid units for {type(scoring).__name__}.{name}: {members!r}")
        units[name] = members

    # Node ids per declared condition: "<name>/<unit>" for unit conditions, the name otherwise.
    def node_ids(name):
        return tuple(f"{name}/{unit}" for unit, _ in units[name]) if name in units else (name,)

    ids = {name: node_ids(name) for name in names}
    norm_ids = {name: node_ids(name) for name in graph.norms}
    expanded_norms = {node_id for members in norm_ids.values() for node_id in members}
    expanded = {node_id for members in ids.values() for node_id in members}
    goal_ids = {node_id for goal in graph.goals for node_id in ids[goal]}
    requires = graph.requires(task.params) if callable(graph.requires) else graph.requires
    if len(set(conditions)) != len(conditions):
        raise ValueError(f"Duplicate condition in {type(scoring).__name__}")
    for mapping, allowed in (
        (requires, (*names, *expanded)),
        (graph.goal_norms, (*graph.goals, *goal_ids)),
        (graph.quantities, names),
        (graph.alternatives, names),
        (graph.events, names),
        (graph.confirmations, names),
        (graph.sources, (*names, *graph.norms)),
        (graph.prompts, (*names, *graph.norms)),
        (graph.regions, (*names, *expanded, *graph.norms, *expanded_norms)),
    ):
        unknown = mapping.keys() - set(allowed)
        if unknown:
            raise ValueError(f"Unknown conditions in {type(scoring).__name__}: {sorted(unknown)}")

    goal_norms: dict[str, list[str]] = {}
    for goal, norms in graph.goal_norms.items():
        for target in ids.get(goal, (goal,)):
            for norm in norms:
                goal_norms.setdefault(target, []).extend(norm_ids.get(norm, (norm,)))
    linked = {name for norms in goal_norms.values() for name in norms}
    unknown = linked - expanded_norms
    if unknown:
        raise ValueError(f"Unknown norms in {task.id}: {sorted(unknown)}")

    def condition(name, layer, unit=None):
        method = getattr(scoring, name)
        identity = name if unit is None else f"{name}/{unit[0]}"
        source = graph.sources.get(name, "prompt")
        if not getdoc(method):
            raise ValueError(f"Missing condition description for {method.__qualname__}")
        if source not in ("prompt", "reference", "common_sense"):
            raise ValueError(f"Unknown source {source!r} for {method.__qualname__}")
        amount = graph.quantities.get(name, 1)
        if callable(amount):
            amount = amount(task.params)
        if not isfinite(amount) or amount <= 0:
            raise ValueError(f"Invalid amount for {method.__qualname__}: {amount!r}")
        candidates = graph.alternatives.get(name, ())
        members = tuple(candidates(task.params) if callable(candidates) else candidates)
        confirmation = graph.confirmations.get(name, 1)
        if isinstance(confirmation, str):
            confirmation = get(task.params, confirmation)
        if type(confirmation) is not int or confirmation < 1:
            raise ValueError(f"Invalid confirmation steps for {method.__qualname__}: {confirmation!r}")
        return Node(
            identity,
            layer,
            method,
            source,
            graph.prompts.get(name, ""),
            "any_of" if members else "quantified" if name in graph.quantities else "single",
            amount,
            members,
            confirmation,
            name in graph.events,
            None if unit is None else unit[1],
            _rubric_regions(scoring, identity),
            tuple(dict.fromkeys(goal_norms.get(identity, ()))),
        )

    edges = []
    history = TopologicalSorter()
    for name, requirements in requires.items():
        if isinstance(requirements, (State, History)):
            requirements = (requirements,)
        for requirement in requirements:
            if requirement.node in ids:
                sources = ids[requirement.node]
            elif requirement.node in expanded:
                sources = (requirement.node,)
            else:
                raise ValueError(f"Unknown prerequisite {requirement.node!r} for {name!r}")
            kind = "history" if isinstance(requirement, History) else "state"
            for target in ids.get(name, (name,)):
                for source in sources:
                    edges.append(Edge(source, target, kind))
                    if kind == "history":
                        history.add(target, source)
    try:
        history.prepare()
    except CycleError as error:
        cycle = " -> ".join(error.args[1])
        raise ValueError(f"Cyclic task graph history prerequisites: {cycle}") from error

    nodes = tuple(condition(name, "goal", unit) for name in graph.goals for unit in units.get(name, (None,)))
    steps = tuple(condition(name, "step", unit) for name in graph.steps for unit in units.get(name, (None,)))
    norms = tuple(condition(name, "norm", unit) for name in graph.norms for unit in units.get(name, (None,)))
    diagnostics = tuple(getattr(scoring, name) for name in graph.diagnostic_names)
    events = tuple((name, getattr(scoring, event)) for name, event in graph.events.items())
    confirmation_steps = get(task.params, "required_stable_steps", 1)
    if type(confirmation_steps) is not int or confirmation_steps < 1:
        raise ValueError(f"Invalid early completion confirmation for {task.id!r}")
    return _EpisodeGraph(
        nodes=(*nodes, *steps),
        edges=tuple(dict.fromkeys(edges)),
        norms=norms,
        diagnostics=diagnostics,
        events=events,
        confirmation_steps=confirmation_steps,
    )


@cache
def _method_parameter_keys(method):
    """Find direct config reads, or return None when a method uses derived task state."""
    try:
        method_ast = ast.parse(dedent(getsource(method)))
    except (OSError, TypeError):
        return None
    parameter_attributes = {
        node
        for node in ast.walk(method_ast)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and (node.value.id == "self" or (node.value.id == "episode" and node.attr == "state"))
    }
    if any(node.attr != "params" for node in parameter_attributes):
        return None
    parameter_aliases = {
        target.id
        for node in ast.walk(method_ast)
        if isinstance(node, ast.Assign) and node.value in parameter_attributes
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(method_ast):
        if isinstance(node, ast.Name) and node.id in parameter_aliases and isinstance(node.ctx, ast.Load):
            parameter_attributes.add(node)
    reads = [
        node
        for node in ast.walk(method_ast)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "get"
        and len(node.args) >= 2
        and node.args[0] in parameter_attributes
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ]
    parameter_attributes.difference_update(node.args[0] for node in reads)
    parameter_attributes.difference_update(
        node.value
        for node in ast.walk(method_ast)
        if isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) for target in node.targets)
    )
    return None if parameter_attributes else frozenset(node.args[1].value for node in reads)


def _parameter_json(values):
    """Serialize configured values for the scoring UI with their name-based units."""
    units = (
        ("_radps", "rad/s"),
        ("_rad_s", "rad/s"),
        ("_mps", "m/s"),
        ("_m_s", "m/s"),
        ("_rad", "rad"),
        ("_deg", "deg"),
        ("_ml", "mL"),
        ("_m", "m"),
        ("_n", "N"),
        ("_s", "s"),
        ("_steps", "steps"),
        ("_particles", "particles"),
    )
    result = {}
    for name, value in values:
        unit = next((unit for suffix, unit in units if name.endswith(suffix)), "")
        result[name] = {"value": plain(value), "unit": unit}
    return result


def _scene_subjects(task, values):
    """List scene entities referred to by the parameters shown with a condition."""
    names = {obj.name for obj in (*task.objects, *task.fixtures, *task.groups, *task.liquids)}
    if task.ground is not None:
        names.add(task.ground.name)

    def visit(value):
        if isinstance(value, str) and value in names:
            yield value
        elif isinstance(value, tuple):
            for item in value:
                yield from visit(item)

    return tuple(dict.fromkeys(visit(tuple(value for _, value in values))))


def _match_objects(nodes, readings):
    resolved = list(readings)
    groups = tuple(
        (
            i,
            int(node.amount_required),
            reading.object_slots,
        )
        for i, (node, reading) in enumerate(zip(nodes, readings, strict=True))
        if reading.object_slots
    )
    # Augment the flow through node quotas, member slots and physical objects.
    # Each slot and object has unit capacity, even when candidate lists overlap.
    source, sink = (), (-1,)
    capacity = {}

    def connect(start, end, size):
        capacity.setdefault(start, {})[end] = size
        capacity.setdefault(end, {})[start] = 0

    for index, quota, slots in groups:
        connect(source, (index,), quota)
        for slot, candidates in enumerate(slots):
            key = (index, slot)
            connect((index,), key, 1)
            for name in sorted(set(candidates)):
                connect(key, name, 1)
                if sink not in capacity[name]:
                    connect(name, sink, 1)

    def augment():
        parents = {source: None}
        queue = [source]
        for start in queue:
            for end, remaining in capacity[start].items():
                if remaining and end not in parents:
                    parents[end] = start
                    queue.append(end)
            if sink in parents:
                end = sink
                while (start := parents[end]) is not None:
                    capacity[start][end] -= 1
                    capacity[end][start] += 1
                    end = start
                return True
        return False

    while groups and augment():
        pass

    for index, quota, slots in groups:
        matched = tuple(
            sorted(
                name
                for slot in range(len(slots))
                for name, remaining in capacity[index, slot].items()
                if isinstance(name, str) and remaining == 0
            )
        )
        resolved[index] = replace(
            resolved[index],
            credit=len(matched) / quota,
            amount=float(len(matched)),
            bound_objects=matched,
        )
    return tuple(resolved)


def volume_empty(env, frame, bounds, subjects):
    """Require that no subject centre of mass lies in the closed volume."""
    return not inside_bounds(rigid_centers_in_frame(env, frame, subjects), *bounds).any()


def pose_window(history, steps, position, orientation):
    """Measure translation and orientation stability over recent object poses."""
    del history[: -steps - 1]
    distances, angles = pose_spans(history, len(history) - 1)
    invalid = np.triu((distances > position) | (angles > orientation), k=1).any(axis=1)
    last_invalid = int(np.where(invalid, np.arange(len(distances)), -1).max())
    stable = len(distances) - last_invalid - 2
    return (
        ("pose_stable_steps", stable),
        ("position_span_m", float(distances.max())),
        ("orientation_span_rad", float(angles.max())),
        ("motion_settled", stable >= steps),
    )


def sample_object_poses(env, histories, steps, position_m, orientation_rad):
    """Update pose histories and return subjects within the configured motion window."""
    stable = set()
    for subject, poses in histories.items():
        poses.append(root_pose(env, subject).copy())
        if get(pose_window(poses, steps, position_m, orientation_rad), "motion_settled"):
            stable.add(subject)
    return stable


def lifted_in_grasp(env, subject, selector, initial_z_m, clearance_m, threshold_n=0.05):
    """Detect a grasped object's centre of mass rising by the required clearance in metres."""
    return (
        held_by(env, subject, selector, threshold_n)
        and center_of_mass(env, subject, substep=True)[2] - initial_z_m >= clearance_m
    )


def recent_pose_stable(history, steps, position_m=0.01, orientation_rad=np.pi / 18):
    """Require all pose pairs in the recent window to fit position and rotation tolerances."""
    if len(history) <= steps:
        return False
    distances, angles = pose_spans(tuple(history), steps)
    return distances.max() <= position_m and angles.max() <= orientation_rad


def poses_retained(env, bodies, initial_poses, movement_m=0.025, rotation_rad=0.25):
    """Require protected bodies to stay within their original translation and rotation tolerances."""
    return all(
        np.linalg.norm(pose[:3] - initial[:3]) <= movement_m
        and quat_angle(pose[3:], initial[3:]) <= rotation_rad
        for pose, initial in zip(frame_poses(env, bodies, substep=True), initial_poses, strict=True)
    )


def substep_positions_retained(env, subjects, initial_poses, displacement_m=0.025):
    """Check that movement remains within the 2.5 cm allowance for incidental settling."""
    if not subjects:
        return True
    current_poses = root_poses(env, *subjects, substep=True)
    return all(
        np.linalg.norm(current[:3] - initial[:3]) <= displacement_m
        for current, initial in zip(current_poses, initial_poses, strict=True)
    )


def ordered_unit_history(condition, units):
    """Require each unit to follow the preceding unit in the declared sequence."""
    names = tuple(unit[0] if isinstance(unit, tuple) else unit for unit in units)
    return {f"{condition}/{after}": History(f"{condition}/{before}") for before, after in pairwise(names)}


def supported_and_released(env, subject, support, through=()):
    """Require a released subject with more than 0.01 N of upwards support on a fixture."""
    return is_released(env, subject, 0.05) and supported_by_upward_load(env, subject, support, 0.01, through)


def released_on_support(
    env, subject, support, minimum_n=0.01, speed_mps=0.08, speed_radps=0.8, *, grip_n=0.05
):
    """Require upward support load in newtons, release, and bounded linear and angular speeds."""
    linear, angular = motion_speeds(env, subject)
    return (
        linear <= speed_mps
        and angular <= speed_radps
        and is_released(env, subject, grip_n)
        and normal_contact_force(env, subject, support)[2] > minimum_n
    )


def settled_placement(env, subject, support, *, support_force_n=0.01, contact_threshold_n=0.05):
    """Check release, upward support in newtons, and speeds below 0.08 m/s and 0.8 rad/s."""
    return subject != support and released_on_support(
        env, subject, support, support_force_n, grip_n=contact_threshold_n
    )


def rests_on_support(env, subject, support, speed_mps, minimum_n, release_n, *, through=()):
    """Check linear speed in m/s, upward support in newtons and release from both grippers."""
    return (
        motion_speeds(env, subject)[0] < speed_mps
        and supported_by_upward_load(env, subject, support, minimum_n, through)
        and is_released(env, subject, release_n)
    )


def skill_cup_nested(env, subject, support):
    """Check that both vessels are upright and the upper base is inside the lower rim."""
    lo, hi = local_bounds(env, support)
    lower, upper = local_bounds(env, subject)
    base = (lower + upper) / 2
    base[2] = lower[2]
    local = point_coordinates(env, subject, base, support)
    return (
        lo[2] < local[2] <= hi[2] + 0.005
        and np.linalg.norm(local[:2] - (lo[:2] + hi[:2]) / 2) < (hi[:2] - lo[:2]).min() / 2
        and min(rotated(env, label, (0, 0, 1))[2] for label in (subject, support)) >= 0.75
    )
