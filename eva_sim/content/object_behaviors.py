"""Asset-specific behaviors evaluated during simulation updates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene


@dataclass(frozen=True)
class SensorRequirement:
    """A logical contact sensor requested by an authored object behavior."""

    name: str
    source: str
    filter_objects: tuple[str, ...] = ()


def wipe_surface_sensor_requirements(
    entity_name: str, params: dict
) -> tuple[SensorRequirement, ...]:
    """Declare the tool-to-board contact sensor used by a wipe surface."""
    if not params:
        return ()
    return (
        SensorRequirement(
            name=f"wipe_{entity_name}_surface",
            source=params["tool"],
            filter_objects=(entity_name,),
        ),
    )

COOKER_BUTTON_PRESS_M = -0.0025
COOKER_BUTTON_RELEASE_M = -0.0007
COOKER_LID_CLOSED_RAD = 0.05236


@dataclass
class WipeSurfaceState:
    """Ink and contact state owned by one whiteboard scene entity."""

    samples: torch.Tensor
    covered: torch.Tensor
    ink_width: float
    ink_offset: torch.Tensor
    placement_seed: int
    ink: object
    contact_force: float
    normal_cosine: float
    wiping_contact: bool
    pad_position: torch.Tensor
    tool: str
    pad_center: torch.Tensor
    pad_size: torch.Tensor
    surface_tolerance: float
    contact_threshold: float
    minimum_pad_normal_cosine: float
    sensor_name: str


def _entity_root_pose(
    scene: InteractiveScene, entity_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read one entity root pose in world coordinates and XYZW order."""
    entity = scene[entity_name]
    data = entity.data
    return data.root_pos_w.torch[0], data.root_quat_w.torch[0]


def _rotate_vector(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate an XYZ vector using an XYZW quaternion."""
    xyz, vector = torch.broadcast_tensors(quaternion[..., :3], vector)
    cross = 2.0 * torch.linalg.cross(xyz, vector)
    return vector + quaternion[..., 3:] * cross + torch.linalg.cross(xyz, cross)


def _sample_ink_polyline(polyline: torch.Tensor, ink_width: float) -> torch.Tensor:
    """Sample each polyline segment densely enough for the marker width."""
    segments = []
    for start, end in zip(polyline[:-1], polyline[1:], strict=True):
        count = max(1, math.ceil(float(torch.linalg.vector_norm(end - start)) / (ink_width / 2)))
        fraction = torch.arange(count, dtype=polyline.dtype) / count
        segments.append(start + fraction[:, None] * (end - start))
    return torch.cat(segments)


def _create_wipe_ink(scene: InteractiveScene, entity_name: str, state: WipeSurfaceState):
    """Create the point-instanced marker representation on the current environment."""
    from pxr import Gf, UsdGeom

    path = f"{scene.env_prim_paths[0]}/WipeInk_{entity_name}"
    ink = UsdGeom.PointInstancer.Define(scene.stage, path)
    dot = UsdGeom.Sphere.Define(scene.stage, f"{path}/InkDot")
    dot.CreateRadiusAttr(1.0)
    dot.CreateDisplayColorAttr([(0.008, 0.009, 0.012)])
    ink.CreatePrototypesRel().SetTargets([dot.GetPath()])
    ink.CreateProtoIndicesAttr([0] * len(state.samples))
    ink.CreateIdsAttr(list(range(len(state.samples))))
    ink.CreateScalesAttr(
        [Gf.Vec3f(state.ink_width / 2, state.ink_width / 2, 0.00008)]
        * len(state.samples)
    )
    ink.CreateInvisibleIdsAttr([])
    return ink


def _sync_wipe_ink(scene: InteractiveScene, entity_name: str, state: WipeSurfaceState) -> None:
    """Synchronize marker positions and orientation with the whiteboard pose."""
    from pxr import Gf

    position, quaternion = _entity_root_pose(scene, entity_name)
    points = _rotate_vector(quaternion, state.samples) + position
    state.ink.GetPositionsAttr().Set(points.detach().cpu().tolist())
    rotation = quaternion.detach().cpu().tolist()
    state.ink.CreateOrientationsAttr(
        [Gf.Quath(rotation[3], Gf.Vec3h(*rotation[:3]))] * len(state.samples)
    )


def _contact_force(scene: InteractiveScene, sensor_name: str) -> float:
    """Read the largest magnitude reported by a contact sensor."""
    data = scene[sensor_name].data
    forces = (
        data.force_matrix_w.torch[0]
        if data.force_matrix_w is not None
        else data.net_forces_w.torch[0]
    )
    return float(torch.linalg.vector_norm(forces, dim=-1).max())


def create_wipe_surface_state(
    scene: InteractiveScene, entity_name: str, params: dict, layout_index: int
) -> WipeSurfaceState | None:
    """Create whiteboard-local marker samples and their USD visual state.

    Args:
        scene: Initialized scene containing the whiteboard entity.
        entity_name: Whiteboard instance name.
        params: Ink geometry, contiguous zero-based offsets, and tool settings.
        layout_index: Layout ordinal cycled through the authored ink offsets.

    Returns:
        State with samples shaped [N, 3] and coverage shaped [N], or None when
        the entity has no behavior parameters.
    """
    if not params:
        return None
    position, _ = _entity_root_pose(scene, entity_name)
    polyline = torch.as_tensor(params["ink_polyline"], dtype=torch.float32)
    ink_width = float(params["ink_width_m"])
    raw_offsets = params["ink_offsets_m"]
    offsets = {
        int(seed): torch.as_tensor(offset, dtype=torch.float32)
        for seed, offset in raw_offsets.items()
    }
    placement_seed = int(layout_index) % len(offsets)
    ink_offset = torch.cat((offsets[placement_seed], torch.zeros(1)))
    samples = _sample_ink_polyline(polyline, ink_width) + ink_offset
    surface = torch.as_tensor(params["writing_surface_bounds_m"], dtype=torch.float32)
    offset_values = torch.stack(tuple(offsets.values()))
    lower = offset_values + polyline[:, :2].amin(dim=0) - ink_width / 2
    upper = offset_values + polyline[:, :2].amax(dim=0) + ink_width / 2
    if bool((lower < surface[0]).any() or (upper > surface[1]).any()):
        raise ValueError("Every saved ink layout must fit on the writing surface")
    state = WipeSurfaceState(
        samples=samples.to(position),
        covered=torch.zeros(len(samples), dtype=torch.bool, device=position.device),
        ink_width=ink_width,
        ink_offset=ink_offset.to(position),
        placement_seed=placement_seed,
        ink=None,
        contact_force=0.0,
        normal_cosine=0.0,
        wiping_contact=False,
        pad_position=torch.zeros(3, dtype=position.dtype, device=position.device),
        tool=str(params["tool"]),
        pad_center=torch.as_tensor(
            params["pad_center"], dtype=position.dtype, device=position.device
        ),
        pad_size=torch.as_tensor(
            params["pad_size"], dtype=position.dtype, device=position.device
        ),
        surface_tolerance=float(params["surface_tolerance_m"]),
        contact_threshold=float(params["tool_contact_threshold_n"]),
        minimum_pad_normal_cosine=float(params["minimum_pad_normal_cosine"]),
        sensor_name=f"wipe_{entity_name}_surface",
    )
    state.ink = _create_wipe_ink(scene, entity_name, state)
    _sync_wipe_ink(scene, entity_name, state)
    return state


def update_wipe_surface(scene: InteractiveScene, entity_name: str, dt: float) -> None:
    """Erase marker samples from contact, then synchronize their USD representation."""
    entity = scene[entity_name]
    state: WipeSurfaceState = entity.eva_state
    if state is None:
        return
    if dt > 0:
        board_position, board_quaternion = _entity_root_pose(scene, entity_name)
        tool_position, tool_quaternion = _entity_root_pose(scene, state.tool)
        inverse_tool = tool_quaternion.clone()
        inverse_tool[:3] *= -1
        inverse_board = board_quaternion.clone()
        inverse_board[:3] *= -1
        pad_world = _rotate_vector(tool_quaternion, state.pad_center) + tool_position
        state.pad_position = _rotate_vector(
            inverse_board, pad_world - board_position
        )
        tool_normal = _rotate_vector(tool_quaternion, tool_position.new_tensor([0.0, 0.0, 1.0]))
        board_normal = _rotate_vector(board_quaternion, board_position.new_tensor([0.0, 0.0, 1.0]))
        state.contact_force = _contact_force(scene, state.sensor_name)
        state.normal_cosine = float(torch.dot(tool_normal, board_normal))
        world_samples = _rotate_vector(board_quaternion, state.samples) + board_position
        tool_samples = _rotate_vector(inverse_tool, world_samples - tool_position)
        delta = tool_samples - state.pad_center
        footprint = (
            (delta[:, :2].abs() <= state.pad_size / 2).all(dim=-1)
            & (delta[:, 2].abs() <= state.surface_tolerance)
        )
        state.wiping_contact = bool(
            state.contact_force > state.contact_threshold
            and state.normal_cosine >= state.minimum_pad_normal_cosine
            and footprint.any()
        )
        if state.wiping_contact:
            newly_covered = footprint & ~state.covered
            state.covered |= footprint
            if bool(newly_covered.any()):
                state.ink.GetInvisibleIdsAttr().Set(
                    state.covered.nonzero(as_tuple=False)[:, 0].cpu().tolist()
                )
    _sync_wipe_ink(scene, entity_name, state)


@dataclass
class CookerState:
    """Per-environment C05 cooker latch state and instance-local indicator handles."""

    button_id: int
    lid_id: int
    pressed: torch.Tensor
    is_on: torch.Tensor
    diffuse: tuple
    emission: tuple
    displayed: list[bool | None]


def create_cooker_state(
    scene: InteractiveScene, entity_name: str, params: dict, layout_index: int
) -> CookerState:
    """Initialize an unpowered cooker without counting an already held button."""
    del params, layout_index
    entity = scene[entity_name]
    button_id = entity.joint_names.index("start_button_slide")
    lid_id = entity.joint_names.index("lid_hinge")
    position = entity.data.joint_pos.torch[:, button_id]
    diffuse, emission = [], []
    for root in entity.root_view.prim_paths:
        shader = scene.stage.GetPrimAtPath(f"{root}/_materials/cooking_indicator/Principled_BSDF")
        if not shader:
            raise ValueError(f"Missing C05 cooker indicator under {root}")
        diffuse.append(shader.GetAttribute("inputs:diffuseColor"))
        emission.append(shader.GetAttribute("inputs:emissiveColor"))
    return CookerState(
        button_id, lid_id, (position < COOKER_BUTTON_RELEASE_M).clone(),
        torch.zeros_like(position, dtype=torch.bool),
        tuple(diffuse), tuple(emission), [None] * len(diffuse),
    )


def update_cooker(scene: InteractiveScene, entity_name: str, dt: float) -> None:
    """Latch physical button edges and update the light, with a closed-lid interlock."""
    entity = scene[entity_name]
    state: CookerState = entity.eva_state
    position = entity.data.joint_pos.torch[:, state.button_id]
    closed = entity.data.joint_pos.torch[:, state.lid_id].abs() <= COOKER_LID_CLOSED_RAD
    if dt > 0:
        edge = ~state.pressed & (position <= COOKER_BUTTON_PRESS_M)
        state.is_on.logical_xor_(edge & closed)
        state.is_on.logical_and_(closed)
        state.pressed.copy_(
            torch.where(
                state.pressed, position < COOKER_BUTTON_RELEASE_M, position <= COOKER_BUTTON_PRESS_M
            )
        )
    for index, on in enumerate(state.is_on.detach().cpu().tolist()):
        if state.displayed[index] != on:
            state.diffuse[index].Set((1.0, 0.22, 0.015) if on else (0.055, 0.009, 0.002))
            state.emission[index].Set((3.0, 0.3, 0.015) if on else (0.0, 0.0, 0.0))
            state.displayed[index] = on


ROCKER_SWITCH_HYSTERESIS_RAD = float(np.deg2rad(2.0))


@dataclass
class RockerSwitchState:
    """Per-environment detent state for a bistable rocker-switch panel."""

    joint_ids: list[int]
    lower: torch.Tensor
    upper: torch.Tensor
    midpoint: torch.Tensor
    upper_selected: torch.Tensor


def create_rocker_switch_state(
    scene: InteractiveScene, entity_name: str, params: dict, layout_index: int
) -> RockerSwitchState:
    """Select each rocker detent from its current position and actual limits."""
    del params, layout_index
    entity = scene[entity_name]
    joint_ids = [
        index
        for index, name in enumerate(entity.joint_names)
        if name.endswith("_rocker_hinge")
    ]
    limits = entity.data.joint_pos_limits.torch[:, joint_ids, :]
    lower = limits[..., 0].clone()
    upper = limits[..., 1].clone()
    midpoint = (lower + upper) * 0.5
    position = entity.data.joint_pos.torch[:, joint_ids]
    return RockerSwitchState(
        joint_ids=joint_ids,
        lower=lower,
        upper=upper,
        midpoint=midpoint,
        upper_selected=(position >= midpoint).clone(),
    )


def update_rocker_switch(scene: InteractiveScene, entity_name: str, dt: float) -> None:
    """Hold each rocker at its selected limit and switch only past its hysteresis band."""
    entity = scene[entity_name]
    state: RockerSwitchState = entity.eva_state
    position = entity.data.joint_pos.torch[:, state.joint_ids]
    if dt > 0:
        state.upper_selected.copy_(
            torch.where(
                state.upper_selected,
                position > state.midpoint - ROCKER_SWITCH_HYSTERESIS_RAD,
                position >= state.midpoint + ROCKER_SWITCH_HYSTERESIS_RAD,
            )
        )
    target = torch.where(state.upper_selected, state.upper, state.lower)
    entity.set_joint_position_target_index(target=target, joint_ids=state.joint_ids)
