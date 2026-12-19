"""Robot embodiments registered from packaged USD content."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[2] / "assets"


def _focal_from_hfov(hfov_deg: float, horizontal_aperture: float = 20.955) -> float:
    """Pinhole focal length in mm for a horizontal field of view.

    Args:
        hfov_deg: Horizontal field of view in degrees.
        horizontal_aperture: Sensor horizontal aperture in mm.

    Returns:
        Focal length in mm matching the given FOV and aperture.
    """
    return horizontal_aperture / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


@dataclass(frozen=True)
class CameraConfig:
    """One robot-mounted camera's physical and image configuration.

    Args:
        name: Stable policy-facing camera name.
        prim_name: Camera prim name created below its resolved parent.
        parent_arm: Robot arm instance that owns the camera, or None for a rig camera.
        mount_link: Parent-arm link that owns the camera, or None for a rig camera.
        offset_pos: Position relative to the camera mount frame, shape [3].
        offset_rot: ROS camera orientation in xyzw order, shape [4].
        focal_length: Pinhole focal length in millimeters.
        horizontal_aperture: Sensor horizontal aperture in millimeters.
        clipping_range: Near/far clipping planes in meters.
        vertical_aperture: Optional sensor vertical aperture in millimeters.
        resolution: Default RGB output resolution as width and height.
        blur: Gaussian blur radius in pixels.
        noise_std: Additive Gaussian noise standard deviation in pixel values.
        focus_distance: Focus distance in meters.
        f_stop: Lens f-stop; zero disables depth of field.
    """

    name: str
    prim_name: str
    parent_arm: str | None
    mount_link: str | None
    offset_pos: tuple[float, float, float]
    offset_rot: tuple[float, float, float, float]
    focal_length: float
    horizontal_aperture: float
    clipping_range: tuple[float, float]
    vertical_aperture: float | None = None
    resolution: tuple[int, int] = (640, 480)
    blur: float = 0.9
    noise_std: float = 0.35
    focus_distance: float = 1.0
    f_stop: float = 0.0


@dataclass(frozen=True)
class Arm:
    """One reusable standalone arm model backed by an articulation.

    Args:
        usd_path: Absolute path to the standalone arm USD.
        arm_joints: Ordered arm joint names.
        finger_joints: Ordered parallel-gripper finger joint names.
        finger_links: Ordered parallel-gripper rigid-body names.
        finger_prim_paths: Finger rigid-body prim paths relative to the spawned arm prim.
        eef_link: End-effector body name.
        default_qpos: Default arm joints followed by normalized gripper position.
        gripper_closed: Finger joint value at normalized command 0.
        gripper_open: Finger joint value at normalized command 1.
        articulation_root_prim_path: Optional articulation root relative to the
            spawned arm prim.
        torsional_patch_radius: Contact patch radius standing in for the flattened area
            of a deformed fingertip pad. It resists rotation about the contact normal and
            does not resist rocking about the pinch line.
        min_torsional_patch_radius: Lower bound on the contact patch radius, or None.
        compliant_contact_stiffness: Contact spring stiffness, or None for rigid contact.
        compliant_contact_damping: Contact spring damping, or None for rigid contact.
        Remaining fields: Complete rigid-body, articulation, material, and
            actuator settings applied whenever this arm model is instantiated.
    """

    usd_path: Path
    arm_joints: tuple[str, ...]
    finger_joints: tuple[str, str]
    finger_links: tuple[str, str]
    finger_prim_paths: tuple[str, str]
    eef_link: str
    default_qpos: tuple[float, ...]
    gripper_closed: float
    gripper_open: float
    disable_gravity: bool
    max_depenetration_velocity: float
    enabled_self_collisions: bool
    solver_position_iteration_count: int
    solver_velocity_iteration_count: int
    fix_root_link: bool
    static_friction: float
    dynamic_friction: float
    restitution: float
    friction_combine_mode: str
    arm_effort_limit: float
    arm_velocity_limit: float
    arm_stiffness: float | dict[str, float]
    arm_damping: float | dict[str, float]
    arm_armature: float
    gripper_effort_limit: float
    gripper_velocity_limit: float
    gripper_stiffness: float
    gripper_damping: float
    articulation_root_prim_path: str | None = None
    torsional_patch_radius: float | None = None
    min_torsional_patch_radius: float | None = None
    compliant_contact_stiffness: float | None = None
    compliant_contact_damping: float | None = None

    def __post_init__(self) -> None:
        if len(self.default_qpos) != self.action_dim:
            raise ValueError(
                f"Arm {self.usd_path.name!r} default_qpos must have {self.action_dim} values, "
                f"got {len(self.default_qpos)}"
            )
        gripper = self.default_qpos[-1]
        if not 0.0 <= gripper <= 1.0:
            raise ValueError(
                f"Arm {self.usd_path.name!r} default gripper QPos must be in [0, 1], got {gripper}"
            )

    @property
    def action_dim(self) -> int:
        """Policy QPos width for this arm and its normalized gripper."""
        return len(self.arm_joints) + 1


@dataclass(frozen=True)
class Robot:
    """Complete robot assembled from arm models and mounted cameras.

    Args:
        name: CLI and metadata identifier.
        arms: Ordered mapping from policy-facing instance name to arm model.
        arm_mounts: Per-arm pose relative to the shared robot rig frame.
        cameras: All rig-mounted and arm-mounted camera configurations.
        external_gripper_range: Closed/open values at the EVA Client boundary,
            or None when external QPos already uses normalized gripper commands.
    """

    name: str
    arms: dict[str, Arm]
    arm_mounts: dict[
        str,
        tuple[tuple[float, float, float], tuple[float, float, float, float]],
    ]
    cameras: tuple[CameraConfig, ...]
    external_gripper_range: tuple[float, float] | None

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError(f"Robot {self.name!r} must contain at least one arm")
        if self.arm_mounts.keys() != self.arms.keys():
            raise ValueError(
                f"Robot {self.name!r} arm_mounts must match arms: "
                f"{tuple(self.arm_mounts)} != {tuple(self.arms)}"
            )
        camera_names = [camera.name for camera in self.cameras]
        if len(camera_names) != len(set(camera_names)):
            raise ValueError(f"Robot {self.name!r} has duplicate cameras: {camera_names}")
        for camera in self.cameras:
            if camera.parent_arm is None and camera.mount_link is not None:
                raise ValueError(f"Rig camera {camera.name!r} cannot declare mount_link")
            if camera.parent_arm is not None:
                if camera.parent_arm not in self.arms:
                    raise ValueError(
                        f"Camera {camera.name!r} references unknown arm {camera.parent_arm!r}"
                    )
                if camera.mount_link is None:
                    raise ValueError(f"Arm camera {camera.name!r} requires mount_link")

    @property
    def action_dim(self) -> int:
        """Policy QPos width: arm joints and one gripper per arm."""
        return sum(arm.action_dim for arm in self.arms.values())

    @property
    def default_qpos(self) -> tuple[float, ...]:
        """Concatenated default QPos in arm declaration order."""
        return tuple(value for arm in self.arms.values() for value in arm.default_qpos)

    def camera(self, name: str) -> CameraConfig:
        """Return one mounted camera by its policy-facing name."""
        return next(camera for camera in self.cameras if camera.name == name)

    def resolved_camera_configs(
        self,
        resolution: tuple[int, int] | None = None,
    ) -> dict[str, dict[str, object]]:
        """Return JSON-safe mounted-camera configurations.

        Args:
            resolution: Optional shared width/height override.

        Returns:
            Camera configurations keyed by policy-facing camera name.
        """
        return {
            camera.name: {
                "prim_name": camera.prim_name,
                "parent_arm": camera.parent_arm,
                "mount_link": camera.mount_link,
                "offset_pos": list(camera.offset_pos),
                "offset_rot_xyzw": list(camera.offset_rot),
                "focal_length": camera.focal_length,
                "horizontal_aperture": camera.horizontal_aperture,
                "vertical_aperture": camera.vertical_aperture,
                "clipping_range": list(camera.clipping_range),
                "resolution": list(camera.resolution if resolution is None else resolution),
                "blur": camera.blur,
                "noise_std": camera.noise_std,
                "focus_distance": camera.focus_distance,
                "f_stop": camera.f_stop,
            }
            for camera in self.cameras
        }

    def _qpos_vector(self, qpos: np.ndarray) -> np.ndarray:
        vector = np.asarray(qpos, dtype=np.float32)
        if vector.shape != (self.action_dim,):
            raise ValueError(f"Expected QPos shape {(self.action_dim,)}, got {vector.shape}")
        return vector.copy()

    def external_to_runtime_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Convert external absolute QPos to normalized simulation commands.

        Args:
            qpos: Flat external QPos vector, shape [action_dim].

        Returns:
            Float32 copy with grippers normalized to [0, 1], shape [action_dim].
        """
        vector = self._qpos_vector(qpos)
        offset = 0
        for arm in self.arms.values():
            if self.external_gripper_range is not None:
                closed, opened = self.external_gripper_range
                index = offset + arm.action_dim - 1
                vector[index] = np.clip((vector[index] - closed) / (opened - closed), 0.0, 1.0)
            offset += arm.action_dim
        return vector

    def runtime_to_external_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Convert normalized simulation QPos to the external robot convention.

        Args:
            qpos: Flat runtime QPos vector, shape [action_dim].

        Returns:
            Float32 copy in the EVA Client gripper convention, shape [action_dim].
        """
        vector = self._qpos_vector(qpos)
        offset = 0
        for arm in self.arms.values():
            if self.external_gripper_range is not None:
                closed, opened = self.external_gripper_range
                index = offset + arm.action_dim - 1
                vector[index] = closed + vector[index] * (opened - closed)
            offset += arm.action_dim
        return vector

    def split_qpos(self, qpos: np.ndarray) -> dict[str, np.ndarray]:
        """Split flat QPos into copies keyed by declared arm names.

        Args:
            qpos: Flat QPos vector, shape [action_dim].

        Returns:
            Arm-name to float32 QPos segment mapping.
        """
        vector = self._qpos_vector(qpos)
        groups = {}
        offset = 0
        for name, arm in self.arms.items():
            width = arm.action_dim
            groups[name] = vector[offset : offset + width].copy()
            offset += width
        return groups


ARX_X5_HIGH_CAMERA = CameraConfig(
    name="cam_high",
    prim_name="CamHigh",
    parent_arm=None,
    mount_link=None,
    offset_pos=(0.0, 0.0, 0.7),
    offset_rot=(0.6830127, -0.6830127, 0.1830127, -0.1830127),
    focal_length=15.8,
    horizontal_aperture=20.955,
    clipping_range=(0.02, 20.0),
)
ARX_X5_LEFT_WRIST_CAMERA = CameraConfig(
    name="cam_left_wrist",
    prim_name="CamLeftWrist",
    parent_arm="left_arm",
    mount_link="camera",
    offset_pos=(0.001, 0.0, 0.0),
    offset_rot=(0.5, -0.5, 0.5, -0.5),
    focal_length=_focal_from_hfov(87.0),
    horizontal_aperture=20.955,
    clipping_range=(0.01, 20.0),
)
ARX_X5_RIGHT_WRIST_CAMERA = CameraConfig(
    name="cam_right_wrist",
    prim_name="CamRightWrist",
    parent_arm="right_arm",
    mount_link="camera",
    offset_pos=(0.001, 0.0, 0.0),
    offset_rot=(0.5, -0.5, 0.5, -0.5),
    focal_length=_focal_from_hfov(87.0),
    horizontal_aperture=20.955,
    clipping_range=(0.01, 20.0),
)

ARX_X5_ARM = Arm(
    usd_path=ASSET_DIR / "robots" / "arx_x5" / "ARX_D405.usda",
    arm_joints=tuple(f"joint{i}" for i in range(1, 7)),
    finger_joints=("joint7", "joint8"),
    finger_links=("link7", "link8"),
    finger_prim_paths=("link7", "link8"),
    eef_link="link6",
    default_qpos=(0.0, 1.58, 0.49, 1.15, 0.0, 0.0, 1.0),
    gripper_closed=0.0,
    gripper_open=0.044,
    disable_gravity=True,
    max_depenetration_velocity=5.0,
    enabled_self_collisions=False,
    solver_position_iteration_count=8,
    solver_velocity_iteration_count=0,
    fix_root_link=True,
    static_friction=4.0,
    dynamic_friction=4.0,
    restitution=0.0,
    friction_combine_mode="max",
    arm_effort_limit=100.0,
    arm_velocity_limit=5.0,
    arm_stiffness=4400.0,
    arm_damping=40.0,
    arm_armature=0.01,
    gripper_effort_limit=100.0,
    gripper_velocity_limit=1.0,
    gripper_stiffness=2300.0,
    gripper_damping=100.0,
)

ARX_X5_DUAL = Robot(
    name="arx_x5_dual",
    arms={"left_arm": ARX_X5_ARM, "right_arm": ARX_X5_ARM},
    arm_mounts={
        "left_arm": ((0.0, 0.305, 0.0), (0.0, 0.0, 0.0, 1.0)),
        "right_arm": ((0.0, -0.305, 0.0), (0.0, 0.0, 0.0, 1.0)),
    },
    cameras=(ARX_X5_HIGH_CAMERA, ARX_X5_LEFT_WRIST_CAMERA, ARX_X5_RIGHT_WRIST_CAMERA),
    external_gripper_range=None,
)

I2RT_YAM_HIGH_CAMERA = CameraConfig(
    name="cam_high",
    prim_name="CamHigh",
    parent_arm=None,
    mount_link=None,
    offset_pos=(0.07000000, 0.00000000, 0.74000000),
    offset_rot=(0.694115238, -0.694115238, 0.1349223345, -0.1349223345),
    focal_length=_focal_from_hfov(79.0),
    horizontal_aperture=20.955,
    clipping_range=(0.02, 20.0),
)
I2RT_YAM_LEFT_WRIST_CAMERA = CameraConfig(
    name="cam_left_wrist",
    prim_name="CamLeftWrist",
    parent_arm="left_arm",
    mount_link="Geometry/base/link1/link2/link3/link4/link5/gripper",
    offset_pos=(-0.07043498, 0.0, -0.07700593),
    offset_rot=(0.69034445, 0.69034502, 0.15304822, 0.15305076),
    focal_length=_focal_from_hfov(94.0),
    horizontal_aperture=20.955,
    clipping_range=(0.001, 20.0),
)
I2RT_YAM_RIGHT_WRIST_CAMERA = CameraConfig(
    name="cam_right_wrist",
    prim_name="CamRightWrist",
    parent_arm="right_arm",
    mount_link="Geometry/base/link1/link2/link3/link4/link5/gripper",
    offset_pos=(-0.07043498, 0.0, -0.07700593),
    offset_rot=(0.69034445, 0.69034502, 0.15304822, 0.15305076),
    focal_length=_focal_from_hfov(94.0),
    horizontal_aperture=20.955,
    clipping_range=(0.001, 20.0),
)

I2RT_YAM_ARM = Arm(
    usd_path=ASSET_DIR / "robots" / "i2rt_yam" / "yam_v1.usd",
    arm_joints=tuple(f"joint{i}" for i in range(1, 7)),
    finger_joints=("joint7", "joint8"),
    finger_links=("tip_left", "tip_right"),
    finger_prim_paths=(
        "Geometry/base/link1/link2/link3/link4/link5/gripper/tip_left",
        "Geometry/base/link1/link2/link3/link4/link5/gripper/tip_right",
    ),
    eef_link="gripper",
    default_qpos=(0.0, 1.58, 0.49, 1.15, 0.0, 0.0, 1.0),
    gripper_closed=0.0,
    gripper_open=-0.04695,
    disable_gravity=True,
    max_depenetration_velocity=5.0,
    enabled_self_collisions=False,
    solver_position_iteration_count=8,
    solver_velocity_iteration_count=0,
    fix_root_link=False,
    # Matches the friction and combine mode of the asset's own gripper_pad material, so the
    # contact-patch and compliant-contact approximations are the only delta against it.
    static_friction=1.5,
    dynamic_friction=1.2,
    restitution=0.0,
    friction_combine_mode="average",
    arm_effort_limit=100.0,
    arm_velocity_limit=5.0,
    arm_stiffness={
        "joint1": 1120.0,
        "joint2": 4400.0,
        "joint3": 2400.0,
        "joint4": 600.0,
        "joint5": 560.0,
        "joint6": 500.0,
    },
    arm_damping={
        "joint1": 63.0,
        "joint2": 90.0,
        "joint3": 126.0,
        "joint4": 84.0,
        "joint5": 108.0,
        "joint6": 72.0,
    },
    arm_armature=0.01,
    gripper_effort_limit=10.0,
    gripper_velocity_limit=1.0,
    gripper_stiffness=2000.0,
    gripper_damping=150.0,
    articulation_root_prim_path="/Geometry",
)

I2RT_YAM_DUAL = Robot(
    name="i2rt_yam_dual",
    arms={"left_arm": I2RT_YAM_ARM, "right_arm": I2RT_YAM_ARM},
    arm_mounts={
        "left_arm": ((0.0, 0.305, 0.0), (0.0, 0.0, 0.0, 1.0)),
        "right_arm": ((0.0, -0.305, 0.0), (0.0, 0.0, 0.0, 1.0)),
    },
    cameras=(
        I2RT_YAM_HIGH_CAMERA,
        I2RT_YAM_LEFT_WRIST_CAMERA,
        I2RT_YAM_RIGHT_WRIST_CAMERA,
    ),
    external_gripper_range=None,
)


# C05 uses conservative contact recovery and extra solving for its finger constraints.
I2RT_YAM_DUAL_C05 = replace(
    I2RT_YAM_DUAL,
    name="i2rt_yam_dual_c05",
    arms={
        name: replace(
            arm,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=8,
            max_depenetration_velocity=0.25,
            gripper_velocity_limit=0.1,
        )
        for name, arm in I2RT_YAM_DUAL.arms.items()
    },
)


class RobotRegistry:
    """Registry of packaged robot embodiments, keyed by name."""

    def __init__(self, robots: tuple[Robot, ...]) -> None:
        self._robots = {robot.name: robot for robot in robots}

    @property
    def names(self) -> tuple[str, ...]:
        """Registered robot names in declaration order."""
        return tuple(self._robots)

    def get(self, name: str) -> Robot:
        """Return a registered robot by name, verifying its USD asset exists."""
        if name not in self._robots:
            raise ValueError(f"Unknown robot {name!r}; choose from {sorted(self._robots)}")
        robot = self._robots[name]
        for arm in robot.arms.values():
            if not arm.usd_path.is_file():
                raise FileNotFoundError(f"Robot asset is missing: {arm.usd_path}")
        return robot


ROBOTS = RobotRegistry((ARX_X5_DUAL, I2RT_YAM_DUAL, I2RT_YAM_DUAL_C05))


__all__ = ["ROBOTS", "Arm", "CameraConfig", "Robot", "RobotRegistry"]
