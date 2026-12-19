"""Gymnasium environment wrapping one EmbodiGrade task scene."""

from __future__ import annotations

import gc
from copy import deepcopy
from dataclasses import replace

import gymnasium as gym
import isaaclab.sim as sim_utils
import numpy as np
from gymnasium import spaces
from isaaclab_physx.physics import PhysxCfg

from eva_sim.content import OBJECTS, ROBOTS
from eva_sim.core import render
from eva_sim.core.runtime import EVASimRuntime
from eva_sim.core.seed import (
    DEFAULT_SIMULATION_SEED,
    configure_simulation_seed,
    normalize_simulation_seed,
)
from eva_sim.tasks.base import BaseTask, Scene, Task, ThirdPersonCameraConfig


class EvaSimEnv(gym.Env):
    """Own one simulator context and expose QPos actions and image observations.

    Args:
        task_name: Config name used for runtime metadata.
        task_item_index: Ordered task item index within the config.
        scene: Expanded scene with physical objects and explicit task semantics.
        robot_name: Registered robot name.
        control_hz: Policy control frequency in Hz.
        physics_freq: Physics simulation frequency in Hz; the per-control physics
            step count is ``round(physics_freq / control_hz)``.
        device: Physics device; auto selects GPU for deformables or liquids and CPU
            otherwise. None uses the Isaac default.
        render_mode: Unused Gym compatibility argument.
        third_person_camera: Whether to add the external whole-scene camera.
        third_person_config: Scene-render-only third-person camera settings.
        studio_rendering: Deprecated compatibility flag; environment comes from YAML.
        camera_observations: Whether to create and return RGB camera observations.
        render_steps: Whether every physics substep pumps the renderer.
        layout_index: Ordered configured layout constructed before PhysX initialization.
        render_on_reset: Whether initialization and resets return rendered images.
        simulation_seed: Process-wide simulation seed, fixed for this environment and its resets.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        task_name: str,
        task_item_index: int,
        scene: Scene,
        robot_name: str,
        control_hz: float,
        task_type: str = "configured",
        physics_freq: float = 60.0,
        device: str | None = "auto",
        render_mode: str | None = None,
        third_person_camera: bool = False,
        studio_rendering: bool = False,
        camera_observations: bool = True,
        third_person_config: ThirdPersonCameraConfig | None = None,
        render_steps: bool = True,
        camera_width: int | None = None,
        camera_height: int | None = None,
        render_profile: dict | None = None,
        simulation_seed: int | None = DEFAULT_SIMULATION_SEED,
        layout_index: int = 0,
        render_on_reset: bool = True,
    ) -> None:
        self.render_mode = render_mode
        self.task_name = task_name
        self.task_item_index = task_item_index
        self.layout_index = layout_index
        self._robot_name = robot_name
        self._task_type = task_type
        simulation_seed = normalize_simulation_seed(simulation_seed)
        super().reset(seed=simulation_seed)
        configure_simulation_seed(simulation_seed)
        if scene.layouts:
            scene = scene.select_layout(layout_index)
        if device == "auto":
            device = "cuda:0" if scene.requires_gpu_physics else "cpu"
        robot = ROBOTS.get(robot_name)
        self.scene = scene
        if (camera_width is None) != (camera_height is None):
            raise ValueError("camera_width and camera_height must be provided together")
        self.render_profile = deepcopy(render_profile or {})
        physics_freq = max(physics_freq, scene.physics_freq)
        decimation = max(1, round(physics_freq / control_hz))
        physics_dt = 1.0 / (control_hz * decimation)
        has_liquids = bool(scene.liquids)
        physics_cfg = PhysxCfg(
            enable_enhanced_determinism=True,
            enable_external_forces_every_iteration=scene.environment.get(
                "tgs_external_forces_every_iteration", False,
            ),
        )
        if has_liquids:
            physics_cfg.gpu_max_particle_contacts = 2**23
        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=physics_dt,
                render_interval=decimation,
                device="cpu" if has_liquids else device,
                use_fabric=not has_liquids,
                enable_scene_query_support=True,
                physics=physics_cfg,
                visualizer_cfgs=[],
                render=render.render_cfg(self.render_profile),
            )
        )
        task = BaseTask.make(
            scene,
            robot_name,
            task_type=task_type,
            task_item_index=task_item_index,
            camera_width=camera_width,
            camera_height=camera_height,
            third_person_camera=third_person_camera,
            third_person_config=third_person_config,
            studio_rendering=studio_rendering,
            camera_observations=camera_observations,
        )
        self.runtime = EVASimRuntime(
            sim,
            task,
            decimation=decimation,
            render_steps=render_steps,
            config_name=task_name,
            render_profile=self.render_profile,
            render_on_reset=render_on_reset,
            enhanced_determinism=True,
            simulation_seed=simulation_seed,
        )
        action_dim = task.robot.action_dim
        self.action_space = spaces.Box(-np.inf, np.inf, shape=(action_dim,), dtype=np.float32)
        image_spaces = {}
        for name in self.runtime.camera_names:
            if camera_width is not None:
                width, height = camera_width, camera_height
            elif name == "cam_third_person":
                width, height = robot.cameras[0].resolution
            else:
                width, height = robot.camera(name).resolution
            image_spaces[name] = spaces.Box(
                0, 255, shape=(height, width, 3), dtype=np.uint8
            )
        self.observation_space = spaces.Dict(
            {
                "qpos": spaces.Box(-np.inf, np.inf, shape=(action_dim,), dtype=np.float32),
                "images": spaces.Dict(image_spaces),
            }
        )
        self.action_space.seed(simulation_seed)
        self.observation_space.seed(simulation_seed)

    @property
    def prompt(self) -> str:
        """Natural-language instruction for this task scene."""
        return self.runtime.task.prompt

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Restore physical state, control targets, and task progress for this layout."""
        if seed is not None and normalize_simulation_seed(seed) != self.runtime.simulation_seed:
            raise ValueError(
                "Gym reset seed must equal the environment simulation_seed "
                f"({self.runtime.simulation_seed})"
            )
        super().reset(seed=self.runtime.simulation_seed)
        self.action_space.seed(self.runtime.simulation_seed)
        self.observation_space.seed(self.runtime.simulation_seed)
        observation = self.runtime.reset()
        return {
            "qpos": observation.qpos,
            "images": observation.images,
        }, {"prompt": self.prompt}

    def reset_scene(self, scene: Scene, task_item_index: int, layout_index: int) -> bool:
        """Reset compatible rigid scenes in place; return False when rebuilding is required.

        Poses, joint positions, group placement, and task semantics may change.
        Asset structure, physical properties, robot, and sensors must stay the same.
        Liquid and deformable scenes retain full reconstruction.
        """
        selected = scene.select_layout(layout_index) if scene.layouts else scene
        current = self.runtime.task.scene
        selected_robot = (
            selected.robot_config.arm if selected.robot_config is not None else self._robot_name
        )
        if (
            selected_robot != self._robot_name
            or current.robot_config != selected.robot_config
            or current.robot_base != selected.robot_base
            or current.environment != selected.environment
            or current.environment_objects != selected.environment_objects
            or current.physics_freq != selected.physics_freq
            or current.liquids
            or selected.liquids
            or len(current.objects) != len(selected.objects)
            or len(current.object_groups) != len(selected.object_groups)
        ):
            return False
        if any(OBJECTS.get(obj.asset_id).load_type == "deformable" for obj in current.entities):
            return False
        for old, new in zip(current.objects, selected.objects, strict=True):
            if (
                old.instance_id != new.instance_id
                or old.asset_id != new.asset_id
                or old.asset_path != new.asset_path
            ):
                return False
            if replace(old, pose=new.pose, joint_positions=new.joint_positions) != new:
                return False
        for old, new in zip(current.object_groups, selected.object_groups, strict=True):
            if replace(
                old,
                reference=new.reference,
                member_poses=new.member_poses,
                center=new.center,
                size=new.size,
                packing=new.packing,
            ) != new:
                return False
        task = self.runtime.task
        next_task = BaseTask.make(
            selected,
            task.robot,
            task_type=self._task_type,
            task_item_index=task_item_index,
            camera_width=task.camera_width,
            camera_height=task.camera_height,
            studio_rendering=task.studio_rendering,
            third_person_camera=task.third_person_camera,
            third_person_config=task.third_person_config,
            camera_observations=task.camera_observations,
        )
        if next_task.sensor_requirements != task.sensor_requirements:
            return False
        self.runtime.reset_task(next_task)
        self.scene = selected
        self.task_item_index = task_item_index
        self.layout_index = layout_index
        super().reset(seed=self.runtime.simulation_seed)
        self.action_space.seed(self.runtime.simulation_seed)
        self.observation_space.seed(self.runtime.simulation_seed)
        return True

    def step(self, action: np.ndarray):
        """Apply one absolute QPos action for ``decimation`` physics frames."""
        observation = self.runtime.step(np.asarray(action, dtype=np.float32))
        terminated = bool(observation.success)
        obs = {"qpos": observation.qpos, "images": observation.images}
        return obs, float(terminated), terminated, False, {"prompt": self.prompt}

    def render(self):
        """Return configured RGB camera frames as a name-to-image mapping."""
        return self.runtime.refresh_render()

    def close(self) -> None:
        """Tear down the render products and the process-wide simulation context."""
        # Order matches IsaacLab's own env.close(): destroy render products, stop the
        # sim so cameras detach their annotators on the STOP event, then drop the
        # context. Skipping stop() leaks annotators into replicator's process-global
        # texture table and the third rebuild fails with AnnotatorRegistryError.
        if self.runtime.camera_names:
            import omni.replicator.core as rep

            rep.vp_manager.destroy_hydra_textures("Replicator")
        self.runtime.sim.stop()
        del self.runtime
        # Release cyclic Python owners of native views before detaching PhysX.
        gc.collect()
        sim_utils.SimulationContext.clear_instance()


def register_task(
    task: Task,
    robot_name: str | None,
    physics_freq: float = 60.0,
    device: str | None = "auto",
    third_person_camera: bool = False,
    studio_rendering: bool = False,
    control_hz: float | None = None,
    camera_observations: bool = True,
    third_person_config: ThirdPersonCameraConfig | None = None,
    render_steps: bool = True,
    render_on_reset: bool = True,
    camera_width: int | None = None,
    camera_height: int | None = None,
    render_profile: dict | None = None,
    simulation_seed: int | None = DEFAULT_SIMULATION_SEED,
    task_item_indices: tuple[int, ...] | None = None,
) -> tuple[str, ...]:
    """Register every ordered scene of a task as a Gym environment.

    Args:
        task: Task containing ordered scenes.
        robot_name: Fallback registered robot for scenes without a YAML robot config;
            a scene's YAML arm takes precedence when present.
        physics_freq: Physics simulation frequency in Hz.
        device: Physics device; auto chooses per scene when its environment is created.
            None uses the Isaac default.
        third_person_camera: Whether to add the external whole-scene camera.
        third_person_config: Scene-render-only third-person camera settings.
        studio_rendering: Deprecated compatibility flag; environment comes from YAML.
        control_hz: Control and observation publication frequency, or the task default.
        camera_observations: Whether to create and return RGB camera observations.
        render_steps: Whether every physics substep pumps the renderer.
        render_on_reset: Whether initialization and resets return rendered images.
        camera_width: Shared RGB observation width override, or None for camera defaults.
        camera_height: Shared RGB observation height override, or None for camera defaults.
        render_profile: Runtime renderer and image-accumulation settings.
        simulation_seed: Single process-wide random seed recorded in metadata.
        task_item_indices: Original catalog indices in the same order as the selected scenes.

    Returns:
        Generated Gym IDs in task scene order.
    """
    ids = []
    resolved_control_hz = task.control_hz if control_hz is None else control_hz
    indices = range(len(task.scenes)) if task_item_indices is None else task_item_indices
    for task_item_index, scene in zip(indices, task.scenes, strict=True):
        selected_robot = (
            scene.robot_config.arm
            if scene.robot_config is not None
            else robot_name or "arx_x5_dual"
        )
        # Gym IDs allow "/" only as a namespace separator; task names are config paths.
        env_id = f"EvaSim-{task.name.replace('/', '.')}-{task_item_index:03d}-v0"
        if env_id in gym.registry:
            del gym.registry[env_id]
        gym.register(
            id=env_id,
            entry_point="eva_sim.tasks.env:EvaSimEnv",
            disable_env_checker=True,
            kwargs={
                "task_name": task.name,
                "task_item_index": task_item_index,
                "scene": scene,
                "robot_name": selected_robot,
                "control_hz": resolved_control_hz,
                "physics_freq": physics_freq,
                "device": device,
                "third_person_camera": third_person_camera,
                "studio_rendering": studio_rendering,
                "camera_observations": camera_observations,
                "third_person_config": third_person_config,
                "render_steps": render_steps,
                "render_on_reset": render_on_reset,
                "camera_width": camera_width,
                "camera_height": camera_height,
                "render_profile": render_profile,
                "simulation_seed": simulation_seed,
            },
        )
        ids.append(env_id)
    return tuple(ids)


__all__ = ["EvaSimEnv", "register_task"]
