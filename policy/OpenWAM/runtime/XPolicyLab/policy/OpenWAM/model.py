"""XPolicyLab adapter for the OpenWAM RoboDojo EEF policy.

XPolicyLab supplies RGB arrays and ``wxyz`` EEF poses. RoboDojo ARX-X5 poses
use the world frame. Dual-YAM and physical ARX-X5 poses use each arm's base frame.
OpenWAM consumes per-arm-base poses, rot6d rotations, and an 80-D unified
model space.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .eval_checkpoint import (
    EPOCH_PROTOCOL,
    FULL_COMMAND_TARGET,
    PROMPTFIX_EPOCH_PROTOCOL,
    REAL_V14_PROTOCOL,
    is_none_like as _none_like,
    resolve_native_checkpoint_directory,
    select_evaluation_checkpoint,
)


def _as_int(value: Any, default: int) -> int:
    return default if _none_like(value) else int(value)


def _as_bool(value: Any, default: bool = False) -> bool:
    if _none_like(value):
        return default
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}")


def _dtype(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "no": torch.float32,
    }
    if key not in mapping:
        raise ValueError(
            f"Unsupported model dtype {name!r}; choose bf16, fp16, or fp32"
        )
    return mapping[key]


def _rgb_pil(
    value: Any, camera: str, *, input_color_order: str = "rgb"
) -> Image.Image:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{camera} must be an RGB HWC image, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if input_color_order == "bgr":
        # Only for a checkpoint verified to have trained on RGB arrays encoded
        # with cv2.imencode and later decoded by the native PIL dataloader.
        # XPolicyLab still supplies RGB; reproduce that checkpoint's input.
        image = image[..., ::-1]
    elif input_color_order != "rgb":
        raise ValueError(f"Unsupported input_color_order {input_color_order!r}")
    return Image.fromarray(np.ascontiguousarray(image), mode="RGB")


def _instruction(obs: dict, fallback: str) -> str:
    value = obs.get("task_instruction")
    if value is None:
        value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if hasattr(value, "item"):
        value = value.item()
    text = "" if value is None else str(value).strip()
    return text or fallback


def _enable_native_arx_real(source: Path) -> None:
    from openwam.dataloader import robodojo, robodojo_contract

    for module in (robodojo, robodojo_contract):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise ValueError(f"OpenWAM imported {module.__name__} outside the selected native source")
    frame = robodojo_contract.robodojo_real_frame_contract("arx_x5")
    if (
        frame["source_frame"] != "per_arm_robot_base_position_and_orientation_wxyz"
        or frame["target_frame"] != "per_arm_robot_base"
        or frame["pose_transform"] != "identity_before_quaternion_to_rot6d"
    ):
        raise ValueError("Native ARX-X5 real coordinate contract changed")

    def metadata_identity(embodiment):
        if embodiment != "arx_x5":
            raise ValueError("The physical robot metadata must identify an ARX-X5")
        return "metadata-only:arx_x5:real-v14:per-arm-base_link:link6:metre:wxyz"

    # Match the physical ARX-X5 training metadata in this isolated policy server.
    robodojo.real_frame_contract_fingerprint = metadata_identity


class Model(ModelTemplate):
    """Serve one self-contained OpenWAM checkpoint through XPolicyLab."""

    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.action_type = str(self.model_cfg["action_type"])
        self.env_cfg_type = str(self.model_cfg["env_cfg_type"])
        self.real_v14 = self.model_cfg.get("checkpoint_protocol") == REAL_V14_PROTOCOL
        if self.action_type != "ee":
            raise ValueError(
                "OpenWAM RoboDojo uses EEF actions; launch with action_type=ee"
            )
        if self.env_cfg_type not in {"arx_x5", "dual_yam"}:
            raise ValueError(
                "This OpenWAM RoboDojo adapter requires arx_x5 or dual_yam"
            )
        self.full_command_target = str(self.model_cfg.get("full_command_target") or "next_state")
        if self.full_command_target not in {"next_state", FULL_COMMAND_TARGET}:
            raise ValueError("full_command_target must be next_state or dual_yam_full_command_v1")
        if self.full_command_target == FULL_COMMAND_TARGET and not self.real_v14:
            if self.env_cfg_type != "dual_yam":
                raise ValueError("full-command inference is explicitly scoped to dual_yam")
            if os.environ.get("OPENWAM_IDENTITY_MODE") != "metadata":
                raise ValueError("full-command inference requires OPENWAM_IDENTITY_MODE=metadata")
        self.input_color_order = str(
            self.model_cfg.get("input_color_order") or "rgb"
        ).strip().lower()
        if self.input_color_order not in {"rgb", "bgr"}:
            raise ValueError(
                "input_color_order must be rgb or bgr, got "
                f"{self.input_color_order!r}"
            )

        # Robot cardinality and gripper dimensions come from XPolicyLab's
        # canonical robot-info source. Pose width (xyz + wxyz) is the fixed
        # RoboDojo EEF representation rather than a joint dimension.
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        if len(self.robot_action_dim_info["arm_dim"]) != 2:
            raise ValueError("OpenWAM RoboDojo requires a dual-arm env_cfg")
        if list(self.robot_action_dim_info["ee_dim"]) != [1, 1]:
            raise ValueError(
                "OpenWAM RoboDojo expects one gripper value per arm, got "
                f"{self.robot_action_dim_info['ee_dim']}"
            )

        self.source_root = (
            Path(str(self.model_cfg["source_root"])).expanduser().resolve()
        )
        self.checkpoint_dir = resolve_native_checkpoint_directory(self.model_cfg)
        stats_value = self.model_cfg.get("normalization_stats_path")
        self.normalization_stats_path = (
            self.checkpoint_dir / "normalization_stats.npy"
            if _none_like(stats_value)
            else Path(str(stats_value)).expanduser().resolve()
        )
        if not (self.source_root / "openwam").is_dir():
            raise FileNotFoundError(
                f"OpenWAM source package not found under {self.source_root}"
            )
        if not (self.checkpoint_dir / "config.yaml").is_file():
            raise FileNotFoundError(
                f"OpenWAM checkpoint config not found in {self.checkpoint_dir}"
            )
        if not any(self.checkpoint_dir.glob("checkpoint_step_*.safetensors")):
            raise FileNotFoundError(
                f"OpenWAM weights not found in {self.checkpoint_dir}; expected "
                "checkpoint_step_<N>.safetensors"
            )
        if not self.normalization_stats_path.is_file():
            raise FileNotFoundError(
                f"OpenWAM normalization stats not found: {self.normalization_stats_path}. "
                "Use the normalization_stats.npy saved with the trained checkpoint."
            )
        selection = select_evaluation_checkpoint(
            self.model_cfg, self.checkpoint_dir, self.normalization_stats_path, self.source_root,
        )
        self.checkpoint_weights_path = Path(selection["weights"]) if selection is not None else None
        source_text = str(self.source_root)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)

        self.default_instruction = str(
            self.model_cfg.get("default_instruction") or "follow the instruction"
        )
        self.seed = _as_int(self.model_cfg.get("seed"), 0)
        self.action_num_frames = _as_int(self.model_cfg.get("action_num_frames"), 33)
        self.video_num_frames = _as_int(self.model_cfg.get("video_num_frames"), 9)
        self.replan_steps = _as_int(
            self.model_cfg.get("replan_steps"), self.action_num_frames - 1
        )
        if self.action_num_frames < 2:
            raise ValueError("action_num_frames must be at least 2")
        if not 1 <= self.replan_steps <= self.action_num_frames - 1:
            raise ValueError(
                "replan_steps must be within the generated action horizon: "
                f"got {self.replan_steps}, horizon={self.action_num_frames - 1}"
            )
        if self.real_v14 and (self.action_num_frames, self.video_num_frames, self.replan_steps) != (33, 9, 10):
            raise ValueError("OpenWAM on the physical ARX-X5 uses a 32-action horizon and returns 10 actions")

        device_name = str(self.model_cfg.get("device") or "cuda:0")
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "OpenWAM evaluation requires CUDA, but CUDA is unavailable"
            )
        self.device = torch.device(device_name)
        self.model_dtype = _dtype(str(self.model_cfg.get("mixed_precision") or "bf16"))
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        torch.set_float32_matmul_precision("high")

        self._load_model()
        self.last_obs: dict | None = None
        self._batch_obs: dict[int, dict] = {}
        print(
            "[OpenWAM] initialized "
            f"checkpoint={self.checkpoint_weights_path or self.checkpoint_dir} "
            f"stats={self.normalization_stats_path} "
            f"device={self.device} dtype={self.model_dtype} "
            f"input_color_order={self.input_color_order} "
            f"action_horizon={self.action_num_frames - 1} replan_steps={self.replan_steps}",
            flush=True,
        )

    def _load_model(self) -> None:
        if self.real_v14:
            _enable_native_arx_real(self.source_root)
        elif self.env_cfg_type == "dual_yam":
            from .sft.native_real import enable_dual_yam_real

            enable_dual_yam_real()
        from omegaconf import OmegaConf, open_dict
        from openwam.dataloader.transforms.normalize import (
            Normalizer,
            YAML_TO_NORM_MODE,
            load_mode_stats,
        )
        from openwam.dataloader.utils.unify_action import UNIFY_DIM, parse_unify_spec
        from openwam.deploy.engine import JointInferenceEngine
        from openwam.deploy.model_loader import _UnifyAwareNormalizer
        from openwam.deploy.obs_preprocess import ObsPreprocessor
        from openwam.train.utils.ckpt_model_loader import (
            build_architecture_from_ckpt_dir,
        )

        _, architecture, cfg = build_architecture_from_ckpt_dir(
            str(self.checkpoint_weights_path or self.checkpoint_dir), weights_required=True
        )

        # The foundation checkpoint stores a pretraining-mixture dataloader.
        # Bind the exact raw EEF20 and multiview contracts from robodojo.yaml.
        dataloader_cfg = OmegaConf.create(
            {
                "type": "robodojo",
                "variant": "real" if self.real_v14 or self.env_cfg_type == "dual_yam" else "sim",
                "embodiment": self.env_cfg_type,
                "action_mode": "eef",
                "unify_action": True,
                "unify_action_map": ["0-9", "34-43"],
                "unify_state_map": None,
                "normalize_mode": "min-max",
                "num_frames": self.action_num_frames,
                "video_stride": 4,
                "height": _as_int(self.model_cfg.get("height"), 384),
                "width": _as_int(self.model_cfg.get("width"), 320),
                "multiview": True,
                "camera_layout": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
            }
        )
        inference_cfg = OmegaConf.create(
            {
                "denoise_steps": _as_int(self.model_cfg.get("denoise_steps"), 10),
                "denoise_mode": "sync",
                "lead_modality": "video",
                "variance_shift_alpha": 1.0,
                "linear_offset": 0.0,
                "inference_mode": "sync",
                "inference_horizon": self.replan_steps,
                "inference_delay_steps": None,
                "num_frames": self.action_num_frames,
                "video_num_frames": self.video_num_frames,
                "height": dataloader_cfg.height,
                "width": dataloader_cfg.width,
            }
        )
        optimization_cfg = OmegaConf.create(
            {
                "decode_video": False,
                "dit_cache": {
                    "enabled": _as_bool(self.model_cfg.get("dit_cache"), True),
                    "cosine_threshold": 0.99,
                    "max_skips": 3,
                },
                # Compilation adds a large one-off delay and is unnecessary for
                # this short 100-step verification replay.
                "compile": {"enabled": False},
                # The pinned upstream cache fails while evicting an entry.
                # A 275-episode, 8-shard EVAL has at most 35 prompts/server;
                # keep them resident without changing the encoded values.
                "prompt_embed_cache": {"enabled": True, "maxsize": 64},
            }
        )
        with open_dict(cfg):
            cfg.dataloader = dataloader_cfg
            cfg.inference = inference_cfg
            cfg.optimization = optimization_cfg

        mode_stats = load_mode_stats(str(self.normalization_stats_path), "eef")
        if mode_stats is None:
            raise KeyError(
                f"{self.normalization_stats_path} has no 'eef' statistics block"
            )
        inner = Normalizer(mode=YAML_TO_NORM_MODE["min-max"], stats=mode_stats)
        destination = parse_unify_spec(dataloader_cfg.unify_action_map, UNIFY_DIM)
        normalizer = _UnifyAwareNormalizer(inner, destination, UNIFY_DIM)

        architecture.set_dtype_device(self.model_dtype, self.device)
        architecture.eval()
        architecture.attach_normalizer(normalizer)
        architecture.binary_command_dims = ()
        architecture.repr_contract = {"representation": "eef"}
        self.architecture = architecture
        self.engine = JointInferenceEngine(cfg, architecture=architecture)
        if self.model_cfg.get("checkpoint_protocol") in {EPOCH_PROTOCOL, PROMPTFIX_EPOCH_PROTOCOL, REAL_V14_PROTOCOL}:
            # Native OrderedDict eviction dispatches through a mutating
            # __getitem__, failing on prompt 65. Keep the same bounded LRU
            # and value objects, scoped to this explicit inference protocol.
            from .inference_prompt_cache import BoundedPromptEmbedCache

            self.engine._prompt_embed_cache = BoundedPromptEmbedCache(maxsize=64)
        self.preprocessor = ObsPreprocessor.from_cfg(cfg, engine=self.engine)
        self.cfg = cfg

        if self.env_cfg_type == "arx_x5" and not self.real_v14:
            from openwam.dataloader.robodojo_contract import arx_x5_calibration

            self.calibration = arx_x5_calibration()["arms"]
        else:
            self.calibration = None

    def _eef16_to_base_eef20(self, obs: dict) -> np.ndarray:
        from openwam.dataloader.utils.poses import (
            arms_to_eef20,
            env_relative_world_to_robot_base,
        )

        state = obs["state"]
        left_pose = np.asarray(state["left_ee_pose"], dtype=np.float32).reshape(-1)
        right_pose = np.asarray(state["right_ee_pose"], dtype=np.float32).reshape(-1)
        left_gripper = np.asarray(
            state["left_ee_joint_state"], dtype=np.float32
        ).reshape(-1)
        right_gripper = np.asarray(
            state["right_ee_joint_state"], dtype=np.float32
        ).reshape(-1)
        if left_pose.shape != (7,) or right_pose.shape != (7,):
            raise ValueError(
                f"Expected two xyz+wxyz EEF poses, got {left_pose.shape} and {right_pose.shape}"
            )
        if left_gripper.shape != (1,) or right_gripper.shape != (1,):
            raise ValueError(
                f"Expected scalar grippers, got {left_gripper.shape} and {right_gripper.shape}"
            )
        if self.calibration is None:
            left_base, right_base = left_pose, right_pose
        else:
            left_cfg = self.calibration["left"]
            right_cfg = self.calibration["right"]
            left_base = env_relative_world_to_robot_base(
                left_pose,
                left_cfg["base_pos_relative_to_env_origin"],
                left_cfg["base_quat_wxyz"],
            )
            right_base = env_relative_world_to_robot_base(
                right_pose,
                right_cfg["base_pos_relative_to_env_origin"],
                right_cfg["base_quat_wxyz"],
            )
        return arms_to_eef20(
            left_base,
            np.clip(left_gripper, 0.0, 1.0),
            right_base,
            np.clip(right_gripper, 0.0, 1.0),
        ).astype(np.float32)

    def _preprocess_obs(self, obs: dict) -> dict:
        vision = obs["vision"]
        # RoboDojo names the front camera cam_head; dual_yam's runtime names
        # the same view cam_high. Keep both input contracts at inference time.
        front_camera = "cam_head" if "cam_head" in vision else "cam_high"
        input_color_order = getattr(self, "input_color_order", "rgb")
        payload = {
            "images": {
                "head_camera": _rgb_pil(
                    vision[front_camera]["color"], front_camera,
                    input_color_order=input_color_order,
                ),
                "left_wrist_camera": _rgb_pil(
                    vision["cam_left_wrist"]["color"], "cam_left_wrist",
                    input_color_order=input_color_order,
                ),
                "right_wrist_camera": _rgb_pil(
                    vision["cam_right_wrist"]["color"], "cam_right_wrist",
                    input_color_order=input_color_order,
                ),
            },
            "prompt": _instruction(obs, self.default_instruction),
            "state": self._eef16_to_base_eef20(obs),
        }
        from openwam.dataloader.transforms.multiview import format_prompt_for_inference

        payload["prompt"] = format_prompt_for_inference(payload["prompt"])
        return self.preprocessor.preprocess(payload)

    def _base_eef20_to_actions(self, values: np.ndarray) -> list[dict]:
        from openwam.dataloader.utils.poses import (
            eef20_to_arms,
            robot_base_to_env_relative_world,
        )

        values = np.asarray(values, dtype=np.float32)
        if values.ndim == 1:
            values = values[None]
        if values.ndim != 2 or values.shape[1] != 20:
            raise ValueError(
                f"OpenWAM must return [T, 20] raw EEF actions, got {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError("OpenWAM returned non-finite EEF actions")

        left_base, left_gripper, right_base, right_gripper = eef20_to_arms(values)
        if self.calibration is None:
            left_world, right_world = left_base, right_base
        else:
            left_cfg = self.calibration["left"]
            right_cfg = self.calibration["right"]
            left_world = robot_base_to_env_relative_world(
                left_base,
                left_cfg["base_pos_relative_to_env_origin"],
                left_cfg["base_quat_wxyz"],
            )
            right_world = robot_base_to_env_relative_world(
                right_base,
                right_cfg["base_pos_relative_to_env_origin"],
                right_cfg["base_quat_wxyz"],
            )
        # q and -q encode the same orientation. Pick a stable representative.
        left_world = np.asarray(left_world, dtype=np.float32)
        right_world = np.asarray(right_world, dtype=np.float32)
        left_world[..., 3:7] *= np.where(left_world[..., 3:4] < 0, -1.0, 1.0)
        right_world[..., 3:7] *= np.where(right_world[..., 3:4] < 0, -1.0, 1.0)

        return [
            {
                "left_ee_pose": left_world[index].copy(),
                "left_ee_joint_state": np.asarray(
                    left_gripper[index], dtype=np.float32
                ).copy(),
                "right_ee_pose": right_world[index].copy(),
                "right_ee_joint_state": np.asarray(
                    right_gripper[index], dtype=np.float32
                ).copy(),
            }
            for index in range(values.shape[0])
        ]

    def _infer(self, observation: dict | None) -> list[dict]:
        if observation is None:
            raise ValueError(
                "No observation is available; call update_obs before get_action"
            )
        conditions = {
            "observation": observation,
            "first_frame_image": [observation["image"]],
            "prompt": observation["prompt"],
            "proprio": observation["state"],
            "seed": self.seed,
        }
        with torch.inference_mode():
            result = self.engine.generate(conditions)
        actions = result.get("actions")
        if actions is None:
            raise RuntimeError("OpenWAM inference returned no actions")
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().float().cpu().numpy()
        actions = np.asarray(actions, dtype=np.float32)
        if len(actions) < self.replan_steps:
            raise ValueError(
                f"OpenWAM returned {len(actions)} actions, fewer than replan_steps={self.replan_steps}"
            )
        return self._base_eef20_to_actions(actions[: self.replan_steps])

    def update_obs(self, obs):
        self.last_obs = self._preprocess_obs(obs)

    def update_obs_batch(self, obs_list):
        self._batch_obs = {
            int(obs["env_idx"]): self._preprocess_obs(obs) for obs in obs_list
        }

    def get_action(self):
        return self._infer(self.last_obs)

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = sorted(self._batch_obs)
        return [self._infer(self._batch_obs[int(env_idx)]) for env_idx in env_idx_list]

    def reset(self):
        self.last_obs = None
        self._batch_obs.clear()
        cache = getattr(self.engine, "_vace_cache", None)
        if cache is not None:
            cache.clear()
        dit_cache = getattr(self.engine, "_dit_cache", None)
        if dit_cache is not None:
            dit_cache.reset()
