from __future__ import annotations

import importlib.util
import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

XPL_ROOT = Path(__file__).resolve().parents[2]
_POLICY_DIR = Path(__file__).resolve().parent
_GR00T_ROOT = _POLICY_DIR / "gr00t_n17"
_WORK_DIRS = _POLICY_DIR / "work_dirs"

if str(_GR00T_ROOT) not in sys.path:
    sys.path.insert(0, str(_GR00T_ROOT))

from gr00t.policy import Gr00tPolicy

VIDEO_KEY_CANDIDATES = {
    "front": ["cam_head", "cam_high", "head_camera", "top_camera"],
    "left_wrist": ["cam_left_wrist", "left_camera", "left_wrist", "wrist_left"],
    "right_wrist": ["cam_right_wrist", "right_camera", "right_wrist", "wrist_right"],
}


def _trial_torch_seed(policy_seed: int, step: int, sample_index: int, obs_index: int) -> int:
    """Stable per-request seed; never use Python's process-randomized hash()."""
    key = f"gr00t-trial-v1:{policy_seed}:{step}:{sample_index}:{obs_index}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def _load_modality_config(env_cfg_type: str) -> None:
    config_path = _POLICY_DIR / "configs" / f"{env_cfg_type}_config.py"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Modality config not found: {config_path}. Run process_data.sh for env_cfg_type={env_cfg_type} first."
        )
    spec = importlib.util.spec_from_file_location(
        f"gr00t_modality_{env_cfg_type}", config_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load modality config: {config_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def _extract_step_number(value: Any) -> int | None:
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return int(digits) if digits else None


DEFAULT_COSMOS_MODEL_REPO = "nvidia/Cosmos-Reason2-2B"


def _resolve_relative_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve a deploy.yml path relative to base_dir."""
    path = Path(str(raw_path)).expanduser()
    if path.is_absolute():
        raise ValueError(
            f"Absolute paths are not supported: {path}. "
            f"Use a path relative to {base_dir} or set it in deploy.yml."
        )
    return (base_dir / path).resolve()


def _is_hf_repo_id(value: str) -> bool:
    if value.startswith((".", "/")) or "://" in value:
        return False
    parts = value.split("/")
    return len(parts) >= 2 and all(parts)


def _resolve_cosmos_model(model_cfg: dict[str, Any]) -> str:
    """Return HuggingFace repo id or a local path for Cosmos (processor backbone)."""
    raw_path = os.environ.get("GR00T_COSMOS_MODEL") or model_cfg.get(
        "cosmos_model_path"
    )
    if raw_path is None or raw_path == "":
        return DEFAULT_COSMOS_MODEL_REPO

    raw = str(raw_path)
    expanded = Path(raw).expanduser()
    if expanded.is_absolute():
        if not (expanded / "config.json").is_file():
            raise FileNotFoundError(f"Cosmos model is incomplete: {expanded}")
        return str(expanded.resolve())
    for candidate in (
        _POLICY_DIR / raw,
        _WORK_DIRS / raw,
        XPL_ROOT / raw,
    ):
        if (candidate / "config.json").is_file():
            return str(candidate.resolve())

    if _is_hf_repo_id(raw):
        return raw

    return str(_resolve_relative_path(raw, _POLICY_DIR))


def _resolve_checkpoint_dir(model_cfg: dict[str, Any]) -> Path:
    # Shared precedence: model_dir key > ckpt_name-as-path >
    # {bench}-{ckpt}-{env}-{action}-{seed} concat > work_dirs/<ckpt_name>.
    root = resolve_checkpoint_root(
        model_cfg,
        _WORK_DIRS,
        policy_dir=_POLICY_DIR,
        explicit_keys=("model_dir",),
    )
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint root not found: {root}")

    if root.name.startswith("checkpoint-") and (root / "config.json").is_file():
        return root.resolve()

    search_roots = [root]
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.name.startswith("checkpoint-"):
            search_roots.append(child)

    candidates = []
    for search_root in search_roots:
        candidates.extend(
            sorted(search_root.glob("checkpoint-*"), key=lambda p: p.name)
        )
    if not candidates:
        raise FileNotFoundError(f"No checkpoint-* directories under {root}")

    checkpoint_num = model_cfg.get("checkpoint_num")
    if checkpoint_num in (None, "last"):
        return max(candidates, key=lambda p: _extract_step_number(p.name) or -1)

    desired = _extract_step_number(checkpoint_num)
    if desired is not None:
        for candidate in candidates:
            if _extract_step_number(candidate.name) == desired:
                return candidate.resolve()

    explicit = root / f"checkpoint-{checkpoint_num}"
    if explicit.is_dir():
        return explicit.resolve()
    for search_root in search_roots:
        nested = search_root / f"checkpoint-{checkpoint_num}"
        if nested.is_dir():
            return nested.resolve()

    raise FileNotFoundError(
        f"Checkpoint step {checkpoint_num!r} not found under {root}. "
        f"Available: {[p.name for p in candidates]}"
    )


def _ensure_hwc_uint8(image: Any) -> np.ndarray:

    image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(f"Expected image ndim=3, got shape {image.shape}")

    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0)
        image = (image * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.astype(np.uint8)

    if image.shape[-1] in (1, 3):
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        return image
    if image.shape[0] in (1, 3):
        image = np.transpose(image, (1, 2, 0))
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=-1)
        return image

    raise ValueError(f"Unsupported image shape: {image.shape}")


def _extract_image(
    observation: dict[str, Any], candidate_names: list[str]
) -> np.ndarray:
    vision = observation.get("vision", {})
    for candidate_name in candidate_names:
        if candidate_name not in vision:
            continue
        image = vision[candidate_name]
        if isinstance(image, dict):
            for image_key in ("color", "colors", "rgb"):
                if image_key in image:
                    return _ensure_hwc_uint8(image[image_key])
        else:
            return _ensure_hwc_uint8(image)
    raise KeyError(f"Could not find any image for candidates: {candidate_names}")


def _to_rgb_hwc(image: np.ndarray) -> np.ndarray:
    """XPolicyLab obs images are RGB; match LeRobot video training."""
    return _ensure_hwc_uint8(image)


def _as_1d(value: Any, length: int) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape[0] != length:
        raise ValueError(f"Expected length {length}, got {arr.shape}")
    return arr


def _extract_prompt(observation: dict[str, Any], default_prompt: str) -> str:
    for key in ("instruction", "instructions"):
        if key not in observation:
            continue
        value = observation[key]
        if isinstance(value, dict):
            general = value.get("general")
            if isinstance(general, list) and general:
                first = general[0]
                if isinstance(first, dict):
                    conversations = first.get("conversations", [])
                    for turn in conversations:
                        if turn.get("from") == "human" and turn.get("value"):
                            text = str(turn["value"])
                            marker = "Generate robot actions for the task:\n"
                            if marker in text:
                                text = text.split(marker, 1)[1]
                            return text.replace(" /no_cot", "").strip()
        if isinstance(value, list):
            if not value:
                continue
            value = value[0]
        if isinstance(value, str) and value.strip():
            return value.strip()
    return default_prompt


def _pack_arm_state(
    observation: dict[str, Any], side: str, arm_dim: int, ee_dim: int
) -> np.ndarray:
    state = observation.get("state", {})
    prefix = f"{side}_"
    joint = _as_1d(state[f"{prefix}arm_joint_state"], arm_dim)
    gripper = _as_1d(state[f"{prefix}ee_joint_state"], ee_dim)
    return np.concatenate([joint, gripper], axis=0).astype(np.float32)


def _encode_observation(
    obs: dict[str, Any],
    default_prompt: str,
    arm_dims: tuple[int, int],
    ee_dims: tuple[int, int],
) -> dict[str, Any]:
    images = {
        video_key: _to_rgb_hwc(_extract_image(obs, candidates))
        for video_key, candidates in VIDEO_KEY_CANDIDATES.items()
    }
    prompt = _extract_prompt(obs, default_prompt)
    left_arm = _pack_arm_state(obs, "left", arm_dims[0], ee_dims[0])
    right_arm = _pack_arm_state(obs, "right", arm_dims[1], ee_dims[1])

    return {
        "video": {
            key: np.asarray(image, dtype=np.uint8)[None, None, ...]
            for key, image in images.items()
        },
        "state": {
            "left_arm": left_arm[None, None, :],
            "right_arm": right_arm[None, None, :],
        },
        "language": {
            "annotation.human.task_description": [[prompt]],
        },
    }


def _repeat_observation_batch(
    observation: dict[str, Any], batch_size: int
) -> dict[str, Any]:
    """Repeat one encoded observation for batched flow samples."""
    return {
        "video": {
            key: np.repeat(value, batch_size, axis=0)
            for key, value in observation["video"].items()
        },
        "state": {
            key: np.repeat(value, batch_size, axis=0)
            for key, value in observation["state"].items()
        },
        "language": {
            key: [list(value[0]) for _ in range(batch_size)]
            for key, value in observation["language"].items()
        },
    }


def _gr00t_action_to_env(
    action: dict[str, np.ndarray],
    action_type: str,
    arm_dims: tuple[int, int],
    ee_dims: tuple[int, int],
) -> list[dict[str, np.ndarray]]:
    left_arm = np.asarray(action["left_arm"][0], dtype=np.float32)
    right_arm = np.asarray(action["right_arm"][0], dtype=np.float32)
    horizon = left_arm.shape[0]

    if action_type != "joint":
        raise ValueError(
            f"GR00T_N17 RoboDojo arx_x5 is trained with joint-space relative actions (action_type=joint). "
            f"Got action_type={action_type!r}."
        )
    expected_left = arm_dims[0] + ee_dims[0]
    expected_right = arm_dims[1] + ee_dims[1]
    if left_arm.shape[-1] != expected_left or right_arm.shape[-1] != expected_right:
        raise ValueError(
            "GR00T action dimensions do not match the shared robot registry: "
            f"left={left_arm.shape[-1]} (expected {expected_left}), "
            f"right={right_arm.shape[-1]} (expected {expected_right})"
        )

    action_list: list[dict[str, np.ndarray]] = []
    for step in range(horizon):
        left = left_arm[step]
        right = right_arm[step]
        action_list.append(
            {
                "left_arm_joint_state": left[: arm_dims[0]].astype(np.float32),
                "left_ee_joint_state": left[arm_dims[0] : expected_left].astype(
                    np.float32
                ),
                "right_arm_joint_state": right[: arm_dims[1]].astype(np.float32),
                "right_ee_joint_state": right[arm_dims[1] : expected_right].astype(
                    np.float32
                ),
            }
        )
    return action_list


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]):
        self.model_cfg = model_cfg
        self.action_type = model_cfg.get("action_type", "joint")
        self.default_prompt = model_cfg.get(
            "default_prompt",
            model_cfg.get("task_name", "Perform the robot manipulation task."),
        )
        self.env_cfg_type = model_cfg["env_cfg_type"]
        self.device = model_cfg.get("device", "cuda:0" if self._has_cuda() else "cpu")
        self.seed = int(model_cfg.get("seed", 0))
        np.random.seed(self.seed)
        try:
            import torch

            torch.manual_seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)
        except ImportError:
            pass
        dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.arm_dims = tuple(int(value) for value in dim_info["arm_dim"])
        self.ee_dims = tuple(int(value) for value in dim_info["ee_dim"])
        if len(self.arm_dims) != 2 or len(self.ee_dims) != 2:
            raise ValueError(
                f"GR00T_N17 requires a dual-arm robot, got action dimensions {dim_info}"
            )

        _load_modality_config(self.env_cfg_type)
        checkpoint_dir = _resolve_checkpoint_dir(model_cfg)
        embodiment_tag = model_cfg.get("embodiment_tag", "NEW_EMBODIMENT")
        cosmos_model = _resolve_cosmos_model(model_cfg)

        self.policy = Gr00tPolicy(
            model_path=str(checkpoint_dir),
            embodiment_tag=embodiment_tag,
            device=self.device,
            strict=True,
            backbone_model_path=cosmos_model,
        )
        self.model = self.policy
        raw_inference_steps = os.environ.get(
            "GR00T_INFERENCE_TIMESTEPS", model_cfg.get("inference_timesteps")
        )
        if raw_inference_steps not in (None, ""):
            inference_steps = int(raw_inference_steps)
            if inference_steps < 1:
                raise ValueError(
                    f"inference_timesteps must be positive, got {inference_steps}"
                )
            self.policy.model.action_head.num_inference_timesteps = inference_steps
        self.inference_timesteps = int(
            self.policy.model.action_head.num_inference_timesteps
        )
        raw_fixed_noise_seed = os.environ.get(
            "GR00T_FIXED_NOISE_SEED", model_cfg.get("fixed_noise_seed")
        )
        self.fixed_noise_seed = (
            None if raw_fixed_noise_seed in (None, "") else int(raw_fixed_noise_seed)
        )
        if self.fixed_noise_seed is not None and self.fixed_noise_seed < 0:
            raise ValueError(
                f"fixed_noise_seed must be non-negative, got {self.fixed_noise_seed}"
            )
        self.inference_samples = int(
            os.environ.get(
                "GR00T_INFERENCE_SAMPLES", model_cfg.get("inference_samples", 1)
            )
        )
        if self.inference_samples < 1:
            raise ValueError(
                f"inference_samples must be positive, got {self.inference_samples}"
            )
        self.inference_batch_size = int(
            os.environ.get(
                "GR00T_INFERENCE_BATCH_SIZE",
                model_cfg.get("inference_batch_size", 1),
            )
        )
        if not 1 <= self.inference_batch_size <= self.inference_samples:
            raise ValueError(
                "inference_batch_size must be within "
                f"[1, {self.inference_samples}], got {self.inference_batch_size}"
            )
        self.action_horizon = len(self.policy.modality_configs["action"].delta_indices)
        raw_replan_steps = os.environ.get(
            "GR00T_REPLAN_STEPS", model_cfg.get("replan_steps", self.action_horizon)
        )
        self.replan_steps = int(raw_replan_steps)
        if not 1 <= self.replan_steps <= self.action_horizon:
            raise ValueError(
                f"replan_steps must be within [1, {self.action_horizon}], got {self.replan_steps}"
            )

        self._obs_list: list[dict[str, Any]] = []
        self._latest_env_idx_list: list[int] = [0]

        print(f"[GR00T_N17] Loaded checkpoint from {checkpoint_dir}")
        print(f"[GR00T_N17] cosmos_model={cosmos_model}")
        print(
            f"[GR00T_N17] action_horizon={self.action_horizon}, "
            f"replan_steps={self.replan_steps}, embodiment_tag={embodiment_tag}, "
            f"inference_timesteps={self.inference_timesteps}, "
            f"fixed_noise_seed={self.fixed_noise_seed}, "
            f"inference_samples={self.inference_samples}, "
            f"inference_batch_size={self.inference_batch_size}"
        )

    @staticmethod
    def _has_cuda() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except (ImportError, RuntimeError):
            return False

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._latest_env_idx_list = [
            obs.get("env_idx", index) for index, obs in enumerate(obs_list)
        ]
        self._obs_list = [
            _encode_observation(obs, self.default_prompt, self.arm_dims, self.ee_dims)
            for obs in obs_list
        ]

    def get_action(self, **kwargs):
        if not self._obs_list:
            raise AssertionError("update_obs or update_obs_batch first!")
        return self.get_action_batch(
            env_idx_list=[self._latest_env_idx_list[0]], **kwargs
        )[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        if not self._obs_list:
            raise AssertionError("update_obs or update_obs_batch first!")

        trial_seed = kwargs.pop("trial_seed", None)
        trial_step = kwargs.pop("trial_step", None)
        base_options = kwargs.pop("options", None)
        if (trial_seed is None) != (trial_step is None):
            raise ValueError("trial_seed and trial_step must be provided together")
        action_list = []
        for obs_index, encoded_obs in enumerate(self._obs_list):
            samples_by_key: dict[str, list[np.ndarray]] = {}
            for sample_start in range(
                0, self.inference_samples, self.inference_batch_size
            ):
                sample_batch_size = min(
                    self.inference_batch_size, self.inference_samples - sample_start
                )
                if trial_seed is not None:
                    # One local CUDA/CPU generator for this model call. No
                    # global torch RNG mutation across eight client workers.
                    import torch

                    generator = torch.Generator(device=self.device)
                    generator.manual_seed(
                        _trial_torch_seed(trial_seed, trial_step, sample_start, obs_index)
                    )
                    options = dict(base_options or {}, generator=generator)
                elif self.fixed_noise_seed is not None:
                    # Flow matching starts from Gaussian noise. Reusing a fixed
                    # seed set across observations makes local regression
                    # deterministic while the deployment default stays random.
                    import torch

                    sample_seed = self.fixed_noise_seed + sample_start
                    torch.manual_seed(sample_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(sample_seed)
                    options = base_options
                else:
                    options = base_options
                sample_obs = (
                    encoded_obs
                    if sample_batch_size == 1
                    else _repeat_observation_batch(encoded_obs, sample_batch_size)
                )
                sample_action, _ = self.policy.get_action(sample_obs, options=options, **kwargs)
                for key, value in sample_action.items():
                    samples_by_key.setdefault(key, []).append(value)
            gr00t_action = {
                key: np.mean(
                    np.concatenate(values, axis=0),
                    axis=0,
                    dtype=np.float32,
                    keepdims=True,
                )
                for key, values in samples_by_key.items()
            }
            env_actions = _gr00t_action_to_env(
                gr00t_action, self.action_type, self.arm_dims, self.ee_dims
            )
            action_list.append(env_actions[: self.replan_steps])
        return action_list

    def reset(self):
        self._obs_list = []
        self._latest_env_idx_list = [0]
        self.policy.reset()

    def infer_seeded(self, observation, policy_seed: int, step: int):
        self.update_obs(observation)
        return self.get_action(trial_seed=policy_seed, trial_step=step)
