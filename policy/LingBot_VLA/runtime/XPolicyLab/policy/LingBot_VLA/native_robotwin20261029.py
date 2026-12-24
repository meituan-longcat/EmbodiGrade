"""Opt-in serving bridge for the unchanged 2026-10-29 native training tree.

This does not use the pre-upgrade model or its normalizer. Native serving owns
processor construction, strict checkpoint loading, FeatureTransform and action
sampling. XPolicyLab only supplies RGB/state/prompt and unpacks joint actions.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state

from .open_artifacts import validate_open_artifacts

POLICY = Path(__file__).resolve().parent
NATIVE = POLICY.parents[2] / "RobotwinLingBot"


def native_module(source_root=NATIVE):
    """Load only the native source used by this checkpoint's training recipe."""
    root = Path(source_root).resolve(strict=True)
    native = str(root)
    if native not in sys.path:
        sys.path.insert(0, native)
    module = importlib.import_module("deploy.lingbot_vla_policy")
    for name in ("deploy.lingbot_vla_policy", "lingbotvla.models.vla.pi0.modeling_lingbot_vla"):
        source = Path(sys.modules[name].__file__).resolve()
        if not source.is_relative_to(root):
            raise RuntimeError(f"Native LingBot module source mismatch: {name}: {source}")
    return module


def encode_observation(obs, dimensions, default_prompt):
    """Already-decoded RGB is passed unchanged to native image preprocessing."""
    aliases = {
        "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
        "cam_left_wrist": ("cam_left_wrist", "left_camera", "left_wrist", "wrist_left"),
        "cam_right_wrist": ("cam_right_wrist", "right_camera", "right_wrist", "wrist_right"),
    }
    encoded = {}
    for name, choices in aliases.items():
        for choice in choices:
            value = obs.get("vision", {}).get(choice)
            if value is None:
                continue
            if isinstance(value, dict):
                value = value.get("color", value.get("rgb"))
            image = np.asarray(value)
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"{choice} must be decoded HWC uint8 RGB")
            # Native infer mutates its observation dictionary, not the server's.
            encoded[f"observation.images.{name}"] = image.copy()
            break
        else:
            raise KeyError(f"Missing RGB camera: {choices}")
    state = pack_robot_state(obs, "joint", dimensions, source_type="obs").astype(np.float32)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("One finite joint observation is required per inference")
    encoded["observation.state"] = state
    prompt = default_prompt
    for key in ("prompt", "instruction", "task_instruction", "instructions"):
        value = obs.get(key)
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if value is not None and str(value).strip():
            prompt = str(value).strip()
            break
    if not prompt:
        raise ValueError("A task instruction is required")
    encoded["task"] = str(prompt)
    return encoded


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        if model_cfg.get("native_backend") != "robotwin_20261029":
            raise ValueError("The new native bridge must be selected explicitly")
        if model_cfg.get("action_type") != "joint":
            raise ValueError("This native checkpoint bridge supports joint/qpos only")
        env_cfg = model_cfg.get("env_cfg_type") or model_cfg.get("env_cfg")
        self.robot_action_dim_info = get_robot_action_dim_info(env_cfg)
        self.action_dim = sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        self.default_prompt = str(model_cfg.get("prompt") or model_cfg.get("task_name") or "")
        checkpoint = resolve_checkpoint_root(model_cfg, POLICY / "work_dirs", policy_dir=POLICY)
        self.checkpoint, qwen, stats = validate_open_artifacts(
            checkpoint, model_cfg["qwen_path"], model_cfg["norm_stats_file"], env_cfg,
        )
        os.environ["QWEN25_PATH"] = str(qwen)
        self.native_source = Path(model_cfg.get("lingbot_native_source", NATIVE)).resolve()
        self._native = native_module(self.native_source)
        # Native module has an import-time seed42. Evaluation explicitly uses
        # the pre-existing deployment seed (0), not the training seed.
        self._native.set_seed_everywhere(int(model_cfg.get("seed", 0)))
        self.server = self._native.LingbotVLAServer(
            path_to_pi_model=str(self.checkpoint), use_length=0,
            use_bf16=not bool(model_cfg.get("use_fp32", False)),
            use_fp32=bool(model_cfg.get("use_fp32", False)),
            robot_norm_path=str(stats), num_denoising_step=int(model_cfg.get("num_denoising_step", 10)),
            use_compile=bool(model_cfg.get("use_compile", False)),
        )
        self.action_horizon = int(self.server.config.chunk_size)
        self._observations = {}
        self._latest = []
        self.reset()

    def reset(self, checkpoint_path=None):
        if checkpoint_path is not None and Path(checkpoint_path).resolve() != self.checkpoint:
            raise ValueError("Reset cannot switch checkpoint identity")
        self.server.global_step = 0
        self.server.last_action_chunk = None
        # Same native FeatureTransform and robotwin mapping as training; use an
        # absolute path so shared-server cwd cannot select another robot config.
        self.server.vla.feature_transform = self._native.FeatureTransform(
            str(self.native_source / "configs/robot_configs/robotwin.yaml"), self.server.data_config,
            self.server.language_tokenizer, self.server.processor.image_processor,
            chunk_size=self.server.config.chunk_size, norm_stats_path=self.server.robot_norm_path,
        )
        self._observations = {}
        self._latest = []

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self._latest = []
        for index, obs in enumerate(obs_list):
            env_idx = obs.get("env_idx", index)
            if env_idx in self._latest:
                raise ValueError("Duplicate environment index")
            self._latest.append(env_idx)
            self._observations[env_idx] = encode_observation(obs, self.robot_action_dim_info, self.default_prompt)

    def get_action(self, **kwargs):
        if not self._latest:
            raise AssertionError("update_obs first")
        return self.get_action_batch([self._latest[0]], **kwargs)[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        if env_idx_list is None:
            env_idx_list = kwargs.get("obs") or self._latest
        if not env_idx_list:
            raise AssertionError("update_obs_batch first")
        actions = []
        for index in env_idx_list:
            if index not in self._observations:
                raise KeyError(index)
            observation = {key: value.copy() if isinstance(value, np.ndarray) else value
                           for key, value in self._observations[index].items()}
            result = self.server.infer(observation)
            if set(result) != {"action"}:
                raise ValueError(f"Unexpected native action features: {list(result)}")
            chunk = np.asarray(result["action"], dtype=np.float32)
            if chunk.shape != (self.action_horizon, self.action_dim) or not np.isfinite(chunk).all():
                raise ValueError(f"Native action shape/value mismatch: {chunk.shape}")
            actions.append(unpack_robot_state(chunk, "joint", self.robot_action_dim_info, source_type="obs"))
        return actions
