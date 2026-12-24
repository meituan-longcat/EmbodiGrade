"""Shared rendering helpers for the online runtime and explicit render profiles."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from eva_sim.core.seed import DEFAULT_SIMULATION_SEED

# Real-time profiles retain the established saturation and black-point grading.
COLOR_LOOK = {
    "/rtx/post/colorcorr/enabled": True,
    "/rtx/post/colorcorr/saturation": [1.2, 1.2, 1.2],
    "/rtx/post/colorgrad/enabled": True,
    "/rtx/post/colorgrad/blackpoint": [0.1, 0.1, 0.1],
}

NEUTRAL_COLOR_LOOK = {
    "/rtx/post/colorcorr/enabled": True,
    "/rtx/post/colorcorr/saturation": [1.0, 1.0, 1.0],
    "/rtx/post/colorgrad/enabled": True,
    "/rtx/post/colorgrad/blackpoint": [0.0, 0.0, 0.0],
}

RENDER_PROFILES = {
    "isaaclab-performance": {
        "rendering_mode": "performance",
        "renderer_overrides": {"carb_settings": COLOR_LOOK},
    },
    "isaaclab-balanced": {
        "rendering_mode": "balanced",
        "renderer_overrides": {"carb_settings": COLOR_LOOK},
    },
    "isaaclab-quality": {
        "rendering_mode": "quality",
        "sensor_effects": False,
        "renderer_overrides": {
            "antialiasing_mode": "DLAA",
            "enable_dlssg": False,
            "carb_settings": {
                **COLOR_LOOK,
                "/rtx/post/motionblur/enabled": False,
            },
        },
    },
    "eva-online": {
        "rendering_mode": "quality",
        "accumulation_frames": 4,
        "renderer_overrides": {
            "antialiasing_mode": "DLSS",
            "samples_per_pixel": 4,
            "enable_dlssg": False,
            "carb_settings": COLOR_LOOK,
        },
    },
    "eva-offline": {
        "rendering_mode": "quality",
        "accumulation_frames": 4,
        "app_settings": {
            "/persistent/rtx/modes/pt/enabled": True,
        },
        "renderer_overrides": {
            "enable_dlssg": False,
            "carb_settings": {
                **NEUTRAL_COLOR_LOOK,
                "/rtx/rendermode": "PathTracing",
                "/rtx/pathtracing/spp": 8,
                "/rtx/pathtracing/totalSpp": 32,
                "/rtx/pathtracing/maxBounces": 8,
                "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 8,
                "/rtx/pathtracing/adaptiveSampling/enabled": True,
                "/rtx/pathtracing/adaptiveSampling/targetError": 0.001,
                "/rtx/pathtracing/optixDenoiser/enabled": True,
                "/rtx/pathtracing/fractionalCutoutOpacity": True,
            },
        },
    },
    "eva-photoreal": {
        "rendering_mode": "quality",
        "accumulation_frames": 32,
        "app_settings": {
            "/persistent/rtx/modes/pt/enabled": True,
        },
        "renderer_overrides": {
            "enable_dlssg": False,
            "carb_settings": {
                **NEUTRAL_COLOR_LOOK,
                "/rtx/rendermode": "PathTracing",
                "/rtx/pathtracing/spp": 8,
                "/rtx/pathtracing/totalSpp": 256,
                "/rtx/pathtracing/maxBounces": 8,
                "/rtx/pathtracing/maxSpecularAndTransmissionBounces": 8,
                "/rtx/pathtracing/adaptiveSampling/enabled": True,
                "/rtx/pathtracing/adaptiveSampling/targetError": 0.001,
                "/rtx/pathtracing/optixDenoiser/enabled": True,
                "/rtx/pathtracing/fractionalCutoutOpacity": True,
            },
        },
    },
}
RENDER_PROFILES["isaaclab-quality-repeatable"] = {
    **RENDER_PROFILES["isaaclab-quality"],
    "repeatable_capture": True,
    "accumulation_frames": 1,
}
RENDER_PROFILE_NAMES = tuple(RENDER_PROFILES)
DEFAULT_RENDER_PROFILE = "isaaclab-quality-repeatable"


def get_render_profile(name: str) -> dict:
    """Return an independent copy of a registered render profile."""
    if name not in RENDER_PROFILES:
        raise ValueError(f"Unknown render profile {name!r}; choose from {RENDER_PROFILE_NAMES}")
    return {"name": name, **deepcopy(RENDER_PROFILES[name])}


def render_cfg(profile: dict) -> Any:
    """Build the Isaac RTX RenderCfg from a render profile."""
    from isaaclab.sim.simulation_cfg import RenderCfg

    if not profile:
        return None
    return RenderCfg(
        rendering_mode=profile.get("rendering_mode"),
        **profile.get("renderer_overrides", {}),
    )


def app_kit_args(profile: dict, kit_args: str) -> str:
    """Append profile settings that must be applied before AppLauncher starts Kit."""
    for path, value in profile.get("app_settings", {}).items():
        encoded_value = str(value).lower() if isinstance(value, bool) else str(value)
        kit_args = " ".join(filter(None, (kit_args, f"--{path}={encoded_value}")))
    return kit_args


def apply_sensor_model(
    image: np.ndarray,
    blur: float,
    noise_std: float,
    seed: int = DEFAULT_SIMULATION_SEED,
) -> np.ndarray:
    """Apply Gaussian blur and additive Gaussian noise to simulate a real camera."""
    if blur <= 0.0 and noise_std <= 0.0:
        return np.ascontiguousarray(image, dtype=np.uint8)
    result = Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=blur))
    values = np.asarray(result, dtype=np.float32)
    if noise_std > 0.0:
        noise = np.random.default_rng(seed).normal(0.0, noise_std, values.shape)
        values += noise
    return np.ascontiguousarray(np.clip(values, 0.0, 255.0), dtype=np.uint8)


def sensor_noise_seed(simulation_seed: int, frame_id: int, camera_name: str) -> int:
    """Derive a stable per-camera noise seed without depending on mapping order."""
    components = [simulation_seed & 0xFFFFFFFF, frame_id & 0xFFFFFFFF]
    components.extend(camera_name.encode("utf-8"))
    return int(np.random.SeedSequence(components).generate_state(1, dtype=np.uint32)[0])


def render_policy_images(
    refresh_render: Callable[[], dict[str, np.ndarray]],
    profile: dict | None,
    frame_id: int,
    sensor_models: dict[str, tuple[float, float]],
    simulation_seed: int = DEFAULT_SIMULATION_SEED,
) -> dict[str, np.ndarray]:
    """Render one complete policy image set, including accumulation and sensor effects.

    Args:
        refresh_render: Callback that performs one real RTX camera refresh.
        profile: Render profile, or None for a single refresh.
        frame_id: Episode-local control frame used to seed sensor noise.
        sensor_models: Per-camera Gaussian blur radius and noise standard deviation.
        simulation_seed: Master simulation seed used to derive each camera's noise seed.

    Returns:
        Camera-name to contiguous uint8 HWC policy image mapping.
    """
    images = refresh_render()
    if not images:
        return images
    accumulation_frames = 1 if profile is None else int(profile.get("accumulation_frames", 1))
    for _ in range(max(0, accumulation_frames - 1)):
        images = refresh_render()
    if profile is not None and not profile.get("sensor_effects", True):
        return images
    return {
        name: apply_sensor_model(
            image,
            *sensor_models.get(name, (0.0, 0.0)),
            sensor_noise_seed(simulation_seed, frame_id, name),
        )
        for name, image in images.items()
    }


def _ring_outline(points: np.ndarray, pad: float, samples: int = 72) -> np.ndarray:
    """Return a closed ellipse outline enclosing projected points along their principal axes."""
    center = points.mean(0)
    offsets = points - center
    if len(points) < 2:
        axes, vectors = np.zeros(2), np.eye(2)
    else:
        _, vectors = np.linalg.eigh(np.cov(offsets.T) + np.eye(2) * 1e-6)
        local = offsets @ vectors
        spread = np.maximum(np.abs(local).max(0), 1.0)
        axes = spread * np.sqrt(((local / spread) ** 2).sum(1)).max()
    angles = np.linspace(0.0, 2 * np.pi, samples + 1)
    circle = np.stack([np.cos(angles), np.sin(angles)], 1)
    return center + (circle * (axes + pad)) @ vectors.T


def draw_step_cue(task, scene, images: dict[str, np.ndarray]) -> None:
    """Draw the visual cue at its target's projected bounds in each RGB observation.

    ``current_step`` cues follow the active milestone target. ``every_frame`` cues keep the
    authored target. Both track the target's current pose on every rendered observation;
    ``tabletop_ring`` cues draw an ellipse around it and other kinds draw an arrow.
    """
    from isaaclab.utils.math import matrix_from_quat

    cue = task.scene.visual_cue
    term = task.task_term
    target = cue["target"] if cue["delivery"] == "every_frame" else term.visual_cue_target()
    if target is None:
        return
    if target in scene.deformable_objects:
        points = scene[target].data.nodal_pos_w.torch[0]
    else:
        points = term.entity_bounds_corners_world(scene, task.scene, target)
    color = cue.get("color_rgb", (1.0, 0.03, 0.65))
    rgb = tuple(round(c * 255) for c in color)
    for name, pixels in images.items():
        camera = scene[name]
        camera._update_poses()
        data = camera.data
        rotation = matrix_from_quat(data.quat_w_ros.torch[0])
        local = (points - data.pos_w.torch[0]) @ rotation
        front = local[local[:, 2] > 0.001]
        if not len(front):
            continue
        homogeneous = front @ data.intrinsic_matrices.torch[0].T
        projected = homogeneous[:, :2] / homogeneous[:, 2:]
        height, width = pixels.shape[:2]
        unit = max(2, min(height, width) / 90)
        if cue.get("kind") == "tabletop_ring":
            outline = _ring_outline(projected.detach().cpu().numpy().astype(float), unit * 1.5)
            (left, top), (right, bottom) = outline.min(0), outline.max(0)
            if right < 0 or bottom < 0 or left > width - 1 or top > height - 1:
                continue
            line = max(3, round(unit))
            vertices = [tuple(point) for point in outline.tolist()]
            image = Image.fromarray(pixels)
            draw = ImageDraw.Draw(image)
            draw.line(vertices, fill=(30, 25, 30), width=line + 2, joint="curve")
            draw.line(vertices, fill=rgb, width=line, joint="curve")
            images[name] = np.array(image)
            continue
        left, top = projected.amin(0).tolist()
        right, bottom = projected.amax(0).tolist()
        left, top = max(0, left), max(0, top)
        right, bottom = min(width - 1, right), min(height - 1, bottom)
        if left > right or top > bottom:
            continue
        # Center the tip on the visible part, including targets clipped by a wrist camera.
        x, y = (left + right) / 2, (top + bottom) / 2
        direction = 1 if y >= 6 * unit else -1
        vertices = [(x + dx * unit, y - direction * dy * unit) for dx, dy in (
            (0, 0), (-2, 2.5), (-0.7, 2.5), (-0.7, 6), (0.7, 6), (0.7, 2.5), (2, 2.5),
        )]
        image = Image.fromarray(pixels)
        ImageDraw.Draw(image).polygon(vertices, fill=rgb, outline=(30, 25, 30))
        images[name] = np.array(image)


__all__ = [
    "app_kit_args",
    "apply_sensor_model",
    "COLOR_LOOK",
    "DEFAULT_RENDER_PROFILE",
    "draw_step_cue",
    "NEUTRAL_COLOR_LOOK",
    "get_render_profile",
    "RENDER_PROFILE_NAMES",
    "RENDER_PROFILES",
    "render_cfg",
    "render_policy_images",
    "sensor_noise_seed",
]
