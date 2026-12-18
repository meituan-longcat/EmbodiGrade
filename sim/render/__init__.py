"""Scene lights, render settings, and rendering backends.

Backends are built from (task, physics) and render(env) returns one uint8 [H, W, 3] image per camera.
SIM_RENDERER picks rtx or tiled; auto uses rtx on GPUs with RT cores where ovrtx is installed.
"""

import os
from dataclasses import dataclass
from importlib.util import find_spec

import numpy as np
from PIL import Image, ImageDraw

from sim.render.rtx import RtxRenderer
from sim.render.tiled import TiledRenderer

RT_ARCHES = frozenset({75, 86, 89, 120, 121})  # Turing, Ampere/Ada/Blackwell graphics parts: RT cores.


def make_renderer(task, physics, *, backend=None):
    name = backend if backend is not None else os.environ.get("SIM_RENDERER", "auto")
    if name == "auto":
        rt_cores = physics.model.device.is_cuda and physics.model.device.arch in RT_ARCHES
        name = "rtx" if rt_cores and find_spec("ovrtx") is not None else "tiled"
    if name == "rtx":
        return RtxRenderer(task, physics)
    if name == "tiled":
        return TiledRenderer(task, physics)
    raise ValueError(f"SIM_RENDERER must be auto, rtx or tiled, not {name!r}")


CUE_RGB = (255, 8, 166)  # EmbodiGrade default colour_rgb (1.0, 0.03, 0.65)
OUTLINE_RGB = (30, 25, 30)


def draw_cue(cue, cam, pixels, env):
    target = cue[1] or (env.term.cue_target() if env.term is not None else None)
    if target is None:
        return pixels
    projected = cam.project(env.bounds_corners_world(target), env.camera_extrinsics(cam))
    if projected is None:
        return pixels
    height, width = pixels.shape[:2]
    unit = max(2, min(height, width) / 90)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    if cue[0] == "tabletop_ring":
        outline = ring_outline(projected.astype(float), unit * 1.5)
        (left, top), (right, bottom) = outline.min(0), outline.max(0)
        if right < 0 or bottom < 0 or left > width - 1 or top > height - 1:
            return pixels
        line = max(3, round(unit))
        vertices = [tuple(p) for p in outline.tolist()]
        draw.line(vertices, fill=OUTLINE_RGB, width=line + 2, joint="curve")
        draw.line(vertices, fill=CUE_RGB, width=line, joint="curve")
    else:
        left, top = np.maximum(projected.min(0), 0)
        right, bottom = projected.max(0)
        right, bottom = min(width - 1, right), min(height - 1, bottom)
        if left > right or top > bottom:
            return pixels
        x, y = (left + right) / 2, (top + bottom) / 2  # tip on the visible part
        direction = 1 if y >= 6 * unit else -1
        vertices = [
            (x + dx * unit, y - direction * dy * unit)
            for dx, dy in ((0, 0), (-2, 2.5), (-0.7, 2.5), (-0.7, 6), (0.7, 6), (0.7, 2.5), (2, 2.5))
        ]
        draw.polygon(vertices, fill=CUE_RGB, outline=OUTLINE_RGB)
    return np.array(image)


def ring_outline(points: np.ndarray, pad: float, samples: int = 72) -> np.ndarray:
    """Closed ellipse enclosing projected points along their principal axes."""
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


@dataclass(frozen=True)
class Light:
    name: str
    kind: str
    pose: tuple
    intensity: float
    color: tuple | None = None
    temperature: float | None = None
    radius: float | None = None
