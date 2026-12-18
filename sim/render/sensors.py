"""Camera optics and simulated image measurements.

Backend-independent robot cameras: mount, optics, calibration matrices and the image-noise model that
Env applies to every rendered frame.
"""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter

from sim.utils import plain
from sim.utils.geometry import column_matrices


@dataclass(frozen=True)
class Camera:
    name: str
    prim_name: str
    parent: str | None
    link: str | None
    offset: tuple
    focal_length: float
    horizontal_aperture: float
    clipping_range: tuple
    resolution: tuple = (640, 480)
    blur: float = 0.0
    noise_std: float = 0.0

    depth: bool = False
    world_space: bool = False

    def metadata(self):
        """Serialize this camera for recording and replay."""
        return {key: plain(value) for key, value in asdict(self).items()}

    def intrinsics(self):
        w, h = self.resolution
        f = self.focal_length / self.horizontal_aperture * w
        return np.array(((f, 0, w / 2), (0, f, h / 2), (0, 0, 1)), dtype=float)

    def extrinsics(self, parent_pose):
        """World [4, 4] pose of the ROS optical frame."""
        if self.world_space:
            return column_matrices([self.offset])[0]
        return column_matrices([parent_pose])[0] @ column_matrices([self.offset])[0]

    def project(self, points, extrinsics):
        """Pinhole projection of world points in front of the camera to pixels; None if none are."""
        local = (points - extrinsics[:3, 3]) @ extrinsics[:3, :3]
        front = local[local[:, 2] > 0.001]
        if not len(front):
            return None
        homogeneous = front @ self.intrinsics().T
        return homogeneous[:, :2] / homogeneous[:, 2:]

    def sense(self, image, seed, frame):
        """EmbodiGrade's sensor model: Gaussian blur, then additive noise seeded independently of camera order."""
        if self.blur <= 0.0 and self.noise_std <= 0.0:
            return np.ascontiguousarray(image, dtype=np.uint8)
        if self.blur > 0.0:
            values = np.asarray(
                Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=self.blur)), dtype=np.float32
            )
        else:
            values = np.array(image, dtype=np.float32, copy=True)
        if self.noise_std > 0.0:
            components = [seed & 0xFFFFFFFF, frame & 0xFFFFFFFF, *self.name.encode("utf-8")]
            noise_seed = int(np.random.SeedSequence(components).generate_state(1, dtype=np.uint32)[0])
            values += np.random.default_rng(noise_seed).normal(0.0, self.noise_std, values.shape)
        np.clip(values, 0.0, 255.0, out=values)
        return np.ascontiguousarray(values, dtype=np.uint8)


def select_cameras(entries, cameras, *, name_of=lambda entry: entry.name):
    """Validate and order camera entries for an optional requested name sequence."""
    if cameras is None:
        return tuple(entries)
    selected = []
    seen = set()
    for name in cameras:
        if name in seen:
            raise ValueError(f"Duplicate camera {name!r}")
        match = next((entry for entry in entries if name_of(entry) == name), None)
        if match is None:
            raise ValueError(f"Unknown camera {name!r}")
        seen.add(name)
        selected.append(match)
    return tuple(selected)
