"""Newton's ray tracer over the simulated colliders: robot cameras on GPUs without RT cores or ovrtx.

Draws collider geometry in shape colours only (no authored materials or visual-only meshes); hidden
support colliders are drawn so objects do not float.
"""

import numpy as np
import warp as wp
from newton import ShapeFlags
from newton.sensors import SensorCamera

from sim.render.sensors import select_cameras

# ROS optical frame (+Z forward, +Y down) to the sensor's camera frame (-Z forward, +Y up).
USD_FROM_ROS = np.diag([1.0, -1.0, -1.0, 1.0])
BACKGROUND = 0xFF666666  # opaque mid gray, packed ABGR


class TiledRenderer:
    """Collider geometry with shape colours; no authored materials, background or visual-only meshes.

    Hidden support colliders (the table under a visual-only EmbodiGrade background, the ground) are drawn too, or
    objects would float in an empty frame."""

    def __init__(self, task, physics):
        self.cameras = task.robot.cameras
        model = physics.model
        flags = ShapeFlags.VISIBLE
        if not (task.robot.source and task.robot.visual_usd):
            flags |= ShapeFlags.COLLIDE_SHAPES
        model.bvh_build_shapes(physics.state_0, shape_flags=flags)
        self.sensor = SensorCamera(model, default_clear_data=SensorCamera.ClearData(clear_color=BACKGROUND))
        self.sensor.create_default_light()
        device = model.device
        self.rays, self.images, self.depth_buffers = [], [], []
        self.depth_frames = {}
        for cam in self.cameras:
            width, height = cam.resolution
            rays = SensorCamera.compute_camera_rays_pinhole(
                width,
                height,
                focal_length=cam.focal_length,
                horizontal_aperture=cam.horizontal_aperture,
                vertical_aperture=cam.horizontal_aperture * height / width,
                device=device,
            )
            # SensorCamera takes explicit rays. Match USD's optical near plane
            # so a modeled lens in front of the pinhole cannot occlude itself.
            data = rays.numpy()
            direction = data[..., 1, :]
            data[..., 0, :] = direction * (-cam.clipping_range[0] / direction[..., 2:3])
            rays.assign(data)
            self.rays.append(rays)
            self.images.append(self.sensor.allocate_image_color(1, width, height))
            self.depth_buffers.append(
                self.sensor.allocate_image_depth_forward(1, width, height) if cam.depth else None
            )

    def render(self, env, *, cameras=None):
        model, state = env.physics.model, env.physics.state_0
        entries = select_cameras(
            tuple(zip(self.cameras, self.rays, self.images, self.depth_buffers, strict=True)),
            cameras,
            name_of=lambda entry: entry[0].name,
        )
        self.depth_frames = {}
        if not entries:
            return []
        model.bvh_refit_shapes(state)
        if model.particle_count:
            model.bvh_refit_particles(state)
        images = []
        for cam, rays, color, depth in entries:
            pose = env.camera_extrinsics(cam) @ USD_FROM_ROS
            rotation = wp.quat_from_matrix(wp.mat33(*pose[:3, :3].ravel()))
            transform = wp.array(
                [wp.transformf(wp.vec3(*pose[:3, 3]), rotation)], dtype=wp.transformf, device=model.device
            )
            self.sensor.update(state, transform, rays, color_image=color, forward_depth_image=depth)
            if depth is not None:
                self.depth_frames[cam.name] = depth.numpy()[0]
            width, height = cam.resolution
            images.append(color.numpy()[0].view(np.uint8).reshape(height, width, 4)[..., :3].copy())
        return images

    def close(self):
        self.sensor = None
