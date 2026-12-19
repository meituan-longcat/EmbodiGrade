"""Expose grouped contact sensors to task success terms."""

from __future__ import annotations

from types import SimpleNamespace

import torch


class CompoundContactView:
    """Read current contact arrays without summing away opposing link forces."""

    def __init__(self, sensors):
        if len(sensors) < 2:
            raise ValueError("A compound contact view requires at least two body sensors")
        self.sensors = tuple(sensors)
        self.cfg = self.sensors[0].cfg
        if any(
            sensor.cfg.filter_prim_paths_expr != self.cfg.filter_prim_paths_expr
            for sensor in self.sensors
        ):
            raise ValueError("Compound contact sensors must use identical ordered filters")

    @property
    def data(self):
        """Return fresh [environment, source link, filter, XYZ] contact-force arrays."""
        values = [sensor.data for sensor in self.sensors]
        matrices = [value.force_matrix_w for value in values]
        if any(matrix is None for matrix in matrices):
            if self.cfg.filter_prim_paths_expr or any(matrix is not None for matrix in matrices):
                raise ValueError("Compound contact filter data is incomplete")
            matrix = None
        else:
            arrays = [value.torch for value in matrices]
            if any(
                array.ndim != 4 or array.shape[1] != 1
                or array.shape[0] != arrays[0].shape[0]
                or array.shape[2:] != arrays[0].shape[2:]
                for array in arrays
            ):
                raise ValueError("Compound contact body/filter dimensions disagree")
            matrix = SimpleNamespace(torch=torch.cat(arrays, dim=1))
        return SimpleNamespace(
            force_matrix_w=matrix,
            net_forces_w=SimpleNamespace(
                torch=torch.cat([value.net_forces_w.torch for value in values], dim=1)
            ),
        )


def attach_compound_contacts(scene, groups):
    """Attach read-only aliases; the scene alone updates and resets child sensors."""
    for name, children in groups.items():
        if name in scene.keys():
            raise ValueError(f"Compound contact alias collides with scene entity: {name}")
        scene.extras[name] = CompoundContactView([scene.sensors[child] for child in children])


__all__ = ["CompoundContactView", "attach_compound_contacts"]
