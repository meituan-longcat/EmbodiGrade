"""Object asset geometry shared by simulation and offline tools."""

import math
from functools import cache
from pathlib import Path

from pxr import Usd, UsdGeom

from eva_sim.content.objects import OBJECTS


@cache
def asset_local_bounds(
    asset_id: str,
    asset_path: Path | None = None,
    instance_scale: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Read the USD bounds in the asset's spawn frame, including its instance scale."""
    asset = OBJECTS.get(asset_id)
    stage = Usd.Stage.Open(str(asset_path or asset.usd_path))
    if stage is None or not stage.GetDefaultPrim().IsValid():
        raise ValueError(f"Cannot read bounds for object asset {asset_id!r}")
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedBox()
    )
    scale = instance_scale or asset.scale or (1.0, 1.0, 1.0)
    minimum = tuple(value * factor for value, factor in zip(bounds.GetMin(), scale, strict=True))
    maximum = tuple(value * factor for value, factor in zip(bounds.GetMax(), scale, strict=True))
    if any(not math.isfinite(value) for value in (*minimum, *maximum)):
        raise ValueError(f"Object asset {asset_id!r} has non-finite bounds")
    return minimum, maximum
