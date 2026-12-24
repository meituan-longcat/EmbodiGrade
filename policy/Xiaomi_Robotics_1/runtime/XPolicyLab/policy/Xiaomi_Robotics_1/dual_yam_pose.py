"""Explicit dual_yam tool-axis calibration shared by conversion and inference.

The source pose is in each arm's base frame, with metres and wxyz quaternion.
That does not determine the orientation of the MiBot local tool axes.  Do not
reuse a RoboDojo matrix here without an independent calibration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


CONVENTION = "R_mibot=R_raw@P"


def _rotation_matrix(value: object, side: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{side}: P must be a finite 3x3 matrix")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(matrix), 1.0, atol=1e-6
    ):
        raise ValueError(f"{side}: P must be a proper orthonormal rotation")
    return matrix


def load_dual_yam_reframe(spec: str | Path | None) -> dict[str, np.ndarray]:
    """Require an explicit identity decision or a two-arm calibration JSON.

    JSON: {"convention": "R_mibot=R_raw@P", "left": [[...]],
           "right": [[...]], "provenance": "calibration record"}.
    A missing specification is intentionally an error, including at inference.
    """
    if spec is None or str(spec).strip() in {"", "null", "None"}:
        raise ValueError(
            "dual_yam EE reframe is unknown: explicitly choose 'identity' "
            "or provide a calibrated two-arm JSON"
        )
    if str(spec) == "identity":
        return {side: np.eye(3, dtype=np.float64) for side in ("left", "right")}
    path = Path(spec).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"EE calibration is not a file: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("convention") != CONVENTION:
        raise ValueError(f"EE calibration must declare convention={CONVENTION!r}")
    if not str(record.get("provenance", "")).strip():
        raise ValueError("EE calibration requires a nonempty provenance")
    if set(record) != {"convention", "left", "right", "provenance"}:
        raise ValueError("EE calibration must have exactly convention, left, right, provenance")
    return {side: _rotation_matrix(record[side], side) for side in ("left", "right")}
