"""Validate the SI parameters of material presets authored in object packages."""

import math

from sim.objects.materials import CLOTH_PRESETS, PARTICLE_PRESETS, TAPE_BACKING
from sim.objects.materials.solids import FABRIC_SLAB_PRESETS, FOAM_PRESETS, ROD_PRESETS

SOLID_FIELDS = {
    "foam": ("young_modulus", "poisson_ratio", "density", "damping"),
    "fabric_slab": ("areal_density", "thickness", "shear_modulus", "particle_radius"),
}
MEMBRANE_FIELDS = tuple(name for name, _ in TAPE_BACKING)
MATERIAL_NAMES = frozenset(
    name
    for presets in (CLOTH_PRESETS, FABRIC_SLAB_PRESETS, FOAM_PRESETS, PARTICLE_PRESETS, ROD_PRESETS)
    for name, _ in presets
) | {"paper_label"}


def read_material(name, spec):
    """Decode SI parameters to the tuple consumed by the production Newton builder."""
    if not isinstance(name, str) or not name or name in MATERIAL_NAMES:
        raise ValueError(f"Invalid or built-in material name {name!r}")
    if not isinstance(spec, dict) or spec.keys() != {"kind", "parameters"}:
        raise ValueError(f"{name}: expected kind and parameters")
    kind, params = spec["kind"], spec["parameters"]
    if kind not in ("membrane", *SOLID_FIELDS):
        raise ValueError(f"{name}: unknown material kind {kind!r}")
    required = set(MEMBRANE_FIELDS if kind == "membrane" else SOLID_FIELDS[kind])
    optional = (
        {
            "flat_rest",
            "yield_angle",
            "self_contact_gap",
            "self_contact_margin",
            "rest_shape_contact_exclusion",
        }
        if kind == "membrane"
        else set()
    )
    if not isinstance(params, dict) or not required <= params.keys() <= required | optional:
        raise ValueError(f"{name}: expected {sorted(required)} with optional {sorted(optional)}")
    for key, value in params.items():
        if key == "flat_rest":
            valid = type(value) is bool
        else:
            valid = type(value) in (int, float) and math.isfinite(value)
            if valid and key == "poisson_ratio":
                valid = -1 < value < 0.5
            elif valid:
                allow_zero = key in ("damping", "tri_kd", "edge_kd", "edge_ke", "contact_kd", "friction")
                valid = value >= 0 if allow_zero else value > 0
        if not valid:
            raise ValueError(f"{name}: invalid physical parameter {key}={value!r}")
    if kind == "membrane":
        return tuple(params.items())
    return (("slab", name), (kind, tuple(params[k] for k in SOLID_FIELDS[kind])))
