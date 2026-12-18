# SPDX-License-Identifier: Apache-2.0
"""Portable Newton material settings adapted from RoboSimStudio."""

from sim.utils import get

from .solids import FABRIC_SLAB_PRESETS, FOAM_PRESETS
from .water import LIQUID_MATERIALS, liquid_material

# Membrane settings in SI. Bending values assume the upstream fabric's mesh spacing.
TAPE_BACKING = (
    ("tri_ke", 1e3),
    ("tri_ka", 1e3),
    ("tri_kd", 0.01),
    ("edge_ke", 0.01),
    ("edge_kd", 1e-4),
    ("areal_density", 0.08),
    ("particle_radius", 5e-4),
    ("friction", 0.3),
    ("contact_ke", 1e4),
    ("contact_kd", 0.01),
)

CLOTH_PRESETS = (
    # Mesh pitch affects the bending coefficients. Keep each preset with its nominal discretization.
    (
        "terry_towel",  # 12.5 mm
        (
            ("particle_radius", 0.006),
            ("areal_density", 0.72),
            ("tri_ke", 100.0),
            ("tri_ka", 100.0),
            ("tri_kd", 0.004),
            ("edge_ke", 0.009),
            ("edge_kd", 0.004),
            ("friction", 1.4),
            ("contact_ke", 2500.0),
            ("contact_kd", 0.002),
            ("flat_rest", True),
            ("rest_shape_contact_exclusion", 0.014),
        ),
    ),
    (
        "folding_paper",  # 20–25 mm
        (
            ("areal_density", 0.08),
            ("particle_radius", 0.001),
            ("edge_ke", 0.5),
            ("edge_kd", 1e-4),
            ("yield_angle", 0.15),
            ("friction", 0.5),
            ("tri_ke", 2000.0),
            ("tri_ka", 2000.0),
            ("tri_kd", 0.001),
            ("contact_ke", 1e4),
            ("contact_kd", 0.0005),
        ),
    ),
    (
        "insulated_ribbon",  # 6 mm
        (
            ("particle_radius", 0.0025),
            ("areal_density", 2.7),
            ("tri_ke", 600.0),
            ("tri_ka", 600.0),
            ("tri_kd", 0.0002),
            ("edge_ke", 0.070),
            ("edge_kd", 0.0002),
            ("friction", 0.52),
            ("contact_ke", 2500.0),
            ("contact_kd", 0.0004),
            ("rest_shape_contact_exclusion", 0.007),
        ),
    ),
    (
        "crushable_pet",  # 24 sectors, 9 mm pitch on the cylindrical wall
        (
            ("flat_rest", False),
            ("areal_density", 0.42),
            ("particle_radius", 0.001),
            ("edge_ke", 0.20),
            ("edge_kd", 0.001),
            ("yield_angle", 0.07),
            ("friction", 0.6),
            ("tri_ke", 2200.0),
            ("tri_ka", 2200.0),
            ("tri_kd", 0.003),
            ("contact_ke", 1.0e4),
            ("contact_kd", 0.0005),
            ("self_contact_gap", 0.002),
        ),
    ),
    (
        "embodiedswe_tshirt",
        (
            ("tri_ke", 500.0),
            ("tri_ka", 500.0),
            ("tri_kd", 0.1),
            ("edge_ke", 0.3),
            ("edge_kd", 0.1),
            ("areal_density", 15.0),
            ("particle_radius", 0.008),
            ("friction", 0.5),
            ("contact_ke", 1000.0),
            ("contact_kd", 0.01),
            ("self_contact_margin", 0.002),
            ("self_contact_gap", 0.002),
            ("flat_rest", False),
        ),
    ),
    (
        "terry_membrane",
        (
            ("tri_ke", 1e4),
            ("tri_ka", 1e4),
            ("tri_kd", 0.015),
            ("edge_ke", 6.6),
            ("edge_kd", 1e-4),
            ("areal_density", 0.5),
            ("particle_radius", 0.0025),
            ("friction", 0.25),
            ("contact_ke", 1e4),
            ("contact_kd", 10.0),
        ),
    ),
    (
        "shirt_membrane",
        (
            ("tri_ke", 1e4),
            ("tri_ka", 1e4),
            ("tri_kd", 0.015),
            ("edge_ke", 1.05),
            ("edge_kd", 1e-4),
            ("areal_density", 0.35),
            ("particle_radius", 0.0015),
            ("friction", 0.25),
            ("contact_ke", 1e4),
            ("contact_kd", 10.0),
        ),
    ),
    (
        "shirt_jersey",
        (
            ("tri_ke", 10.0),
            ("tri_ka", 10.0),
            ("tri_kd", 1.5e-5),
            ("edge_ke", 5e-5),
            ("edge_kd", 5e-6),
            ("areal_density", 0.2),
            ("particle_radius", 0.008),
            ("friction", 0.25),
            ("contact_ke", 10.0),
            ("contact_kd", 0.01),
        ),
    ),
    (
        "paper",
        (
            ("tri_ke", 1e4),
            ("tri_ka", 1e4),
            ("tri_kd", 0.01),
            ("edge_ke", 30.0),
            ("edge_kd", 1e-4),
            ("areal_density", 0.08),
            ("particle_radius", 5e-4),
            ("friction", 0.3),
            ("contact_ke", 1e4),
            ("contact_kd", 0.01),
            ("yield_angle", 0.35),
        ),
    ),
    (
        "cardboard",
        (
            ("tri_ke", 1e4),
            ("tri_ka", 1e4),
            ("tri_kd", 0.01),
            ("edge_ke", 500.0),
            ("edge_kd", 1e-3),
            ("areal_density", 0.5),
            ("particle_radius", 2.5e-4),
            ("friction", 0.3),
            ("contact_ke", 1e4),
            ("contact_kd", 0.01),
            ("yield_angle", 0.25),
        ),
    ),
    (
        "tape",
        (
            ("tri_ke", 2e4),
            ("tri_ka", 2e4),
            ("tri_kd", 0.01),
            ("edge_ke", 0.1),
            ("edge_kd", 1e-3),
            ("areal_density", 0.2423),
            ("particle_radius", 0.002),
            ("friction", 0.2),
            ("contact_ke", 1e4),
            ("contact_kd", 0.01),
        ),
    ),
)

# Stress-valued inputs tuned on Newton 1.6 are halved for Newton 1.7+.
MPM_STRESS_SCALE = 0.5
MPM_STRESS_FIELDS = ("young_modulus", "yield_pressure", "yield_stress", "viscosity")
MPM_DEFAULTS = (
    ("young_modulus", 1e15),
    ("poisson_ratio", 0.3),
    ("damping", 0.0),
    ("hardening", 0.0),
    ("friction", 0.0),
    ("yield_pressure", 1e15),
    ("tensile_yield_ratio", 1.0),
    ("yield_stress", 0.0),
    ("hardening_rate", 1.0),
    ("softening_rate", 1.0),
    ("dilatancy", 0.0),
    ("viscosity", 0.0),
)
_DRY_GRAIN = (("tensile_yield_ratio", 0.0), ("yield_pressure", 1e12))
_PLASTIC_SOLID = (("young_modulus", 5e6), ("poisson_ratio", 0.45), ("damping", 1e-3))
PARTICLE_PRESETS = (
    ("rice", (1500.0, (0.93, 0.90, 0.80), (*_DRY_GRAIN, ("friction", 0.68)))),
    ("sand", (1600.0, (0.80, 0.72, 0.52), (*_DRY_GRAIN, ("friction", 0.75)))),
    ("rolled_oats", (1100.0, (0.76, 0.65, 0.46), (*_DRY_GRAIN, ("friction", 0.62)))),
    ("beans", (800.0, (0.45, 0.22, 0.14), (*_DRY_GRAIN, ("friction", 0.55)))),
    (
        "flour",
        (
            600.0,
            (0.97, 0.96, 0.92),
            (
                ("friction", 0.6),
                ("yield_pressure", 2e3),
                ("tensile_yield_ratio", 0.25),
                ("hardening", 5.0),
                ("dilatancy", 1.0),
            ),
        ),
    ),
    *((name, (liquid.density, liquid.color, ())) for name, liquid in LIQUID_MATERIALS),
    (
        "embodiedswe_latte",
        (
            1000.0,
            (0.36, 0.22, 0.12),
            (
                ("friction", 0.0),
                ("viscosity", 3.0),
                ("damping", 0.02),
                ("yield_pressure", 1e15),
                ("tensile_yield_ratio", 1.0),
            ),
        ),
    ),
    ("honey", (1400.0, (0.90, 0.62, 0.15), (("viscosity", 50.0),))),
    (
        "ketchup",
        (
            1100.0,
            (0.72, 0.10, 0.08),
            (("yield_pressure", 1e10), ("yield_stress", 300.0), ("viscosity", 100.0)),
        ),
    ),
    ("dough", (1100.0, (0.93, 0.86, 0.70), (*_PLASTIC_SOLID, ("yield_stress", 1e3)))),
    (
        "embodiedswe_dough",
        (
            1100.0,
            (0.93, 0.87, 0.70),
            (
                ("young_modulus", 2e5),
                ("poisson_ratio", 0.45),
                ("yield_stress", 2e3),
                ("yield_pressure", 1e10),
                ("damping", 0.05),
                ("viscosity", 20.0),
            ),
        ),
    ),
    ("plasticine", (1800.0, (0.30, 0.55, 0.80), (*_PLASTIC_SOLID, ("yield_stress", 3e3)))),
    ("clay", (1900.0, (0.62, 0.40, 0.30), (*_PLASTIC_SOLID, ("yield_stress", 1e4)))),
    ("butter", (910.0, (0.98, 0.88, 0.45), (*_PLASTIC_SOLID, ("yield_stress", 300.0), ("viscosity", 20.0)))),
)


def cloth_preset(name):
    """Return the named membrane or tetrahedral fabric settings."""
    if get(FABRIC_SLAB_PRESETS, name) is not None or get(FOAM_PRESETS, name) is not None:
        return (("slab", name),)
    if name == "paper_label":
        return TAPE_BACKING
    settings = get(CLOTH_PRESETS, name)
    if settings is None:
        raise ValueError(f"Unknown cloth material preset {name!r}")
    return settings


def particle_preset(name):
    """Return density, RGB and per-particle material values in Newton 1.8 units."""
    settings = get(PARTICLE_PRESETS, name)
    if settings is None:
        raise ValueError(f"Unknown particle material preset {name!r}")
    density, color, overrides = settings
    material = tuple(
        (key, get(overrides, key, default) * (MPM_STRESS_SCALE if key in MPM_STRESS_FIELDS else 1.0))
        for key, default in MPM_DEFAULTS
    )
    liquid = liquid_material(name)
    if liquid:
        # The Alloy card specifies SI viscosity directly, independent of the RoboSimStudio version scale.
        # A liquid with an exposed surface supports compressive gauge pressure.
        si_values = (
            ("viscosity", liquid.viscosity),
            ("friction", liquid.dynamic_friction),
            ("tensile_yield_ratio", 0.0),
        )
        material = tuple((key, get(si_values, key, value)) for key, value in material)
    return density, color, material
