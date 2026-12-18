"""Alloy water at 25 degC and the red-wine look derived from it (see the materials NOTICE).

One immutable record per liquid, so MPM density/viscosity in physics and RTX liquid shading agree.
"""

from dataclasses import dataclass, replace

from sim.objects.materials.particles import ParticleThresholds, contained_particle_count, particle_coordinates
from sim.utils import get
from sim.utils.geometry import inside_bounds, inverse_transform_points, xy_radii


@dataclass(frozen=True)
class LiquidMaterial:
    density: float  # kg/m³
    viscosity: float  # Pa·s
    surface_tension: float  # N/m
    # The Alloy card also describes contact for its SPH solver. Its dimensionless adhesion
    # is distinct from Newton MPM's collider adhesion in Pa.
    static_friction: float
    dynamic_friction: float
    restitution: float
    adhesion: float
    color: tuple[float, float, float]  # Fast renderer and particle previews, linear RGB.
    ior: float
    roughness: float
    transmittance: tuple[float, float, float]  # Linear RGB after the reference path length.
    transmission_distance_cm: float


@dataclass(frozen=True)
class DielectricOptics:
    """RTX translucent dielectric optics for continuous liquid surfaces."""

    ior: float
    roughness: float
    transmittance: tuple[float, float, float]  # Linear RGB after the reference path length.
    transmission_distance_cm: float


WATER = LiquidMaterial(
    density=997.05,
    viscosity=0.00089,
    surface_tension=0.07197,
    static_friction=0.0,
    dynamic_friction=0.0,
    restitution=0.0,
    adhesion=0.05,
    color=(0.55, 0.68, 0.80),
    ior=1.333,
    roughness=0.005,
    # Alloy's water look specifies sRGB transmittance through one metre.
    transmittance=tuple(((c + 0.055) / 1.055) ** 2.4 for c in (0.90, 0.97, 0.98)),
    transmission_distance_cm=100.0,
)
RED_WINE = replace(
    WATER,
    color=(0.30, 0.02, 0.05),
    ior=1.34,
    roughness=0.0,
    # Decadic absorbance at red, green and blue wavelengths through one centimetre.
    transmittance=tuple(10**-a for a in (0.8, 3.6, 3.3)),
    transmission_distance_cm=1.0,
)
HONEY_OPTICS = DielectricOptics(
    ior=1.49,
    roughness=0.015,
    # Luminous golden-amber transmittance over 1.5 cm: stays bright honey-gold even in deeper pools.
    transmittance=(0.94, 0.68, 0.14),
    transmission_distance_cm=1.5,
)
LIQUID_MATERIALS = (("water", WATER), ("red_wine", RED_WINE))
DIELECTRIC_OPTICS = (*LIQUID_MATERIALS, ("honey", HONEY_OPTICS))
PARTICLE_ROUGHNESS = (
    ("embodiedswe_latte", 0.08),
    ("ketchup", 0.12),
    ("butter", 0.30),
    ("beans", 0.35),
    ("plasticine", 0.42),
    ("rice", 0.45),
    ("clay", 0.60),
    ("dough", 0.78),
    ("embodiedswe_dough", 0.78),
    ("rolled_oats", 0.78),
    ("sand", 0.85),
    ("flour", 0.92),
)
LIQUID_THRESHOLDS = ParticleThresholds()


def liquid_material(name: str | None) -> LiquidMaterial | None:
    return get(LIQUID_MATERIALS, name)


def liquid_optics(name: str | None) -> LiquidMaterial | DielectricOptics | None:
    """Return translucent dielectric optics for continuous liquid materials, without affecting physics."""
    return get(DIELECTRIC_OPTICS, name)


def particle_roughness(name: str | None, *, default: float | None = 0.12) -> float | None:
    """Return physically grounded surface roughness for named particle materials."""
    value = get(PARTICLE_ROUGHNESS, name)
    return default if value is None else value


def initial_serving(env, liquid, bottle):
    """Record which particles start inside the source bottle and their volume in millilitres."""
    local = particle_coordinates(env, liquid, bottle)
    lower, upper = env.bounds_local(bottle)
    points, _, volume = env.physics.particles(liquid)
    return inside_bounds(local, lower, upper), volume * 1e6 / len(points)


def delivered_serving(env, spec, initial_particles, particle_ml):
    """Measure source liquid delivered to the cup in millilitres."""
    liquid, _, cup, profile = spec
    return particle_ml * contained_particle_count(
        env, liquid, cup, profile, env.particle_positions(liquid), mask=initial_particles
    )


def particles_in_cylindrical_vessel(points, pose, dimensions_m, *, thresholds=LIQUID_THRESHOLDS):
    """Identify particles inside the vessel in its frame with 2 cm slack above the rim."""
    radius, height = dimensions_m
    local = inverse_transform_points(pose, points)
    return (xy_radii(local) < radius) & (local[:, 2] > 0) & (local[:, 2] < height + thresholds.cylinder_rim_m)
