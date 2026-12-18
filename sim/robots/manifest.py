"""Read the package manifest shared by robot loading, queries and admission."""

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator
from jsonschema.validators import extend

ROBOT_MANIFEST = "robot.yaml"
_ROBOT_SCHEMA = Path(__file__).with_name("robot.schema.json")


@dataclass(frozen=True)
class PostureBound:
    """Soft linear-combination interval on a part's joint coordinates (rad or m)."""

    coeffs: tuple[float, ...]
    weight: float
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class IKPosture:
    """Soft posture preference and canonical seeds for IK chains containing this part."""

    qpos: tuple[float, ...] = ()
    weight: tuple[float, ...] = ()
    bounds: tuple[PostureBound, ...] = ()
    seeds: tuple[tuple[float, ...], ...] = ()
    continuity_weight: float = 0.25


def parse_ik_posture(raw, dof, path, part_name):
    """Validate and freeze optional per-part IK posture preferences."""
    if raw is None:
        return None
    qpos = tuple(float(v) for v in raw.get("qpos", ()))
    if qpos and len(qpos) != dof:
        raise ValueError(f"{path} ({part_name}.ik_posture.qpos): expected {dof} values")
    if "weight" in raw:
        if not qpos:
            raise ValueError(f"{path} ({part_name}.ik_posture.weight): requires qpos")
        weight = tuple(float(v) for v in raw["weight"])
        if len(weight) != dof:
            raise ValueError(f"{path} ({part_name}.ik_posture.weight): expected {dof} values")
    else:
        weight = (1.0,) * dof if qpos else ()
    bounds = []
    for index, entry in enumerate(raw.get("bounds", ())):
        coeffs = tuple(float(v) for v in entry["coeffs"])
        if len(coeffs) != dof:
            raise ValueError(f"{path} ({part_name}.ik_posture.bounds[{index}].coeffs): expected {dof} values")
        lower = float(entry["min"]) if "min" in entry else None
        upper = float(entry["max"]) if "max" in entry else None
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(f"{path} ({part_name}.ik_posture.bounds[{index}]): min exceeds max")
        bounds.append(PostureBound(coeffs, float(entry["weight"]), lower, upper))
    seeds = []
    for index, seed in enumerate(raw.get("seeds", ())):
        values = tuple(float(v) for v in seed)
        if len(values) != dof:
            raise ValueError(f"{path} ({part_name}.ik_posture.seeds[{index}]): expected {dof} values")
        seeds.append(values)
    return IKPosture(
        qpos=qpos,
        weight=weight,
        bounds=tuple(bounds),
        seeds=tuple(seeds),
        continuity_weight=float(raw.get("continuity_weight", IKPosture.continuity_weight)),
    )


def read_robot_manifest(package: Path) -> dict:
    """Read a typed robot manifest and require its ID to match the package."""
    path = package / ROBOT_MANIFEST
    return decode_robot_manifest(path.read_bytes(), path)


def decode_robot_manifest(content: bytes | str, path: Path) -> dict:
    """Validate proposed content without writing the manifest."""
    document = yaml.load(content, Loader=yaml.CSafeLoader)
    if error := next(_manifest_validator().iter_errors(document), None):
        field = ".".join(map(str, error.absolute_path))
        label = f"{path} ({field})" if field else path
        raise ValueError(f"{label}: {error.message}")
    if document["id"] != path.parent.name:
        raise ValueError(f"{path}: expected robot ID {path.parent.name!r}")
    return document


@cache
def _manifest_validator():
    def finite_number(checker, value):
        return Draft202012Validator.TYPE_CHECKER.is_type(value, "number") and (
            not isinstance(value, float) or math.isfinite(value)
        )

    type_checker = Draft202012Validator.TYPE_CHECKER.redefine("number", finite_number)
    return extend(Draft202012Validator, type_checker=type_checker)(json.loads(_ROBOT_SCHEMA.read_bytes()))
