"""Resolve registered object locations and read their package-authored physical defaults on demand."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Literal

from pxr import Usd, UsdGeom, UsdPhysics

from sim.objects.package import (
    MANIFEST,
    USD_ENTRY,
    read_manifest,
    read_package,
    runtime_fields,
    validate_joint_properties,
)
from sim.utils import ASSETS, freeze
from sim.utils.registry import Registry

OBJECT_ASSET_DIR = ASSETS / "objects"
ASSET_CATALOG = ASSETS / "catalog.json"
PROBE_ASSETS = Path("usd/probe")
ASSET_ID_PATTERN = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*\Z")
AssetLoadType = Literal["rigid", "articulation", "deformable", "rod"]


@dataclass(frozen=True)
class ArticulationJointProperties:
    """Passive and driven joint settings in native units."""

    name: str
    joint_names: tuple[str, ...]
    static_friction: float = 0.1
    dynamic_friction: float = 0.1
    viscous_friction: float = 0.1
    stiffness: float = 0.0
    damping: float = 0.0
    effort_limit_sim: float | None = None
    target_position: float = 0.0


@dataclass(frozen=True)
class _ObjectRegistration:
    asset_id: str
    usd_path: Path
    source_dataset: str | None = None
    former_ids: tuple[str, ...] = ()
    former_directories: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class ObjectAsset(_ObjectRegistration):
    """Object identity, model location and package-authored physical settings."""

    load_type: AssetLoadType
    scale: tuple[float, float, float] | None
    mass: float | None
    disable_gravity: bool | None
    linear_damping: float | None
    angular_damping: float | None
    joint_pos: tuple[tuple[str, float], ...]
    joint_properties: tuple[ArticulationJointProperties, ...]
    # "." hides the asset by default. Other paths stay hidden when it is shown.
    studio_invisible_prims: tuple[str, ...]

    def package(self, path=None):
        """Read the owning package, including a delivered copy named by its canonical entry."""
        path = self.usd_path if path is None else path
        if package := _local_package(path, self.asset_id):
            return read_package(package)
        return read_package(ASSETS / asset_package_path(self.usd_path.relative_to(ASSETS)))


@dataclass(frozen=True)
class AssetReferences:
    """Canonical object IDs, package directories, and historical authoring references."""

    asset_ids: frozenset[str]
    directories: dict[str, tuple[str, ...]]
    historical_ids: dict[str, tuple[str, ...]]
    historical_directories: dict[str, tuple[str, ...]]

    @classmethod
    def from_entries(cls, entries: Iterable[dict]) -> AssetReferences:
        """Build the same reference indexes for simulator and catalog clients."""
        records = {entry["asset_id"]: entry for entry in entries}
        directories: dict[str, list[str]] = {}
        historical_ids: dict[str, list[str]] = {}
        historical_directories: dict[str, list[str]] = {}
        for asset_id, entry in records.items():
            if directory := object_directory(Path(entry["usd_path"])):
                directories.setdefault(directory, []).append(asset_id)
            for former in entry.get("former_ids", ()):
                historical_ids.setdefault(former, []).append(asset_id)
            for former in entry.get("former_directories", ()):
                historical_directories.setdefault(former, []).append(asset_id)
        return cls(
            frozenset(records),
            {name: tuple(ids) for name, ids in directories.items()},
            {name: tuple(ids) for name, ids in historical_ids.items()},
            {name: tuple(ids) for name, ids in historical_directories.items()},
        )

    def resolve(self, reference: str, *, version: int = 2) -> str | None:
        """Resolve a canonical ID, directory or historical alias."""
        _check_asset_id_version(version, reference)
        if reference.startswith("objects/"):
            directory = reference.removeprefix("objects/")
            return self._one(self.directories, directory) or self._one(self.historical_directories, directory)
        if reference in self.asset_ids:
            return reference
        return (
            self._one(self.historical_ids, reference)
            or self._one(self.directories, reference)
            or self._one(self.historical_directories, reference)
        )

    @staticmethod
    def _one(index: Mapping[str, tuple[str, ...]], reference: str) -> str | None:
        ids = index.get(reference, ())
        if len(ids) > 1:
            raise ValueError(
                f"Ambiguous object reference {reference!r}; use one of these canonical IDs: {sorted(ids)}"
            )
        return ids[0] if ids else None


def asset_id_version(document: Mapping, location: str | Path) -> int:
    """Return the supported asset ID version for a scene."""
    version = document.get("asset_id_version", 2)
    _check_asset_id_version(version, location)
    return version


def catalog_object_entries(document):
    """Iterate the location and alias registrations in the object catalog."""
    return iter(document["assets"])


def object_package_path(usd_path: Path) -> Path | None:
    """Locate the relative package of a flat or tagged object USD."""
    parts = usd_path.parts
    if usd_path.is_absolute() or len(parts) < 3 or parts[0] != "objects" or ".." in parts:
        return None
    boundary = next((i for i in range(2, min(len(parts) - 1, 5)) if parts[i] == "usd"), 2)
    if all(ASSET_ID_PATTERN.fullmatch(name) for name in parts[1:boundary]):
        return Path(*parts[:boundary])
    return None


def asset_package_path(usd_path: Path) -> Path:
    """Locate an object, room part or robot package from its relative USD path."""
    parts = usd_path.parts
    if usd_path.is_absolute() or ".." in parts or len(parts) < 3:
        raise ValueError(f"Invalid relative asset path: {usd_path}")
    if package := object_package_path(usd_path):
        return package
    if parts[0] == "objects":
        raise ValueError(f"Invalid object package path: {usd_path}")
    if parts[0] == "rooms":
        return _package_directory(usd_path)
    return Path(*parts[:2])


def asset_relative_path(path: Path) -> Path | None:
    """Recover an asset path's catalog location across a linked object directory."""
    if path.is_relative_to(ASSETS):
        return path.relative_to(ASSETS)
    objects = OBJECT_ASSET_DIR.resolve()
    if path.is_relative_to(objects):
        return Path("objects") / path.relative_to(objects)
    return None


def object_directory(usd_path: Path) -> str | None:
    """Return the current object package reference relative to objects/."""
    package = object_package_path(usd_path)
    return package.relative_to("objects").as_posix() if package else None


def former_asset_path(relative: Path, asset: _ObjectRegistration) -> Path | None:
    """Look up an old package member in its current location before using the canonical entry."""
    if relative.is_absolute() or ".." in relative.parts:
        return None
    packaged_prefixes = sorted(
        (Path("objects", name) for name in asset.former_directories if name),
        key=lambda path: -len(path.parts),
    )
    current = asset.usd_path.relative_to(ASSETS)
    package = asset_package_path(current)
    for old in packaged_prefixes:
        if relative.is_relative_to(old):
            candidate = ASSETS / package / relative.relative_to(old)
            if candidate.is_file():
                return candidate
    return None


class ObjectRegistry:
    """Registry of packaged scene assets, keyed by stable asset ID."""

    def get(self, asset_id: str, *, version: int = 2, path: Path | None = None) -> ObjectAsset:
        """Return one installed registered or portable object."""
        _check_asset_id_version(version, asset_id)
        if path and (package := _local_package(path, asset_id)):
            if package / USD_ENTRY != path:
                raise ValueError(f"{path}: expected {package / USD_ENTRY} for {asset_id!r}")
            registration = _ObjectRegistration(asset_id, path)
            asset = _read_asset(registration, package, _file_revision(package / MANIFEST))
        else:
            asset = self.describe(asset_id, version=version)
        _require_local_asset(asset.asset_id, asset.usd_path)
        return asset

    def describe(self, asset_id: str, *, version: int = 2) -> ObjectAsset:
        """Read the registered manifest without requiring the model to be installed."""
        registrations, references = self._index
        identity = references.resolve(asset_id, version=version)
        registration = registrations.require(identity if identity is not None else asset_id, "object")
        path = registration.usd_path
        relative = path.relative_to(ASSETS)
        root = (ASSETS / relative.parts[0]).resolve()
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Asset escapes the local catalog: {path}")
        package = ASSETS / asset_package_path(relative)
        return _read_asset(registration, package, _file_revision(package / MANIFEST))

    def resolve(self, asset_id: str, *, version: int = 2) -> str | None:
        """Resolve one ID or alias without opening its package manifest."""
        return self._index[1].resolve(asset_id, version=version)

    @property
    def registered_paths(self) -> dict[str, Path]:
        """Return canonical IDs and their installed path locations from the catalog."""
        return {asset_id: asset.usd_path for asset_id, asset in self._index[0].items()}

    def former_path(self, relative: Path, *, version: int = 2) -> Path | None:
        """Resolve a relocated member whose reference does not name an asset ID."""
        _check_asset_id_version(version, relative)
        parts = relative.parts
        if relative.is_absolute() or ".." in parts or len(parts) < 3 or parts[0] != "objects":
            return None
        registrations, references = self._index
        for boundary in range(len(parts) - 1, 1, -1):
            owner = Path(*parts[:boundary]).as_posix()
            if (identity := references.resolve(owner, version=version)) and (
                path := former_asset_path(relative, registrations.require(identity, "object"))
            ):
                return path
        return None

    def former_ids(self, asset_id: str) -> tuple[str, ...]:
        """Return the historical IDs of a canonical object, if it is registered."""
        asset = self._index[0].get(asset_id)
        return asset.former_ids if asset is not None else ()

    @property
    def names(self) -> tuple[str, ...]:
        """Return registered asset IDs in declaration order."""
        return self._index[0].names

    @property
    def _index(self) -> tuple[Registry[_ObjectRegistration], AssetReferences]:
        # Resident editors see atomic catalog and manifest updates.
        return self._read_objects(_file_revision(ASSET_CATALOG))

    @staticmethod
    @lru_cache(maxsize=1)
    def _read_objects(_revision) -> tuple[Registry[_ObjectRegistration], AssetReferences]:
        if not OBJECT_ASSET_DIR.is_dir():
            raise FileNotFoundError(f"Object asset directory does not exist: {OBJECT_ASSET_DIR}")

        entries = tuple(catalog_object_entries(json.loads(ASSET_CATALOG.read_bytes())))
        registrations = Registry[_ObjectRegistration]()
        for entry in entries:
            identity = entry["asset_id"]
            if not isinstance(identity, str) or ASSET_ID_PATTERN.fullmatch(identity) is None:
                raise ValueError(f"Invalid object asset id {identity!r}; expected lowercase snake_case")
            if identity in registrations:
                raise ValueError(f"Duplicate object asset id {identity!r}")
            dataset = entry.get("source_dataset")
            if dataset is not None and (
                not isinstance(dataset, str) or not ASSET_ID_PATTERN.fullmatch(dataset)
            ):
                raise ValueError(f"Invalid source dataset {dataset!r} for {identity!r}")
            usd = Path(entry["usd_path"])
            asset_package_path(usd)
            registrations.add(
                identity,
                _ObjectRegistration(
                    identity,
                    ASSETS / usd,
                    dataset,
                    tuple(entry.get("former_ids", ())),
                    tuple(entry.get("former_directories", ())),
                ),
            )
        if not registrations:
            raise RuntimeError(f"No object assets registered under {OBJECT_ASSET_DIR}")

        return registrations, AssetReferences.from_entries(entries)


def _check_asset_id_version(version: int, location: str | Path) -> None:
    if type(version) is not int or version != 2:
        raise ValueError(f"{location}: invalid asset_id_version {version!r}; expected 2")


def _file_revision(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@cache
def _require_local_asset(name, path):
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Asset {name!r} requires a local regular file: {path}")


def _package_directory(path):
    return path.parent.parent if path.parent.name == "usd" else path.parent


def _local_package(path, asset_id):
    package = _package_directory(path)
    if package.name != asset_id:
        return None
    relative = asset_relative_path(path)
    if relative is None:
        return package
    owner = object_package_path(relative)
    if owner is not None and package.parent.resolve() == (ASSETS / owner / PROBE_ASSETS).resolve():
        return package
    return None


@lru_cache(maxsize=4096)
def _read_asset(registration, package, _revision):
    manifest = read_manifest(package)
    if manifest["id"] != registration.asset_id:
        raise ValueError(f"{package / MANIFEST}: expected asset ID {registration.asset_id!r}")
    fields = {key: freeze(value) for key, value in runtime_fields(manifest, include_defaults=True).items()}
    if type(fields["scale"]) in (float, int):
        fields["scale"] = (float(fields["scale"]),) * 3
    fields["joint_properties"] = tuple(
        ArticulationJointProperties(**dict(p)) for p in fields["joint_properties"]
    )
    _validate_joint_properties(registration.asset_id, fields["load_type"], fields["joint_properties"])
    return ObjectAsset(
        registration.asset_id,
        registration.usd_path,
        registration.source_dataset,
        registration.former_ids,
        registration.former_directories,
        **fields,
    )


def parse_joint_properties(
    asset_id: str,
    load_type: AssetLoadType,
    entries: object,
    *,
    location: str = "joint_properties",
) -> tuple[ArticulationJointProperties, ...]:
    """Validate and parse joint property entries into immutable records."""
    validate_joint_properties(entries, location=location)
    parsed = tuple(
        ArticulationJointProperties(**{**dict(entry), "joint_names": tuple(entry["joint_names"])})
        for entry in entries
    )
    _validate_joint_properties(asset_id, load_type, parsed)
    return parsed


def _validate_joint_properties(asset_id, load_type, properties):
    if not properties:
        return
    if load_type != "articulation":
        raise ValueError(f"Non-articulated object {asset_id!r} cannot define joint properties")
    property_names = [prop.name for prop in properties]
    joint_names = [joint_name for prop in properties for joint_name in prop.joint_names]
    if len(property_names) != len(set(property_names)):
        raise ValueError(f"Object {asset_id!r} has duplicate joint property names")
    if len(joint_names) != len(set(joint_names)):
        raise ValueError(f"Object {asset_id!r} has overlapping joint properties")
    if any((prop.stiffness > 0 or prop.damping > 0) and prop.effort_limit_sim is None for prop in properties):
        raise ValueError(f"Object {asset_id!r} has joint drives without effort limits")


OBJECTS = ObjectRegistry()


def articulation_joint_names(
    asset_id: str, asset_path: Path | None = None, *, angular_axes=False
) -> tuple[str, ...]:
    """Read scalar articulation joint names without starting simulation.

    Args:
        asset_id: Registered articulation asset ID.
        asset_path: Optional concrete USD path used by recorded scenes.

    Returns:
        Names of authored revolute and prismatic joints.
    """
    asset = OBJECTS.get(asset_id, path=asset_path)
    return _articulation_joint_names(asset_path or asset.usd_path, angular_axes)


@cache
def _articulation_joint_names(asset_path, angular_axes):
    stage = Usd.Stage.Open(str(asset_path))
    names = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            names.append(prim.GetName())
        elif angular_axes and prim.GetTypeName() == "PhysicsJoint":
            for i, axis in enumerate(("rotX", "rotY", "rotZ")):
                limit = UsdPhysics.LimitAPI(prim, axis)
                if not limit or limit.GetLowAttr().Get() <= limit.GetHighAttr().Get():
                    names.append(f"{prim.GetName()}:{i}")
    return tuple(names)


def asset_local_bounds(
    asset_id: str,
    asset_path: Path | None = None,
    instance_scale: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Read default and render USD bounds in the asset's spawn frame, including instance scale."""
    asset = OBJECTS.get(asset_id, path=asset_path)
    scale = instance_scale or asset.scale or (1.0, 1.0, 1.0)
    return _asset_local_bounds(asset_id, asset_path or asset.usd_path, scale)


@cache
def _asset_local_bounds(asset_id, asset_path, scale):
    stage = Usd.Stage.Open(str(asset_path))
    if stage is None or not stage.GetDefaultPrim().IsValid():
        raise ValueError(f"Cannot read bounds for object asset {asset_id!r}")
    bounds = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedBox()
    )
    minimum = tuple(value * factor for value, factor in zip(bounds.GetMin(), scale, strict=True))
    maximum = tuple(value * factor for value, factor in zip(bounds.GetMax(), scale, strict=True))
    if any(not math.isfinite(value) for value in (*minimum, *maximum)):
        raise ValueError(f"Object asset {asset_id!r} has non-finite bounds")
    return minimum, maximum


__all__ = [
    "ArticulationJointProperties",
    "AssetLoadType",
    "OBJECTS",
    "ObjectAsset",
    "ObjectRegistry",
    "articulation_joint_names",
    "asset_local_bounds",
]
