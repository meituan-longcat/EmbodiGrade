"""Validate the shared object manifest and load its physical assets and behavior."""

import builtins
import copyreg
import hashlib
import json
import math
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cache, lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import RLock

import yaml
from jsonschema import Draft202012Validator
from jsonschema.validators import extend

from sim.objects.behaviors import Behavior
from sim.objects.materials.presets import read_material
from sim.utils import freeze

MANIFEST = "object.yaml"
USD_ENTRY = "usd/object.usda"
_OBJECT_SCHEMA = Path(__file__).with_name("object.schema.json")
_MODULE_LOCK = RLock()


class _PackageBehaviorType(type):
    """Metaclass for package-authored Behavior classes so copyreg dispatches custom pickling."""


@dataclass(frozen=True)
class ObjectPackage:
    materials: tuple = ()
    behavior: type[Behavior] | None = None
    params: dict = field(default_factory=dict)
    geometry: tuple = ()
    finger_collision: bool = True

    def instance_params(self, owner, overrides):
        """Overlay the instance's role bindings and initial values on the asset's physical defaults."""
        return freeze(_merge_params(_bound_value(self.params, owner), overrides))


@cache
def object_schema() -> dict:
    """Return the common object manifest schema."""
    return json.loads(_OBJECT_SCHEMA.read_bytes())


def read_manifest(package: Path) -> dict:
    """Read and validate a package manifest."""
    path = package / MANIFEST
    info = path.stat()
    return deepcopy(_read_manifest(path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)))


def decode_manifest(content: bytes | str, *, location: Path | str = MANIFEST) -> dict:
    """Decode a manifest or report the invalid field and its location."""
    document = yaml.load(content, Loader=yaml.CSafeLoader)
    if error := next(_manifest_validator().iter_errors(document), None):
        field = ".".join(map(str, error.absolute_path))
        label = f"{location} ({field})" if field else location
        raise ValueError(f"{label}: {error.message}")
    return document


def runtime_fields(manifest: dict, *, include_defaults: bool = False) -> dict:
    """Return the physical fields that feed the object registry."""
    properties = object_schema()["properties"]
    return {
        key: manifest.get(key, prop["default"])
        for key, prop in properties.items()
        if prop.get("x-runtime") and (include_defaults or key in manifest)
    }


def read_package(package: Path) -> ObjectPackage:
    if not (package / MANIFEST).is_file():
        return ObjectPackage()
    return _decode(package, read_manifest(package))


def load_behavior(package: str | Path) -> type[Behavior]:
    """Load and return the Behavior class declared by one object package."""
    behavior = read_package(Path(package)).behavior
    if behavior is None:
        raise ValueError(f"{package}: package declares no behavior")
    return behavior


def behavior_template(asset_id: str) -> Path:
    """Resolve a reviewed asset implementation for a data-only behavior binding."""
    from sim.objects.registry import OBJECTS  # noqa: PLC0415 Resolve after the registry has loaded.

    identity = OBJECTS.resolve(asset_id)
    if identity != asset_id or not identity:
        raise ValueError(f"Unknown canonical behavior template: {asset_id!r}")
    package = OBJECTS.registered_paths[identity].resolve().parent.parent
    spec = read_manifest(package).get("behavior", {})
    if "script" not in spec:
        raise ValueError(f"{asset_id!r} does not declare a behavior implementation.")
    return package


@lru_cache(maxsize=4096)
def _read_manifest(path, _revision):
    return decode_manifest(path.read_bytes(), location=path)


def validate_joint_properties(entries: object, *, location: str = "joint_properties") -> None:
    """Validate a sequence of joint property overrides against the shared object schema."""
    value = list(entries) if isinstance(entries, tuple) else entries
    if error := next(_joint_properties_validator().iter_errors(value), None):
        field = ".".join(map(str, error.absolute_path))
        label = f"{location} ({field})" if field else location
        raise ValueError(f"{label}: {error.message}")


@cache
def _finite_number_validator():
    def finite_number(checker, value):
        return Draft202012Validator.TYPE_CHECKER.is_type(value, "number") and (
            not isinstance(value, float) or math.isfinite(value)
        )

    # YAML supports infinities and NaN, which are not JSON Schema numbers.
    type_checker = Draft202012Validator.TYPE_CHECKER.redefine("number", finite_number)
    return extend(Draft202012Validator, type_checker=type_checker)


@cache
def _manifest_validator():
    return _finite_number_validator()(object_schema())


@cache
def _joint_properties_validator():
    schema = object_schema()
    joint_schema = {
        "$schema": schema["$schema"],
        "$defs": schema["$defs"],
        "type": "array",
        "items": {"$ref": "#/$defs/jointProperties"},
    }
    return _finite_number_validator()(joint_schema)


def _merge_params(default, override):
    if not isinstance(default, dict) or not isinstance(override, dict):
        return override
    return default | {key: _merge_params(default.get(key), value) for key, value in override.items()}


def _bound_value(value, owner):
    if isinstance(value, dict):
        return {
            key: owner if key == "entity" and item == "." else _bound_value(item, owner)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_bound_value(item, owner) for item in value]
    return value


def _decode(package, doc):
    materials = tuple((name, read_material(name, value)) for name, value in doc.get("materials", {}).items())
    geometry = doc.get("geometry", {})
    finger_collision = doc.get(
        "finger_collision", object_schema()["properties"]["finger_collision"]["default"]
    )
    if "behavior" not in doc:
        return ObjectPackage(materials, geometry=freeze(geometry), finger_collision=finger_collision)
    spec = doc["behavior"]
    if template := spec.get("template_asset"):
        implementation = behavior_template(template)
        trusted = read_manifest(implementation)["behavior"]
        params = _merge_params(trusted.get("params", {}), spec.get("params", {}))
        path = implementation / trusted["script"]
    else:
        implementation = package
        params = spec.get("params", {}).copy()
        path = package / spec["script"]
    if path.is_symlink():
        raise ValueError(f"{path}: expected a regular package file")
    with _MODULE_LOCK:
        factory = _script(implementation.resolve(), path.resolve(), path.read_bytes())
    for key in factory.config_files:
        if key in params:
            member = Path(params[key])
            owner = package if key in spec.get("params", {}) or implementation == package else implementation
            path = (owner / member).resolve(strict=True)
            if member.is_absolute() or not path.is_relative_to(owner.resolve()) or not path.is_file():
                raise ValueError(f"{package}: behavior.params.{key} must name a file in the package")
            params[key] = str(path)
    return ObjectPackage(materials, factory, params, freeze(geometry), finger_collision)


@lru_cache(maxsize=256)
def _script(package, path, source):
    # Warp and dataclasses use the Python module to locate source and resolve annotations.
    name = "object_behavior_" + hashlib.sha256(bytes(path) + b"\0" + source).hexdigest()
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module

    def build_class(func, cls_name, *bases, metaclass=None, **kwargs):
        if metaclass is None and any(isinstance(base, type) and issubclass(base, Behavior) for base in bases):
            metaclass = _PackageBehaviorType
        if metaclass is None:
            return builtins.__build_class__(func, cls_name, *bases, **kwargs)
        return builtins.__build_class__(func, cls_name, *bases, metaclass=metaclass, **kwargs)

    namespace = vars(module)
    namespace["__builtins__"] = {**vars(builtins), "__build_class__": build_class}
    exec(compile(source, str(path), "exec"), namespace)
    classes = [
        value
        for value in namespace.values()
        if isinstance(value, type) and value.__module__ == name and issubclass(value, Behavior)
    ]
    if len(classes) != 1:
        raise ValueError(f"{path}: expected one Behavior subclass, found {len(classes)}")
    (factory,) = classes
    factory._package_dir = str(package)
    if not hasattr(factory, "mechanism"):
        factory.mechanism = re.sub(r"(?<!^)(?=[A-Z])", "_", factory.__name__).lower()
    return factory


def _reduce_package_behavior(cls):
    return (load_behavior, (cls._package_dir,))


copyreg.pickle(_PackageBehaviorType, _reduce_package_behavior)
