"""Paths and native OpenPI environment for the Pi05 package."""

import os
import subprocess
from pathlib import Path

from policy.common.prepare_data import dataset_matches, dataset_robot
from policy.common.registry import source_revision

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = MODEL_ROOT / "config.toml"
BUNDLED_NATIVE = MODEL_ROOT / "runtime/XPolicyLab"
BUNDLED_OPENPI = BUNDLED_NATIVE / "policy/Pi_05/openpi"
BUNDLED_PYTHON = MODEL_ROOT / ".venv/bin/python"
LEGACY_PYTHON = BUNDLED_OPENPI / ".venv/bin/python"
if not BUNDLED_PYTHON.is_file() and LEGACY_PYTHON.is_file():
    BUNDLED_PYTHON = LEGACY_PYTHON


def selection_robot(version, profile):
    robot = dataset_robot(version)
    expected = profile["arx_x5" if robot == "arx_x5" else "selection"]["dataset_version"]
    if not dataset_matches(version, expected):
        raise ValueError("Selection does not match the configured dataset version")
    return robot


def native_checkout(root, config):
    if root == BUNDLED_NATIVE:
        revision = source_revision("Pi_05")
        if revision != config["revision"]:
            raise ValueError(f"Bundled Pi05 source differs from configured revision {config['revision']}")
        return revision
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != config["revision"]:
        raise ValueError(f"Native checkout revision {revision} differs from {config['revision']}")
    changed = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "status",
            "--short",
            "--untracked-files=no",
            "--",
            "policy/Pi_05/sft",
            "policy/Pi_05/openpi",
            "utils",
        ],
        text=True,
    )
    if changed:
        raise ValueError("Native Pi05 sources differ from the configured revision")
    return revision


def native_environment(root, run):
    # Native converters import XPolicyLab by name. Use a run-local import link
    # so the user may keep the dependency checkout under any directory name.
    import_root = run / ".native-import"
    import_root.mkdir(parents=True, exist_ok=True)
    link = import_root / "XPolicyLab"
    if not link.is_symlink():
        link.symlink_to(root, target_is_directory=True)
    if link.resolve() != root:
        raise ValueError("Run directory identifies another native checkout")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(root / "policy/Pi_05/openpi/src"), str(import_root)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env
