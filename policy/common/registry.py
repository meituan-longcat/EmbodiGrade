"""Shared model profiles and source revisions of the bundled implementations."""

import json
from pathlib import Path

POLICY_ROOT = Path(__file__).resolve().parents[1]
PROFILES = json.loads((POLICY_ROOT / "configs/models.json").read_text(encoding="utf-8"))


def source_revision(model, component="XPolicyLab"):
    return PROFILES[model]["sources"][component]


def training_runtime(model, root):
    """Preserve the original training identities when moving a packaged checkout."""
    profile = PROFILES[model]
    if not root.resolve().is_relative_to(POLICY_ROOT / model / "runtime"):
        return None
    template = profile.get("training_runtime")
    return template.format_map(profile["sources"]) if template else None
