"""Expose the Dual-YAM head camera under the native StarVLA sidecar alias."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


def add_head_camera(observation: dict) -> dict:
    vision = observation.get("vision", {})
    if "cam_high" not in vision or "cam_head" in vision or "head_camera" in vision:
        return observation
    return {**observation, "vision": {**vision, "cam_head": vision["cam_high"]}}


def main():
    entry = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(entry.parent))
    from XPolicyLab.policy.starVLA.model import Model

    convert = Model._convert_obs

    def convert_dual_yam(self, observation):
        return convert(self, add_head_camera(observation))

    Model._convert_obs = convert_dual_yam
    sys.argv = sys.argv[1:]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
