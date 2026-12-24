"""Registered EmbodiGrade object and robot content."""

from pathlib import Path

from eva_sim.content.objects import (
    OBJECTS,
    ArticulationJointProperties,
    ObjectAsset,
    ObjectRegistry,
)
from eva_sim.content.robots import ROBOTS, Arm, CameraConfig, Robot, RobotRegistry

CONTENT_DIR = Path(__file__).resolve().parent
ASSET_DIR = CONTENT_DIR.parents[1] / "assets"

__all__ = [
    "ASSET_DIR",
    "ArticulationJointProperties",
    "CONTENT_DIR",
    "CameraConfig",
    "OBJECTS",
    "ROBOTS",
    "Arm",
    "ObjectAsset",
    "ObjectRegistry",
    "Robot",
    "RobotRegistry",
]
