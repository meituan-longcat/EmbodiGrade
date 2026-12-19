"""Confirm lifting followed by released, stable tray placement."""

from __future__ import annotations



from eva_sim.tasks.library.task_terms import (
    RigidTransferObservation,
    SensorRequirement,
    TaskTerm,
    positive,
    register_term,
)


@register_term("dual_lift_and_place")
class DualLiftAndPlaceTerm(TaskTerm):
    """Record a simultaneous two-hand lift, then evaluate the resting pose relative to reset."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params)
        self.observation = RigidTransferObservation(self, params)
        self.distance = positive(params["distance_m"])
        self.register_milestone("dual_lift", self.milestone_lifted, 2)

    def sensor_requirements(self) -> tuple[SensorRequirement, ...]:
        return (*super().sensor_requirements(), *self.observation.sensors())

    def reset(self, scene) -> None:
        super().reset(scene)
        self.observation.reset(scene)

    def prepare_update(self, scene) -> None:
        values = self.observation.observe(scene)
        self._diagnostics = {
            "dual_held": all(self.observation.held(scene, arm) for arm in self.robot.arms),
            "lifted": values["lifted"],
            "horizontal_displacement_m": float(values["position_delta"][:2].norm()),
            "supported": values["supported"],
            "released": values["released"],
            "settled": values["settled"],
            "axis_up_cosine": values["axis_up_cosine"],
        }

    def milestone_lifted(self, scene) -> bool:
        return self._diagnostics["dual_held"] and self._diagnostics["lifted"]

    def final_condition(self, scene) -> bool:
        values = self._diagnostics
        return (
            values["horizontal_displacement_m"] >= self.distance
            and values["supported"] and values["released"] and values["settled"]
            and values["axis_up_cosine"] > 0.85
        )
