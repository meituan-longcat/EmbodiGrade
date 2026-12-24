"""Ordered success terms for the retail shopping-cart task."""

from __future__ import annotations

from functools import partial

import torch

from eva_sim.tasks.library.task_terms import TaskTerm, register_term

_STAGES = (
    "pull_cart",
    "pack_cola",
    "pack_biscuit",
    "pack_bottle",
    "push_cart",
)


def _initialize(term: TaskTerm, scene, robot, params: dict, subjects: list[str]) -> None:
    """Initialize common C03 contact and milestone settings."""
    arm = params.get("execution_arm", "either")
    subject_arms = {subject: arm for subject in subjects}
    subject_arms.update(params.get("subject_arms", {}))
    TaskTerm.__init__(
        term,
        scene,
        robot,
        {
            **params,
            "subjects": subjects,
            "subject_arms": subject_arms,
        },
    )


def _phase_condition(scene, *, term: TaskTerm, name: str) -> bool:
    del scene
    return term._diagnostics["phases"][name]


def _register(
    term: TaskTerm,
    name: str,
    after: tuple[str, ...] = (),
    visual_target: str | None = None,
) -> None:
    term.register_milestone(
        name,
        partial(_phase_condition, term=term, name=name),
        after=after,
        visual_target=visual_target,
    )


class _CartMotion:
    """Track directed rail motion and contact-driven operation evidence."""

    def __init__(
        self,
        term: TaskTerm,
        cart: str,
        joint: str,
        link: str,
        start: float,
        target: float,
        tolerance: float,
        arm: str,
    ) -> None:
        self.term = term
        self.cart = cart
        self.joint = joint
        self.link = link
        self.start = float(start)
        self.target = float(target)
        self.tolerance = float(tolerance)
        self.arm = arm if arm in {"either", "both"} else term.resolve_arm_name(term.robot, arm)
        if self.tolerance < 0:
            raise ValueError("Cart position tolerance must be nonnegative")
        if self.start == self.target:
            raise ValueError("Cart motion requires distinct start and target positions")
        term.require_joint(cart, joint)
        term.require_link(cart, link)
        self.direction = float(self.target > self.start) * 2.0 - 1.0
        self.required_progress = abs(self.target - self.start)
        self.active = False
        self.initial_position = 0.0
        self.maximum_progress = 0.0
        self.previous_progress = 0.0
        self.motion_contacted = False

    def _contact_satisfied(self, scene) -> bool:
        if self.arm == "both":
            return all(
                self.term.is_arm_contact(scene, self.cart, arm)
                for arm in self.term.robot.arms
            )
        if self.arm == "either":
            return any(
                self.term.is_arm_contact(scene, self.cart, arm)
                for arm in self.term.robot.arms
            )
        return self.term.is_arm_contact(scene, self.cart, self.arm)

    def reset(
        self, scene, active: bool, initial_position: float | None = None
    ) -> None:
        current_position, _ = self.term.joint_state(scene, self.cart, self.joint)
        self.initial_position = (
            current_position if initial_position is None else float(initial_position)
        )
        self.maximum_progress = 0.0
        self.previous_progress = 0.0
        self.motion_contacted = False
        self.active = active

    def observe(self, scene) -> dict:
        if not self.active:
            return {
                "active": False,
                "position": None,
                "velocity": None,
                "target_reached": False,
                "motion_contacted": False,
                "operated": False,
                "released": False,
            }
        position, velocity = self.term.joint_state(scene, self.cart, self.joint)
        progress = self.direction * (position - self.initial_position)
        if progress > self.previous_progress + 1e-06:
            self.motion_contacted |= self._contact_satisfied(scene)
        self.previous_progress = max(self.previous_progress, progress)
        self.maximum_progress = max(self.maximum_progress, progress)
        target_reached = abs(position - self.target) <= self.tolerance
        moved = self.maximum_progress >= self.required_progress - self.tolerance
        operated = moved and self.motion_contacted and target_reached
        return {
            "active": True,
            "position": position,
            "velocity": velocity,
            "maximum_progress": self.maximum_progress,
            "required_progress": self.required_progress,
            "target_reached": target_reached,
            "motion_contacted": self.motion_contacted,
            "moved": moved,
            "operated": operated,
            "released": self.term.is_released(scene, self.cart),
        }


class _ProductTransfer:
    """Track one product's placement into the cart and preserve its history."""

    def __init__(
        self,
        term: TaskTerm,
        subject: str,
        cart: str,
        cart_link: str,
        cart_region: dict,
        params: dict,
    ) -> None:
        self.term = term
        self.subject = subject
        self.cart = cart
        self.cart_link = cart_link
        term.require_entities(subject, cart)
        term.require_link(cart, cart_link)
        if term.scene.entity(subject).fixed:
            raise ValueError("Retail products must be dynamic")
        self.cart_bounds = term.resolve_region_bounds(term.scene, cart, cart_region)
        self.cart_tolerance = float(params.get("cart_containment_tolerance_m", 0.002))
        self.minimum_displacement = float(params.get("product_minimum_displacement_m", 0.02))
        if self.cart_tolerance < 0:
            raise ValueError("Product containment tolerance must be nonnegative")
        if self.minimum_displacement <= 0:
            raise ValueError("product_minimum_displacement_m must be positive")
        self.destination_completed = False
        self.initial_position = torch.zeros(3)
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.operation_started_step: int | None = None

    def reset(self, scene) -> None:
        self.destination_completed = False
        self.initial_position = self.term.entity_root_position(scene, self.subject).detach().clone()
        self.maximum_displacement = 0.0
        self.previous_displacement = 0.0
        self.motion_contacted = False
        self.operation_started_step = None

    def _inside_cart(self, scene) -> bool:
        return self.term.is_entity_fully_within_region(
            scene,
            self.term.scene,
            self.subject,
            self.cart,
            self.cart_bounds,
            margin=-self.cart_tolerance,
            target_link=self.cart_link,
        )

    def observe(self, scene) -> dict:
        position = self.term.entity_root_position(scene, self.subject)
        displacement = float(self.term.distance(position, self.initial_position))
        self.maximum_displacement = max(self.maximum_displacement, displacement)
        if displacement > self.previous_displacement + 1e-06:
            self.motion_contacted |= self.term.is_subject_arm_satisfied(self.subject)
        self.previous_displacement = max(self.previous_displacement, displacement)
        moved = self.maximum_displacement >= self.minimum_displacement
        if moved and self.operation_started_step is None:
            self.operation_started_step = self.term._step
        destination_ok = self._inside_cart(scene)
        released = self.term.is_released(scene, self.subject)
        placed = destination_ok
        if placed and released:
            self.destination_completed = True
        contact_satisfied = self.motion_contacted
        operated = moved and contact_satisfied and self.destination_completed
        retained = self.destination_completed and destination_ok and released
        return {
            "destination_ok": destination_ok,
            "destination_completed": self.destination_completed,
            "released": released,
            "placed": placed,
            "retained": retained,
            "maximum_displacement_m": self.maximum_displacement,
            "minimum_displacement_m": self.minimum_displacement,
            "moved": moved,
            "operation_started_step": self.operation_started_step,
            "contact_satisfied": contact_satisfied,
            "motion_contacted": self.motion_contacted,
            "operated": operated,
        }

class _C03CartTerm(TaskTerm):
    """Observe full or single-stage C03 actions for milestone confirmation."""

    def __init__(self, scene, robot, params: dict, full: bool) -> None:
        self.full = full
        self.phase = None if full else params["phase"]
        if self.phase is not None and self.phase not in _STAGES:
            raise ValueError(f"Unknown C03 phase: {self.phase}")
        self.cart = params["cart"]
        self.cart_joint = params["cart_joint"]
        self.cart_link = params["cart_link"]
        self.cola = params["cola"]
        self.biscuit = params["biscuit"]
        self.bottle = params["bottle"]
        self.center_position = float(params["center_position"])
        self.right_position = float(params["right_position"])
        self.left_position = float(params["left_position"])
        product_roles = (
            ("cola", "biscuit", "bottle")
            if full
            else (self.phase.removeprefix("pack_"),) if self.phase.startswith("pack_") else ()
        )
        _initialize(
            self,
            scene,
            robot,
            params,
            [self.cart, self.cola, self.biscuit, self.bottle]
            if full
            else [params[role] for role in product_roles] or [self.cart],
        )
        self.pull_motion = _CartMotion(
            self,
            self.cart,
            self.cart_joint,
            self.cart_link,
            self.right_position,
            self.center_position,
            float(params["cart_position_tolerance"]),
            params.get("pull_arm", "right_arm"),
        )
        self.push_motion = _CartMotion(
            self,
            self.cart,
            self.cart_joint,
            self.cart_link,
            self.center_position,
            self.left_position,
            float(params["cart_position_tolerance"]),
            params.get("push_arm", "either"),
        )
        cart_region = params["cart_region"]
        self.items = {
            name: _ProductTransfer(
                self,
                params[name],
                self.cart,
                self.cart_link,
                cart_region,
                params,
            )
            for name in product_roles
        }
        if self.full:
            for name, after, visual_target in (
                ("cart_centered", (), self.cart),
                ("cola_packed", ("cart_centered",), self.cola),
                ("biscuit_packed", ("cola_packed",), self.biscuit),
                ("bottle_packed", ("biscuit_packed",), self.bottle),
                ("cart_left", ("bottle_packed",), self.cart),
            ):
                _register(self, name, after, visual_target)
        else:
            _register(self, self._phase_milestone())

    def _phase_milestone(self) -> str:
        if self.full:
            return "cart_left"
        return {
            "pull_cart": "cart_centered",
            "pack_cola": "cola_packed",
            "pack_biscuit": "biscuit_packed",
            "pack_bottle": "bottle_packed",
            "push_cart": "cart_left",
        }[self.phase]

    def reset(self, scene) -> None:
        super().reset(scene)
        self.pull_motion.reset(scene, active=self.full or self.phase == "pull_cart")
        self.push_motion.reset(
            scene,
            active=self.full or self.phase == "push_cart",
            initial_position=self.center_position if self.full else None,
        )
        for item in self.items.values():
            item.reset(scene)

    def _phase_states(self, cart_pull: dict, cart_push: dict, items: dict) -> dict:
        if not self.full:
            if self.phase in {"pull_cart", "push_cart"}:
                motion = cart_pull if self.phase == "pull_cart" else cart_push
                completed = motion["operated"] and motion["released"]
            else:
                item = items[self.phase.removeprefix("pack_")]
                completed = item["operated"] and item["released"] and item["placed"]
            return {self._phase_milestone(): bool(completed)}
        cola, biscuit, bottle = (
            items["cola"],
            items["biscuit"],
            items["bottle"],
        )
        cart_centered = cart_pull["operated"] and cart_pull["released"]
        cola_packed = (
            cola["operated"]
            and cola["released"]
            and cola["destination_ok"]
        )
        biscuit_packed = biscuit["operated"] and biscuit["released"] and biscuit["destination_ok"]
        bottle_packed = bottle["operated"] and bottle["released"] and bottle["destination_ok"]
        cart_left = cart_push["target_reached"] and cart_push["released"]
        if self.ordered:
            biscuit_packed = cola["retained"] and biscuit_packed
            bottle_packed = cola["retained"] and biscuit["retained"] and bottle_packed
            cart_left = cart_left and all(item["retained"] for item in items.values())
        phases = {
            "cart_centered": cart_centered,
            "cola_packed": cola_packed,
            "biscuit_packed": biscuit_packed,
            "bottle_packed": bottle_packed,
            "cart_left": cart_left,
        }
        return phases

    def prepare_update(self, scene) -> None:
        cart_pull = self.pull_motion.observe(scene)
        cart_push = self.push_motion.observe(scene)
        items = {name: item.observe(scene) for name, item in self.items.items()}
        self._diagnostics = {
            "cart": {"pull": cart_pull, "push": cart_push},
            "items": items,
            "phases": self._phase_states(cart_pull, cart_push, items),
        }

    def final_condition(self, scene) -> bool:
        del scene
        if not self.full:
            return bool(
                self._diagnostics["phases"][self._phase_milestone()]
            )
        return bool(
            self._diagnostics["phases"]["cart_left"]
            and all(item["retained"] for item in self._diagnostics["items"].values())

        )


@register_term("composite_03_retail")
class C03CompositeRetailTerm(_C03CartTerm):
    """Evaluate the complete pull, pack, pack, pack, and push sequence."""

    def __init__(self, scene, robot, params: dict) -> None:
        super().__init__(scene, robot, params, full=True)


__all__ = [
    "C03CompositeRetailTerm",
]
