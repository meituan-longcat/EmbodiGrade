"""Native EmbodiGrade evaluation entry points and policy deployment profiles."""

SIM_TASK = "sim"
LEGACY_SIM_TASK = "eval_v1.9.1"


def canonical_task(name: str) -> str:
    """Map the historical suite name to its current label."""
    return SIM_TASK if name == LEGACY_SIM_TASK else name
