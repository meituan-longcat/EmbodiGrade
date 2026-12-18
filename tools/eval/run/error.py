"""Classify evaluation worker failures and decide how to score or retry each episode."""

import re
from dataclasses import dataclass

from tools.agent.core.error import (
    MODEL_VERSION_MISMATCH,
    PROVIDER_CONTENT_FILTER,
    RETRYABLE_PROVIDER_ERRORS,
    TrialError,
)

PROVIDER_INTERRUPTS = frozenset((*RETRYABLE_PROVIDER_ERRORS, PROVIDER_CONTENT_FILTER, MODEL_VERSION_MISMATCH))


@dataclass(frozen=True)
class ErrorPolicy:
    retry: bool
    grade: bool
    reward_valid: bool
    stop_run: bool = False


_GROUPS = (
    (
        ErrorPolicy(False, True, True),
        (
            None,
            "max_inference_steps",
            "cost_exhausted",
            "context_limit",
            "max_output_tokens",
            "refusal",
            "cli_exit",
            "agent_ended",
        ),
    ),
    (
        ErrorPolicy(True, False, False),
        (
            "worker_crash",
            "numerical_error",
            "worker_timeout",
            "gpu_oom",
            "agent_oom",
            "sandbox_build",
            "boundary_probe",
            "mcp_error",
            "recording_error",
        ),
    ),
    (ErrorPolicy(True, False, False), RETRYABLE_PROVIDER_ERRORS),
    (ErrorPolicy(False, False, False, stop_run=True), ("authentication", "model_not_found", "configuration")),
    (
        ErrorPolicy(False, False, False),
        (PROVIDER_CONTENT_FILTER, MODEL_VERSION_MISMATCH, "unknown", "interrupted"),
    ),
)
ERROR_POLICIES = {name: rule for rule, names in _GROUPS for name in names}

_GPU_OOM = re.compile(
    r"CUDA_ERROR_OUT_OF_MEMORY|cuda.*out of memory|cuda error 2:|VK_ERROR_OUT_OF_DEVICE_MEMORY", re.I
)


def policy_for(error_type):
    return ERROR_POLICIES.get(error_type, ERROR_POLICIES["unknown"])


def stop_error_type(reason):
    return reason if reason in {"max_inference_steps", "cost_exhausted", "agent_ended"} else None


def worker_exception(error):
    if isinstance(error, TrialError):
        return error
    if isinstance(error, FloatingPointError):
        return TrialError("numerical_error", str(error))
    name = (
        "gpu_oom" if _GPU_OOM.search(str(error)) or type(error).__name__ == "OutOfMemoryError" else "unknown"
    )
    return TrialError(name, f"{type(error).__name__}: {error}")
