"""Shared benchmark definitions."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bench.core.task import Task  # noqa: PLC0415 Expose Task to type checkers without importing it at runtime.

__all__ = ("Task",)


def __getattr__(name):
    # Importing the benchmark paths should not start the simulator.
    if name == "Task":
        from bench.core.task import Task  # noqa: PLC0415 Load the simulator only for Task.

        globals()[name] = Task
        return Task
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
