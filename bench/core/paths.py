"""Locate task packages copied into benchmark suites."""

from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
SUITES = BENCH / "suites"
REAL_TABLETOP_50 = "real_tabletop_manipulation_50"
_ARCHIVED_SUITES = {"dailylife_50", "practical_tasks_50"}


def suites_root(root: Path) -> Path:
    """Use the suites subdirectory when present, or the supplied root directly."""
    suites = root / "suites"
    return suites if suites.is_dir() else root


def canonical_task_selector(selector: str) -> str:
    """Map selectors in archived evaluation records to the current suite directory."""
    parts = Path(selector).parts
    if parts and parts[0] in _ARCHIVED_SUITES:
        return str(Path(REAL_TABLETOP_50, *parts[1:]))
    for index in range(2, len(parts)):
        if parts[index - 2 : index] == ("bench", "suites") and parts[index] in _ARCHIVED_SUITES:
            return str(Path(*parts[:index], REAL_TABLETOP_50, *parts[index + 1 :]))
    return selector


def official_suite_path(selector: str, sim_root: str | None) -> Path | None:
    """Read an official selector relative to its recorded checkout's suites."""
    if not sim_root:
        return None
    path = Path(canonical_task_selector(selector))
    root = Path(sim_root) / "bench" / "suites"
    if not root.is_absolute() or ".." in root.parts or ".." in path.parts or not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    parts = relative.parts
    if not parts or parts[0] not in {"basic_skills_60", REAL_TABLETOP_50}:
        return None
    if len(parts) not in {1, 3} or (len(parts) == 3 and parts[2] != "task.toml"):
        return None
    return relative


def config_file(directory: Path, name: str, *, split: str = "eval") -> Path:
    """Resolve a suite directory, a task directory, or an explicit task.toml."""
    path = Path(canonical_task_selector(name)).expanduser()
    if not (path.is_absolute() or path.exists() or path.parts[:2] == ("bench", "suites")):
        base = (
            directory / "examples" if split == "examples" and path.parts[:1] != ("examples",) else directory
        )
        path = base / path
    package = path / "task.toml"
    return package if package.is_file() else path


def task_configs(directory: Path) -> tuple[Path, ...]:
    """List individual task packages in a suite or a directory of exported tasks."""
    return tuple(sorted(directory.glob("*/task.toml")))


def config_split(path: Path, root: Path = SUITES) -> str:
    """Group example configs separately from evaluation suites."""
    return "examples" if path.is_relative_to(root / "examples") else "eval"


def suite_configs(root: Path = SUITES, *, examples: bool = False) -> tuple[Path, ...]:
    """Discover the individual task packages installed directly under each suite."""
    paths = sorted(root.glob("*/*/task.toml"))
    return tuple(path for path in paths if examples or config_split(path, root) == "eval")
