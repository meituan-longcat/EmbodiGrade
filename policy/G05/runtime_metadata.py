"""Keep the native startup banner robust to stripped distribution metadata."""
import json
from pathlib import Path

def configure_package_banner(native_root: Path) -> dict:
    from importlib.metadata import PackageNotFoundError, distribution
    from g05.utils.logging import banner
    import tomli
    metadata_path = None
    try:
        dist = distribution("g05")
        raw_version = dist.version
        metadata_path = str(dist._path)
    except PackageNotFoundError:
        raw_version = None
    project = tomli.loads((native_root/"pyproject.toml").read_text())["project"]
    source_version = project["version"]
    if project["name"] != "g05" or not isinstance(source_version,str) or not source_version:
        raise ValueError("Cannot establish native G05 source version")
    fallback = not isinstance(raw_version,str) or not raw_version
    if fallback:
        # Only the displayed package version changes. Model/config/load functions
        # and importlib.metadata itself remain untouched.
        banner._package_version = lambda: "v"+source_version
    receipt = {"scope":"startup banner package-version display only",
               "raw_distribution_version":raw_version,"distribution_metadata_path":metadata_path,
               "native_pyproject":str(native_root/"pyproject.toml"),"native_source_version":source_version,
               "fallback_applied":fallback,"displayed_version":banner._package_version(),
               "native_source_modified":False}
    print("G05_RUNTIME_PACKAGE_METADATA "+json.dumps(receipt),flush=True)
    return receipt
