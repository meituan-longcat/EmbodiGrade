"""Install and verify the pinned CLI files for an SDK evaluation harness."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from urllib.request import urlopen

from tools.agent.core.sandbox import RUNTIMES
from tools.agent.core.settings import ROOT

WHEELS = {
    "codex": ("openai-codex-cli-bin", Path("codex_cli_bin")),
    "dsh": ("deepseek-harness-runtime-bin", Path("deepseek_harness_runtime/runtime")),
    "antigravity": ("google-antigravity", Path("google/antigravity")),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("harness", choices=tuple(sorted(RUNTIMES.keys() - {"replay"})))
    parser.add_argument("--source", type=Path, help="optional directory containing prepared runtimes")
    args = parser.parse_args()

    runtime = RUNTIMES[args.harness]
    root = ROOT / "runtime"
    destination = root / runtime.directory
    try:
        root.mkdir(exist_ok=True)
        if destination.exists():
            verify(destination, runtime)
        else:
            with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-") as directory:
                scratch = Path(directory)
                staged = scratch / runtime.directory
                if args.source:
                    install_from_source(args.source.resolve() / runtime.directory, staged, runtime)
                elif runtime.harness in WHEELS:
                    install_from_wheel(staged, runtime)
                else:
                    install_claude(scratch, staged, runtime)
                verify(staged, runtime)
                staged.rename(destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Ready: {runtime.harness} {runtime.version} at {destination}")


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory: Path, runtime) -> None:
    for file in runtime.files:
        path = directory / file.source
        if not path.is_file() or file_digest(path) != file.sha256:
            raise ValueError(f"Missing or invalid pinned CLI file: {path}")


def install_from_source(source: Path, target: Path, runtime) -> None:
    verify(source, runtime)
    for file in runtime.files:
        copy_file(source / file.source, target / file.source)


def install_from_wheel(target: Path, runtime) -> None:
    package, prefix = WHEELS[runtime.harness]
    wheel = distribution(package)
    required_version = runtime.archives[0].version
    if wheel.version != required_version:
        raise ValueError(f"{package} must be {required_version}, found {wheel.version}.")
    for file in runtime.files:
        relative = Path(file.source)
        member = prefix / (relative.name if runtime.harness == "dsh" else relative)
        copy_file(Path(wheel.locate_file(member)), target / relative)


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def install_claude(scratch: Path, target: Path, runtime) -> None:
    for prefix, archive in zip(("claude", "node"), runtime.archives, strict=True):
        download = scratch / f"{prefix}.tgz"
        with urlopen(archive.url, timeout=30) as response, download.open("xb") as stream:
            shutil.copyfileobj(response, stream)
        if file_digest(download) != archive.sha256:
            raise ValueError(f"Archive SHA-256 mismatch for {archive.package} {archive.version}.")
        with tarfile.open(download, mode="r:gz") as source:
            for file in runtime.files:
                relative = Path(file.source)
                if relative.parts[0] != prefix:
                    continue
                name = str(Path(*relative.parts[1:]))
                member = source.getmember(name)
                if not member.isfile():
                    raise ValueError(f"Expected a regular file in {archive.package}: {name}")
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as contents, path.open("xb") as stream:
                    shutil.copyfileobj(contents, stream)
                path.chmod(member.mode & 0o777)


if __name__ == "__main__":
    main()
