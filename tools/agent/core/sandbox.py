"""Pinned CLI runtimes, per-episode sandboxes and the boundary probe."""

import asyncio
import fcntl
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import uvicorn

from tools.agent.core.launcher import DEVICES, PORT, SELF_EXE_BINARIES, WORKDIR, socket_address
from tools.agent.core.settings import (
    ROOT,
)

# Pinned CLI distributions and their sandbox file layouts.


@dataclass(frozen=True)
class RuntimeArchive:
    package: str
    version: str
    url: str
    sha256: str


@dataclass(frozen=True)
class RuntimeFile:
    source: str
    sha256: str
    target: str | None = None


@dataclass(frozen=True)
class Runtime:
    harness: str
    name: str
    version: str
    directory: str
    entrypoint: str
    sdk: str
    protocol: str
    tool_prefix: str
    archives: tuple[RuntimeArchive, ...]
    files: tuple[RuntimeFile, ...]

    @classmethod
    def load(cls, harness):
        return RUNTIMES[harness]

    def copy_to(self, directory):
        """Copy and verify the selected files, returning the ELF files for ldd."""
        source_root = ROOT / "runtime" / self.directory
        elf_files = []
        for file in self.files:
            source = source_root / file.source
            target = directory / (file.target or file.source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            with target.open("rb") as stream:
                is_elf = stream.read(4) == b"\x7fELF"
                stream.seek(0)
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != file.sha256:
                raise ValueError(f"SHA-256 mismatch for {source} (expected {file.sha256}, got {actual})")
            if is_elf:
                elf_files.append(target)
        return elf_files


RUNTIMES = {
    "replay": Runtime(
        harness="replay",
        name="Recorded robot commands",
        version="1",
        directory="replay",
        entrypoint="bin/python3",
        sdk="",
        protocol="responses",
        tool_prefix="mcp__robot__",
        archives=(),
        files=(),
    ),
    "claudecode": Runtime(
        harness="claudecode",
        name="Claude Code",
        version="2.1.112",
        directory="claude-2.1.112-node-22.22.2",
        entrypoint="bin/claude",
        sdk="claude-agent-sdk",
        protocol="anthropic",
        tool_prefix="mcp__robot__",
        archives=(
            RuntimeArchive(
                package="@anthropic-ai/claude-code",
                version="2.1.112",
                url="https://registry.npmjs.org/@anthropic-ai/claude-code/-/claude-code-2.1.112.tgz",
                sha256="84379969ea53a0e5fd231a8f77debe4c7cb17dd971f4809d10d33f9aeca5de09",
            ),
            RuntimeArchive(
                package="node-linux-x64",
                version="22.22.2",
                url="https://registry.npmjs.org/node-linux-x64/-/node-linux-x64-22.22.2.tgz",
                sha256="76bd7ccf3d338b9a2407bf891424c92e1fd64163322a77d8e40341fe15bb7b66",
            ),
        ),
        files=(
            RuntimeFile(
                "claude/package/cli.js",
                "bc3358282800e3e99daa8e71ac5b7b1566bd0d7ca7eb94f714a7859365d3163f",
                "claude/cli.js",
            ),
            RuntimeFile(
                "claude/package/package.json",
                "56cd40fd6b7bb73da50ec9259805e3363150a5bc218b69d6dba5bd51a3f27cc0",
                "claude/package.json",
            ),
            RuntimeFile(
                "claude/package/vendor/ripgrep/x64-linux/rg",
                "2ac4328af42c90fca0e2bdc701433d6beb79c9c5bbbc3f412eff50f90d10da75",
                "claude/vendor/ripgrep/x64-linux/rg",
            ),
            RuntimeFile(
                "claude/package/vendor/audio-capture/x64-linux/audio-capture.node",
                "64d636ca4accaaacbef22340b4864591c7858361066952e79e8dd618080a70d5",
                "claude/vendor/audio-capture/x64-linux/audio-capture.node",
            ),
            RuntimeFile(
                "claude/package/vendor/seccomp/x64/apply-seccomp",
                "b46118d36051d364b8857fd182251b209f8b339cb5772a0f81e814aba3c23a10",
                "claude/vendor/seccomp/x64/apply-seccomp",
            ),
            RuntimeFile(
                "node/package/bin/node",
                "81925c0995b5c1427b5d538e6a90ca2fdc4daffb786b09af749beaf7369d4e90",
                "bin/node",
            ),
        ),
    ),
    "codex": Runtime(
        harness="codex",
        name="Codex",
        version="0.171.0",
        directory="codex-0.171.0",
        entrypoint="bin/codex",
        sdk="openai-codex",
        protocol="responses",
        tool_prefix="mcp__robot__",
        archives=(
            RuntimeArchive(
                package="openai-codex-cli-bin",
                version="0.171.0",
                url=(
                    "https://files.pythonhosted.org/packages/fb/6f/e7c1a06aa9272d7c0148a4be4b13f70133902657f819356893f63156e7b1/"
                    "openai_codex_cli_bin-0.171.0-py3-none-manylinux_2_17_x86_64.whl"
                ),
                sha256="f7fd5179785cc26a7d9c56c914536e813e3d002e68a6d55da501338d78cc43f7",
            ),
        ),
        files=(
            RuntimeFile("bin/codex", "b76a027d6b210f9a8da7aaf321dd235c700f0ef7a794d4a5314b9af6c134f0f0"),
            RuntimeFile(
                "bin/codex-exec-server", "da2b3636f0b050e4b97da5cf8ed6b3f85621d7611105f58ee9748d8c7e2266fe"
            ),
            RuntimeFile(
                "bin/codex-code-mode-host", "f49bd4f0c0cc73cf1ec3a719009e07ce5b6e100520d023c760cc203fb37e5c6f"
            ),
            RuntimeFile(
                "codex-package.json", "dd7e534b6f3474b0bb01934d05dfd9f0dfbf848502f0465c8116bb04d616c20b"
            ),
            RuntimeFile("codex-path/rg", "e62198eb19b136b88c330af83647b5a962cb99b6b1f066758568f12de1974849"),
            RuntimeFile(
                "codex-resources/bwrap", "91a245ea678a7ae642f383a22576c3c476d0d6d3e2321a553f3ed8d4d487ed74"
            ),
        ),
    ),
    "antigravity": Runtime(
        harness="antigravity",
        name="Antigravity localharness",
        version="0.1.24",
        directory="antigravity-localharness-0.1.24",
        entrypoint="bin/localharness",
        sdk="google-antigravity",
        protocol="chat",
        tool_prefix="mcp_robot_",
        archives=(
            RuntimeArchive(
                package="google-antigravity",
                version="0.1.24",
                url=(
                    "https://files.pythonhosted.org/packages/bc/4f/c697485a4fabffd38947eab670485fbcf7e24add178a64c6982f72c4708a/"
                    "google_antigravity-0.1.24-py3-none-manylinux_2_17_x86_64.musllinux_1_1_x86_64.whl"
                ),
                sha256="678c5c56a4efa8d94b90df808a93b339cf3ead498b01898272d5833c8c9ad13f",
            ),
        ),
        files=(
            RuntimeFile(
                "bin/localharness", "110d5e035156c0b2e686fb829bee5c60370178bdc7ad73424f9cac29face7a89"
            ),
        ),
    ),
    "dsh": Runtime(
        harness="dsh",
        name="DeepSeek Harness",
        version="0.2.2-rc.2",
        directory="dsh-0.2.2rc2",
        entrypoint="bin/deepseek-harness-sdk-runtime-linux-x64",
        sdk="deepseek-harness-sdk",
        protocol="chat",
        tool_prefix="mcp__robot__",
        archives=(
            RuntimeArchive(
                package="deepseek-harness-runtime-bin",
                version="0.2.2rc2",
                url=(
                    "https://files.pythonhosted.org/packages/95/37/ba779ea8e90daa84f9f1ea9982521e9e1f6d99223857efc6f9cf739b4b85/"
                    "deepseek_harness_runtime_bin-0.2.2rc2-py3-none-manylinux_2_28_x86_64.whl"
                ),
                sha256="3c8f15a7a92b12857032995ec5dbcc105f192c36218e9b6bb2c5b54b4ee7db17",
            ),
        ),
        files=(
            RuntimeFile(
                "bin/deepseek-harness-sdk-runtime-linux-x64",
                "1cc41d5a8745a5b9d47c8604e44f23eb8af2d8ca02b2afa0be101d5f71be6ea4",
            ),
            RuntimeFile(
                "bin/deepseek-harness-sdk-runtime-linux-x64-rg",
                "193906679498de4d939345b937fa24e0e69a03c244bd70c859f5e41232713f21",
            ),
        ),
    ),
}


# Per-episode Linux namespaces and the CLI launcher.

PYTHON = "/runtime/bin/python3"
PYTHON_PACKAGES = ("numpy", "scipy", "pillow")


def stage(root, runtime, python_packages=PYTHON_PACKAGES):
    """Copy only the CLI distribution, its runtime, and the supported shell userland."""
    executables = runtime.copy_to(root / "runtime")
    binary = root / "runtime" / runtime.entrypoint
    if runtime.harness == "claudecode":
        binary.write_text('#!/bin/sh\nexec /runtime/bin/node /runtime/claude/cli.js "$@"\n')
        binary.chmod(0o755)

    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    stdlib = root / "runtime/lib" / version
    packages = stdlib / "site-packages"
    python = root / PYTHON[1:]
    python.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sys.executable, python)
    shutil.copytree(
        Path(sys.base_prefix) / "lib" / version,
        stdlib,
        ignore=shutil.ignore_patterns("site-packages", "__pycache__"),
    )
    for library in (Path(sys.base_prefix) / "lib").glob("libpython*.so*"):
        shutil.copy2(library, stdlib.parent / library.name)
    (python.parent / "python").symlink_to("python3")
    for name in python_packages:
        for entry in metadata.distribution(name).files:
            if ".." in entry.parts or entry.suffix == ".pyc":
                continue
            source, target = Path(entry.locate()), packages / entry
            if source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    executables.extend((python, *stdlib.glob("lib-dynload/*.so"), *packages.rglob("*.so*")))

    command_dir = root / "bin"
    command_dir.mkdir()
    for command in (
        "bash",
        "sh",
        "ls",
        "cat",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "touch",
        "head",
        "tail",
        "sed",
        "grep",
        "sort",
        "wc",
        "find",
        "env",
        "dirname",
        "basename",
        "chmod",
        "awk",
        "cut",
        "tr",
        "pwd",
        "stat",
        "readlink",
        "realpath",
        "tee",
        "timeout",
        "diff",
        "date",
        "sleep",
        "du",
        "id",
        "whoami",
        "xargs",
    ):
        target = command_dir / command
        shutil.copy2(shutil.which(command, path="/usr/bin:/bin"), target)
        executables.append(target)

    libraries = set()
    for executable in executables:
        result = subprocess.run(["/usr/bin/ldd", executable], capture_output=True, text=True, check=False)
        libraries.update(re.findall(r"(?:^|[>\s])(/[^\s]+) \(", result.stdout, re.MULTILINE))
    if runtime.harness == "dsh":
        # The bundled sharp image extension dlopens against libresolv.
        libc = next(Path(path) for path in libraries if Path(path).name == "libc.so.6")
        libraries.add(str(libc.with_name("libresolv.so.2")))
    for value in sorted(libraries):
        path = Path(value)
        if not path.is_relative_to(root):
            target = root / path.relative_to("/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    (root / "work").mkdir()
    (root / "dev").mkdir()
    for name in DEVICES:
        (root / "dev" / name).touch()
    binary_path = "/" + binary.relative_to(root).as_posix()
    if binary.name in SELF_EXE_BINARIES:
        (root / "proc/self").mkdir(parents=True)
        (root / "proc/self/exe").symlink_to(binary_path)
        (root / "dev/pts").mkdir()
        (root / "dev/ptmx").symlink_to("pts/ptmx")


def cached_runtime(runtime, *, python_packages=PYTHON_PACKAGES):
    """Publish one complete runtime per pinned CLI, Python environment and host userland."""
    inputs = (
        asdict(runtime),
        inspect.getsource(stage),
        inspect.getsource(Runtime.copy_to),
        PYTHON,
        DEVICES,
        sorted(SELF_EXE_BINARIES),
        os.uname().machine,
        os.confstr("CS_GNU_LIBC_VERSION"),
        Path("/etc/os-release").read_text(),
        Path("/etc/ld.so.cache").read_bytes().hex(),
        sys.version,
        [metadata.distribution(name).read_text("RECORD") for name in python_packages],
    )
    key = hashlib.blake2b(json.dumps(inputs).encode(), digest_size=16).hexdigest()
    parent = ROOT / "runtime/sandbox"
    parent.mkdir(parents=True, exist_ok=True)
    root = parent / f"{runtime.harness}-{key}"
    if not root.is_dir():
        with (parent / f".{runtime.harness}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not root.is_dir():
                pending = parent / f".{root.name}.building-{uuid4().hex}"
                pending.mkdir(mode=0o700)
                try:
                    started = time.monotonic()
                    stage(pending, runtime, python_packages)
                    os.replace(pending, root)
                    print(f"[agent] built {root} in {time.monotonic() - started:.3f}s", flush=True)
                finally:
                    if pending.is_dir():
                        shutil.rmtree(pending)
    return root, f"/runtime/{runtime.entrypoint}"


class Sandbox:
    cwd = WORKDIR
    model_url = f"http://127.0.0.1:{PORT}"

    def __init__(
        self, directory, template, binary, *, episode, repository=None, workspace=None, runtime_overlay=None
    ):
        directory.mkdir(mode=0o700, exist_ok=episode)
        self.mcp_url = self.model_url + "/mcp" if episode else None
        self.root = directory / "root"
        self.root.mkdir()
        self.repository = Path(repository).resolve() if repository is not None else None
        self.runtime_overlay = Path(runtime_overlay).resolve() if runtime_overlay is not None else None
        self.workspace = Path(workspace).resolve() if workspace is not None else directory / "workspace"
        self.workspace.mkdir(exist_ok=episode or workspace is not None)
        (self.workspace / ".home").mkdir(exist_ok=workspace is not None)
        (self.workspace / ".tmp").mkdir(exist_ok=workspace is not None)
        self.channel = directory / "listener.sock"
        self.cli_path = directory / "cli"
        self.settings = directory / "launcher.json"
        self.binary = binary
        self.template = template
        self.sdk_channels = asyncio.Queue()

    @property
    def self_exe(self):
        return self.binary if Path(self.binary).name in SELF_EXE_BINARIES else ""

    def configure(self, env):
        self.settings.write_text(
            json.dumps(
                {
                    "root": str(self.root),
                    "workspace": str(self.workspace),
                    "template": str(self.template),
                    "channel": str(self.channel),
                    "binary": self.binary,
                    "repository": str(self.repository) if self.repository is not None else None,
                    "runtime_overlay": str(self.runtime_overlay)
                    if self.runtime_overlay is not None
                    else None,
                    "env": env,
                }
            )
        )
        command = [
            "/usr/bin/env",
            "-i",
            "PATH=/usr/bin:/bin",
            "/usr/bin/unshare",
            "--user",
            "--map-root-user",
            "--mount",
            "--propagation",
            "unchanged",
            "--net",
            "--ipc",
            "--pid",
            "--fork",
            "--kill-child",
            "/usr/bin/python3",
            "-I",
            str(Path(__file__).with_name("launcher.py").resolve()),
            str(self.settings),
        ]
        self.cli_path.write_text(f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n')
        self.cli_path.chmod(0o700)

    @asynccontextmanager
    async def listen(self, app):
        class Server(uvicorn.Server):
            def capture_signals(self):
                return nullcontext()

        loop = asyncio.get_running_loop()
        servers = []

        async def accept(channel):
            while True:
                connection, _ = await loop.sock_accept(channel)
                with connection:
                    connection.settimeout(5)
                    message, (fd,), _flags, _address = await asyncio.to_thread(
                        socket.recv_fds, connection, 1, 1, socket.MSG_CMSG_CLOEXEC
                    )
                    if message == b"A":
                        self.sdk_channels.put_nowait(socket.socket(fileno=fd))
                        continue
                    listener = socket.socket(fileno=fd)
                    server = Server(
                        uvicorn.Config(
                            app,
                            lifespan="off",
                            ws="none",
                            log_config=None,
                            access_log=False,
                            timeout_graceful_shutdown=2,
                        )
                    )
                    servers.append((server, asyncio.create_task(server.serve(sockets=[listener])), listener))

        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
            with socket_address(self.channel) as address:
                channel.bind(address)
            channel.listen()
            channel.setblocking(False)
            broker = asyncio.create_task(accept(channel))
            try:
                yield
            finally:
                self.channel.unlink()
                broker.cancel()
                try:
                    await broker
                except asyncio.CancelledError:
                    pass
                finally:
                    for server, _task, _listener in servers:
                        server.should_exit = True
                    await asyncio.gather(*(task for _, task, _ in servers))
                    for _server, _task, listener in servers:
                        listener.close()
                    while not self.sdk_channels.empty():
                        self.sdk_channels.get_nowait().close()

    async def connect_localharness(self, port):
        channel = await self.sdk_channels.get()
        with channel:
            channel.settimeout(5)
            channel.sendall(struct.pack("!H", port))
            _, (fd,), _, _ = await asyncio.to_thread(socket.recv_fds, channel, 1, 1, socket.MSG_CMSG_CLOEXEC)
        return socket.socket(fileno=fd)
