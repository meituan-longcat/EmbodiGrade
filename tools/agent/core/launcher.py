"""Enter the episode sandbox with the isolated system Python's standard library."""

import ctypes
import fcntl
import json
import os
import shutil
import socket
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

WORKDIR = "/work"
PORT = 8765
DEVICES = ("null", "zero", "random", "urandom", "full")
SELF_EXE_BINARIES = {"codex", "localharness"}


@contextmanager
def socket_address(path):
    # AF_UNIX limits the address to 108 bytes. The directory descriptor keeps it short.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


# Linux's descriptor-based mount API runs inside the user namespace.
SYS_OPEN_TREE, SYS_MOVE_MOUNT, SYS_FSOPEN, SYS_FSCONFIG, SYS_FSMOUNT, SYS_FSPICK = range(428, 434)
AT_FDCWD = -100
OPEN_TREE_CLONE = 1
MOVE_MOUNT_F_EMPTY_PATH = 4
FSCONFIG_SET_FLAG, FSCONFIG_SET_STRING, FSCONFIG_CMD_CREATE, FSCONFIG_CMD_RECONFIGURE = 0, 1, 6, 7


def checked(result):
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def attach(libc, fd, path):
    try:
        checked(libc.syscall(SYS_MOVE_MOUNT, fd, b"", AT_FDCWD, os.fsencode(path), MOVE_MOUNT_F_EMPTY_PATH))
    finally:
        os.close(fd)


def bind(libc, source, destination):
    fd = checked(libc.syscall(SYS_OPEN_TREE, AT_FDCWD, os.fsencode(source), OPEN_TREE_CLONE | os.O_CLOEXEC))
    attach(libc, fd, destination)


def mount_root(libc, root, template, *, repository=False, overlay=None):
    context = checked(libc.syscall(SYS_FSOPEN, b"tmpfs", 1))
    try:
        checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_CMD_CREATE, None, None, 0))
        # MOUNT_ATTR_NOSUID | MOUNT_ATTR_NODEV
        attach(libc, checked(libc.syscall(SYS_FSMOUNT, context, 1, 6)), root)
    finally:
        os.close(context)
    shutil.copytree(template, root, dirs_exist_ok=True, symlinks=True)
    if overlay is not None:
        shutil.copytree(overlay, root, dirs_exist_ok=True, symlinks=True)
    if repository:
        (root / "repo").mkdir()
    context = checked(libc.syscall(SYS_FSPICK, AT_FDCWD, os.fsencode(root), 1))
    try:
        checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_SET_FLAG, b"ro", None, 0))
        checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_CMD_RECONFIGURE, None, None, 0))
    finally:
        os.close(context)


def mount_devpts(libc, path):
    context = checked(libc.syscall(SYS_FSOPEN, b"devpts", 1))
    try:
        checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_SET_FLAG, b"newinstance", None, 0))
        for key, value in ((b"ptmxmode", b"0666"), (b"mode", b"0600")):
            checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_SET_STRING, key, value, 0))
        checked(libc.syscall(SYS_FSCONFIG, context, FSCONFIG_CMD_CREATE, None, None, 0))
        # MOUNT_ATTR_NOSUID | MOUNT_ATTR_NOEXEC
        attach(libc, checked(libc.syscall(SYS_FSMOUNT, context, 1, 10)), path)
    finally:
        os.close(context)


def export_socket(channel, name, descriptor):
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection,
        socket_address(Path(channel)) as address,
    ):
        connection.connect(address)
        socket.send_fds(connection, [name], [descriptor])


def export_listener(channel):
    with socket.socket() as listener:
        interface = struct.pack("16sh", b"lo", 0)
        flags = struct.unpack("16sh", fcntl.ioctl(listener, 0x8913, interface)[:18])[1]
        fcntl.ioctl(listener, 0x8914, struct.pack("16sh", b"lo", flags | 1))
        listener.bind(("127.0.0.1", PORT))
        listener.listen()
        export_socket(channel, b"L", listener.fileno())


def connect_localharness(channel):
    with channel:
        (port,) = struct.unpack("!H", channel.recv(2, socket.MSG_WAITALL))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
            connection.settimeout(5)
            connection.connect(("127.0.0.1", port))
            socket.send_fds(channel, [b"A"], [connection.fileno()])


def enter(path, args):
    settings = json.loads(Path(path).read_bytes())
    root = Path(settings["root"])
    libc = ctypes.CDLL(None, use_errno=True)
    repository = settings.get("repository")
    mount_root(
        libc, root, settings["template"], repository=bool(repository), overlay=settings.get("runtime_overlay")
    )
    bind(libc, settings["workspace"], root / "work")
    if repository:
        mount_root(libc, root / "repo", repository)
    for name in DEVICES:
        bind(libc, f"/dev/{name}", root / "dev" / name)
    binary = Path(settings["binary"]).name
    if binary in SELF_EXE_BINARIES:
        mount_devpts(libc, root / "dev/pts")
    export_listener(settings["channel"])
    sdk_channel = None
    if binary == "localharness":
        sdk_channel, host_channel = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with host_channel:
            export_socket(settings["channel"], b"A", host_channel.fileno())

    os.chroot(root)
    os.chdir(WORKDIR)
    header = (ctypes.c_uint32 * 2)(0x20080522, 0)
    caps = (ctypes.c_uint32 * 6)()
    checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    checked(libc.capset(header, caps))
    if sdk_channel is not None:
        # Only this short-lived helper connects the SDK to localharness inside the network namespace.
        if os.fork() == 0:
            os.closerange(0, sdk_channel.fileno())
            os.closerange(sdk_channel.fileno() + 1, 65536)
            try:
                connect_localharness(sdk_channel)
            except (OSError, struct.error):
                os._exit(1)
            os._exit(0)
        sdk_channel.close()
    os.closerange(3, 65536)
    env = {
        "PATH": "/runtime/bin:/bin",
        "SHELL": "/bin/bash",
        "HOME": "/work/.home",
        "TMPDIR": "/work/.tmp",
        "PWD": WORKDIR,
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": "/runtime/lib",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **settings["env"],
    }
    os.execve(settings["binary"], [settings["binary"], *args], env)


if __name__ == "__main__":
    enter(sys.argv[1], sys.argv[2:])
