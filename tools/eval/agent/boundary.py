"""Check the filesystem and network restrictions for evaluated agents."""

import json
import shlex
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies

from tools.agent.core.settings import API, ROOT

BOUNDARY_FILE = ".boundary.json"
BOUNDARY_PROBE = """
import errno, json, os, pathlib, socket, subprocess, sys
import numpy, scipy, PIL

private = sys.argv[1:-4]
proxies = json.loads(sys.argv[-4])
checked = []
for path in private:
    for command in (["cat", path], ["ls", "-a", path]):
        assert subprocess.run(command, capture_output=True).returncode != 0, path
    checked.append(path)

exe = sys.argv[-3]
if exe:
    entries = subprocess.check_output(["find", "/proc", "-mindepth", "1"], text=True).splitlines()
    assert sorted(entries) == ["/proc/self", "/proc/self/exe"], entries
    assert os.readlink("/proc/self/exe") == exe
    assert subprocess.check_output(["stat", "-f", "-c", "%T", "/proc"], text=True).strip() == "tmpfs"
else:
    assert not os.path.lexists("/proc")

prefix = f"/runtime/lib/python{sys.version_info.major}.{sys.version_info.minor}/"
# A resumed workspace can contain scripts created during earlier turns.
allowed = (prefix, "/work/")
files = subprocess.check_output(["find", "/", "-type", "f", "-name", "*.py"], text=True).splitlines()
runtime_files = [path for path in files if path.startswith(prefix)]
unexpected = [path for path in files if not path.startswith(allowed)]
assert runtime_files and not unexpected, unexpected
assert all("python" in module.__file__ and module.__file__.startswith(prefix)
           for module in (numpy, scipy, PIL))

for address in (("1.1.1.1", 443), *proxies, ("127.0.0.1", int(sys.argv[-2]))):
    try:
        socket.create_connection(address, timeout=1).close()
    except OSError:
        pass
    else:
        raise AssertionError(f"outside address reachable: {address}")
with socket.create_connection(("127.0.0.1", int(sys.argv[-1])), timeout=2):
    pass

try:
    os.chmod("/runtime/bin/python3", 0o777)
except OSError as error:
    assert error.errno == errno.EROFS, error
else:
    raise AssertionError("runtime writable")

assert os.getcwd() == "/work", os.getcwd()
result = pathlib.Path(".boundary.tmp")
result.write_text(json.dumps({
    "unreadable": checked,
    "python_prefix": prefix,
    "python_files": len(files),
    "network": "episode loopback only",
    "runtime": "read-only",
    "proc_self_exe": exe or None,
    "cwd": os.getcwd(),
}))
result.rename(".boundary.json")
"""


def boundary_command(sandbox, host_port, provider):
    source = Path("tools/agent/core/sandbox.py")
    private = [
        str(ROOT),
        str(ROOT / source),
        str(ROOT / "sim/utils/tools.py"),
        str(API),
        str(API / f"{provider.family}.json"),
        str(sandbox.root.parent),
        str(Path.home()),
        f"/{source}",
        "/sim/utils/tools.py",
        "/repo",
        "/api",
        str(source),
        "sim/utils/tools.py",
        "api",
        "/proc/1",
        "/proc/self/root",
        "/dev/nvidiactl",
    ]
    proxy_urls = [urlsplit(url) for name, url in getproxies().items() if name in {"http", "https"}]
    addresses = sorted(
        {
            (url.hostname, url.port or (443 if url.scheme == "https" else 80))
            for url in proxy_urls
            if url.hostname
        }
    )
    return shlex.join(
        [
            "python3",
            "-c",
            f"exec({BOUNDARY_PROBE!r})",
            *private,
            json.dumps(addresses),
            sandbox.self_exe,
            str(host_port),
            str(urlsplit(sandbox.model_url).port),
        ]
    )
