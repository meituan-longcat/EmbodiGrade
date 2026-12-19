"""Launch PhysX, CUDA tensors, and RTX on the same selected GPU."""

from __future__ import annotations

import atexit
import fcntl
import os
import socket
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher as IsaacAppLauncher

_GPU_REQUEST_ENV = "EVA_SIM_GPU_REQUEST"
_CACHE_ROOT_ENV = "EVA_SIM_CACHE_ROOT"


def _configure_gpu_cache(gpu_uuid: str, launcher_args: dict) -> None:
    """Share host caches across SIM processes and give each a private Kit root."""
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_root = Path(os.environ.get(_CACHE_ROOT_ENV, cache_home / "eva_sim"))
    cache_root = cache_root.expanduser().resolve()
    host_root = cache_root / socket.gethostname()
    shared_root = host_root / "shared"
    shared_cache = shared_root / "cache"
    kit_args = launcher_args.get("kit_args", "")
    if any(arg.split("=", 1)[0] == "--portable-root" for arg in kit_args.split()):
        raise ValueError("Kit roots are managed by EmbodiGrade. Set EVA_SIM_CACHE_ROOT instead")

    # Kit writes user.config.json and second-resolution log names under its
    # portable root, so each live process claims the lowest free slot on its
    # GPU. The lock stays independent of checkout and cache-root overrides.
    lock_root = Path("/tmp") / f"eva_sim_gpu_locks_{os.getuid()}"
    lock_root.mkdir(exist_ok=True)
    slot = 0
    while True:
        lock = (lock_root / f"{gpu_uuid}.slot-{slot}.lock").open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            lock.close()
            slot += 1
    atexit.register(lock.close)
    kit_root = host_root / f"gpu_{gpu_uuid}" / f"slot_{slot}" / "kit"
    if any(character.isspace() for character in str(kit_root)):
        raise ValueError("EVA_SIM_CACHE_ROOT must not contain whitespace")

    kit_root.mkdir(parents=True, exist_ok=True)
    # Preserve the base before overriding XDG_CACHE_HOME so children never nest cache roots.
    os.environ[_CACHE_ROOT_ENV] = str(cache_root)
    os.environ["XDG_CACHE_HOME"] = str(shared_root)
    shader_cache = shared_cache / "nv_shadercache"
    shader_cache.mkdir(parents=True, exist_ok=True)
    launcher_args["kit_args"] = (
        f"{kit_args} --portable-root {kit_root}"
        f" --/app/tokens/omni_cache={shared_cache}"
        f" --/app/tokens/cache={shared_cache}/Kit/${{kit_version_short}}/${{kit_git_hash}}"
        f" --/rtx/shaderDb/driverShaderCachePath={shader_cache}"
    )
    print(f"[EmbodiGrade] GPU {gpu_uuid} slot {slot}; shared cache: {shared_cache}", flush=True)


class AppLauncher(IsaacAppLauncher):
    """Isolate each CUDA simulation process before Kit creates GPU contexts."""

    def _resolve_device_settings(self, launcher_args: dict) -> None:
        requested = launcher_args.get("device", "cuda:0")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        restarted_request = os.environ.pop(_GPU_REQUEST_ENV, None)
        if (
            visible
            and "," not in visible
            and restarted_request == f"{requested}|{visible}"
            and requested.startswith("cuda")
        ):
            launcher_args["device"] = "cuda:0"
        super()._resolve_device_settings(launcher_args)
        index = self.device_id
        if visible is None:
            selected = str(index)
        else:
            devices = [token.strip() for token in visible.split(",")]
            if index < 0 or index >= len(devices) or not devices[index]:
                raise ValueError(
                    f"{requested} is unavailable with CUDA_VISIBLE_DEVICES={visible!r}"
                )
            selected = devices[index]

        gpu_uuid = subprocess.check_output(
            ["nvidia-smi", "-i", selected, "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
            timeout=10.0,
        ).strip()
        if visible != gpu_uuid or index != 0:
            # Seed/bootstrap imports may already have initialized CUDA or Warp.
            # A fresh process must see the mask before either library starts.
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = gpu_uuid
            environment[_GPU_REQUEST_ENV] = f"{requested}|{gpu_uuid}"
            print(
                f"[EmbodiGrade] {requested} -> CUDA_VISIBLE_DEVICES={gpu_uuid}",
                flush=True,
            )
            os.execvpe(sys.executable, [sys.executable, *sys.orig_argv[1:]], environment)

        _configure_gpu_cache(gpu_uuid, launcher_args)
        launcher_args["device"] = self.device
        launcher_args["multi_gpu"] = False
        # RTX uses Vulkan ordinals for active_gpu; select by CUDA order instead.
        launcher_args["active_gpu"] = None
        launcher_args["kit_args"] = (
            launcher_args.get("kit_args", "") + " --/renderer/multiGpu/activeCudaGpus=0,"
        )
