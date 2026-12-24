#!/usr/bin/env python3
"""Opt-in, standard-library-only, node-local JIT cache bootstrap per rank.

Run as the *training rank's* script, before importing Torch, Triton or FLA.
This does not change model/data configuration or Hugging Face dataset caches.
Each invocation gets a fresh private root; it never removes existing caches.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import secrets
import stat
import sys
import tempfile
import time

LOCAL_FILESYSTEMS = {'overlay', 'overlayfs', 'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs'}
CACHE_ENV = {
    'TRITON_CACHE_DIR': 'triton',
    'TORCHINDUCTOR_CACHE_DIR': 'inductor',
    'TORCH_EXTENSIONS_DIR': 'extensions',
    'CUDA_CACHE_PATH': 'cuda',
    'TMPDIR': 'tmp',
    'TMP': 'tmp',
    'TEMP': 'tmp',
}
# Linux pathname AF_UNIX uses sun_path[108], including its trailing NUL.
# multiprocessing adds these names beneath tempfile.gettempdir().
UNIX_SOCKET_PATH_MAX_BYTES = 107
MANAGER_SOCKET_SUFFIX = '/pymp-xxxxxxxx/listener-xxxxxxxx'


def check_manager_socket_budget(tempdir: Path) -> dict:
    directory_bytes = len(os.fsencode(tempdir))
    socket_bytes = directory_bytes + len(os.fsencode(MANAGER_SOCKET_SUFFIX))
    if socket_bytes > UNIX_SOCKET_PATH_MAX_BYTES:
        raise ValueError(f'Node-local scratch path too long for multiprocessing AF_UNIX: '
                         f'{socket_bytes} > {UNIX_SOCKET_PATH_MAX_BYTES} bytes')
    return {'tempdir_bytes': directory_bytes, 'manager_socket_bytes': socket_bytes,
            'max_socket_path_bytes': UNIX_SOCKET_PATH_MAX_BYTES}


def _mount_unescape(value: str) -> str:
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), value)


def filesystem_for(path: Path) -> dict:
    """Inspect the actual longest enclosing mount; reject network/FUSE/shm."""
    choices = []
    for row in Path('/proc/self/mountinfo').read_text().splitlines():
        left, right = row.split(' - ', 1)
        fields, extra = left.split(), right.split()
        mount = Path(_mount_unescape(fields[4]))
        if path == mount or mount in path.parents:
            choices.append((len(mount.parts), {
                'mount_point': str(mount), 'filesystem': extra[0],
                'options': fields[5].split(','),
            }))
    if not choices:
        raise RuntimeError('Cannot establish node-local scratch filesystem')
    return max(choices, key=lambda item: item[0])[1]


def configure_rank_cache(run_label: str, receipt_dir=None, min_free_gib=8, scratch_dir='/tmp') -> dict:
    """Set private per-rank caches, or fail before loading any training model."""
    loaded = [name for name in ('torch', 'triton', 'fla') if name in sys.modules]
    if loaded:
        raise RuntimeError('JIT cache bootstrap must precede heavy imports: '+','.join(loaded))
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,200}', run_label):
        raise ValueError('A safe, nonempty run label is required')
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world < 1:
        raise ValueError('WORLD_SIZE must be positive')
    if world > 1 and any(key not in os.environ for key in ('RANK', 'LOCAL_RANK')):
        raise ValueError('Every distributed rank needs explicit RANK and LOCAL_RANK')
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if not 0 <= rank < world or not 0 <= local_rank < world:
        raise ValueError('Invalid distributed rank identity')
    if min_free_gib < 1:
        raise ValueError('Scratch space guard cannot be disabled')
    scratch = Path(scratch_dir)
    if not scratch.is_absolute() or scratch.resolve() != scratch or not scratch.is_dir():
        raise ValueError('Scratch must be an existing absolute non-symlink directory')
    mount = filesystem_for(scratch)
    if mount['filesystem'] not in LOCAL_FILESYSTEMS or 'noexec' in mount['options']:
        raise RuntimeError('Executable disk-backed node-local scratch required: '+json.dumps(mount))
    space = os.statvfs(scratch)
    available = space.f_bavail * space.f_frsize
    if available < int(min_free_gib * (1024**3)) or space.f_favail < 10000:
        raise RuntimeError('Insufficient node-local JIT scratch space or inodes')
    previous = {key: os.environ.get(key) for key in CACHE_ENV}
    hf_before = {key: os.environ.get(key) for key in ('HF_HOME', 'HF_DATASETS_CACHE', 'HUGGINGFACE_HUB_CACHE')}
    # mkdtemp is atomic, mode0700, and does not reuse a previous attempt/rank.
    # Full run/rank/PID identity belongs in the receipt, not in socket paths.
    # mkdtemp's atomic creation ensures distinct roots even after a collision.
    root = Path(tempfile.mkdtemp(prefix=f'xpj-{secrets.token_hex(6)}-', dir=scratch))
    if root.resolve() != root or stat.S_IMODE(root.stat().st_mode) != 0o700 or root.stat().st_uid != os.getuid():
        raise RuntimeError('Private JIT root identity check failed')
    try:
        socket_budget = check_manager_socket_budget(root/'tmp')
    except ValueError:
        # Only remove the empty private directory just created by this call.
        # No inherited cache or existing scratch directory is removed.
        root.rmdir()
        raise
    for directory in set(CACHE_ENV.values()):
        (root/directory).mkdir(mode=0o700)
    for key, directory in CACHE_ENV.items():
        os.environ[key] = str(root/directory)
    # tempfile may already have cached the launcher's inherited TMPDIR.
    tempfile.tempdir = str(root/'tmp')
    receipt = {
        'schema': 'xpolicylab-node-rank-jit-cache/1', 'status': 'configured',
        'run_label': run_label, 'pid': os.getpid(), 'uid': os.getuid(),
        'hostname': os.uname().nodename, 'rank': rank, 'local_rank': local_rank,
        'world_size': world, 'observed_unix': time.time(), 'root': str(root),
        'filesystem': mount, 'free_bytes_before': available,
        'min_free_gib': min_free_gib, 'environment': {key: os.environ[key] for key in CACHE_ENV},
        'multiprocessing_socket_budget': socket_budget,
        'previous_cache_environment': previous, 'huggingface_cache_unchanged': hf_before,
        'heavy_imports_before_bootstrap': loaded,
        'scope': 'cache isolation only; not proof of an optimizer update or training completion',
    }
    if receipt_dir is not None:
        folder = Path(receipt_dir)
        if not folder.is_absolute():
            raise ValueError('Receipt directory must be absolute')
        folder.mkdir(parents=True, exist_ok=True)
        if folder.resolve() != folder:
            raise ValueError('Receipt directory cannot redirect through symlinks')
        dest = folder/f'rank_{rank:04d}_pid_{os.getpid()}_{root.name.rsplit("-",1)[-1]}.json'
        with dest.open('x') as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
    print('XPOLICYLAB_RANK_JIT_CACHE '+json.dumps(receipt, ensure_ascii=False), flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--run-label', required=True)
    parser.add_argument('--receipt-dir', type=Path)
    parser.add_argument('--min-free-gib', type=float, default=8)
    parser.add_argument('--scratch-dir', default='/tmp')
    parser.add_argument('--script', required=True, type=Path)
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    script = args.script
    if not script.is_absolute() or not script.is_file():
        raise ValueError('Explicit absolute existing native script required')
    configure_rank_cache(args.run_label, args.receipt_dir, args.min_free_gib, args.scratch_dir)
    trailing = args.script_args
    if trailing[:1] == ['--']:
        trailing = trailing[1:]
    sys.argv = [str(script), *trailing]
    # Match python native_script.py, including native script-local imports.
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
