"""Archived G05 launch and checkpoint helpers."""


import json
import os
from pathlib import Path
import stat
import zipfile


def native_ddp_command(python, world_size, native_entry, config_dir, *, rank_cache_bootstrap=None):
    """Keep legacy argv unchanged; opt-in bootstrap runs before rank imports."""
    command = [str(python), "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc-per-node={world_size}"]
    native_args = ["--config-path", str(config_dir), "--config-name", "native_config"]
    if rank_cache_bootstrap is None:
        return command + [str(native_entry)] + native_args
    return command + [str(rank_cache_bootstrap), "--run-label", Path(config_dir).name,
                      "--receipt-dir", str(config_dir) + "_runtime_cache/jit_receipts",
                      "--min-free-gib", "8", "--script", str(native_entry), "--"] + native_args


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('w') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(tmp,path)


def saved_checkpoint_identity(path, output, step):
    path=Path(path);output=Path(output)
    expected=output/'checkpoints'/('step_'+str(step)+'.pt')
    if path!=expected or path.is_symlink() or not path.is_file():
        raise RuntimeError('Native save returned an unexpected checkpoint')
    s=path.stat()
    if not stat.S_ISREG(s.st_mode) or s.st_size<=0:
        raise RuntimeError('Native save did not publish a nonempty regular file')
    # Central-directory parsing is bounded metadata IO; never read tensor data,
    # compute checksums, or load the checkpoint again on a training rank.
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if not any(n.endswith('/data.pkl') for n in names) or not any('/data/' in n for n in names):
            raise RuntimeError('Native checkpoint ZIP lacks metadata or tensor records')
    if not (output/'last.pt').is_symlink() or (output/'last.pt').resolve(strict=True)!=path.resolve(strict=True):
        raise RuntimeError('Native last.pt does not point to the completed save')
    return dict(path=str(path),bytes=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,
                native_writer_returned=True,zip_central_directory_readable=True)


def validate_exact_adamw_resume(optimizer, expected_step=2):
    """Validate, never reset/cast, same-architecture real probe AdamW state.

    The pinned upstream fixer mistakes AdamW's scalar ``step`` for a
    per-parameter moment and clears correct states when parameter.shape != [].
    This opt-in replacement retains every tensor/value/dtype: scalar step is
    checked separately; only moment slots must match the parameter shape.
    """
    import torch
    states=0;moments=0
    for group in optimizer.param_groups:
        for param in group["params"]:
            state=optimizer.state.get(param)
            if state is None:continue  # legitimately unused native parameter
            required={"step","exp_avg","exp_avg_sq"}
            optional={"max_exp_avg_sq"} if group.get("amsgrad",False) else set()
            if set(state)!=required|optional:
                raise ValueError("Exact AdamW resume has missing/unknown state slots")
            step=state["step"]
            if (not isinstance(step,torch.Tensor) or step.ndim!=0 or step.dtype!=torch.float32
                    or not torch.isfinite(step) or float(step)!=expected_step):
                raise ValueError("Exact AdamW step must remain its native FP32 scalar at update2")
            for key in sorted((required|optional)-{"step"}):
                value=state[key]
                if (not isinstance(value,torch.Tensor) or value.shape!=param.shape
                        or value.dtype!=param.dtype or value.device!=param.device):
                    raise ValueError("Exact AdamW moment shape/dtype/device differs: "+key)
                if not torch.isfinite(value).all():
                    raise ValueError("Non-finite exact AdamW moment: "+key)
                if key.endswith("sq") and torch.any(value<0):
                    raise ValueError("Negative AdamW squared moment: "+key)
                moments+=1
            states+=1
    if not states:raise ValueError("No actual AdamW states survived the native restore")
    return dict(parameter_states=states,moment_tensors=moments,scalar_step=expected_step,
                scalar_step_dtype="torch.float32",state_tensors_reassigned=0,
                state_values_or_dtypes_changed=False,reset_parameter_states=0,
                scope="exact real probe resume only; unknown or mismatched state fails closed")
