"""Run a native G05 training rank with Dual-YAM checkpoint handling."""
import importlib
import json
import math
import os
from pathlib import Path
import runpy
import sys

from training_contract import ARX_CONTRACT, CONTRACT, budget, permit_save, validate_data


def initialize_local_process_group():
    rendezvous = os.environ.get("G05_NCCL_FILE_STORE")
    if not rendezvous:
        return

    from datetime import timedelta
    import torch
    import torch.distributed as dist

    path = Path(rendezvous)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if not path.is_absolute() or not path.parent.is_dir():
        raise ValueError("G05_NCCL_FILE_STORE must be an absolute path under an existing node-local directory")
    if rank != local_rank or world_size != int(os.environ["LOCAL_WORLD_SIZE"]):
        raise ValueError("G05_NCCL_FILE_STORE requires a single-node torchrun launch")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        init_method=path.as_uri(),
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", local_rank),
        timeout=timedelta(hours=2),
    )


def main():
    data = Path(os.environ['G05_PROMPTFIX_DATA'])
    real = validate_data(data, Path(os.environ['G05_PROMPTFIX_RAW']))['real']
    contract = ARX_CONTRACT if real else CONTRACT
    if os.environ.get('G05_PROMPTFIX_CONTRACT') != contract:
        raise ValueError('G05 training data and launch configuration differ')
    root=Path(os.environ['G05_NATIVE_ROOT']).resolve(strict=True)
    entry = Path(__file__).resolve().parent
    sys.path[:0] = [str(root / "src"), str(root / "scripts"), str(root),
                    str(entry), str(entry / "runtime/XPolicyLab")]
    initialize_local_process_group()
    native_utils=importlib.import_module('utils.metric')
    if Path(native_utils.__file__).resolve()!=root/'scripts/utils/metric.py':raise ValueError('Wrong native utils')
    from runtime_metadata import configure_package_banner
    from attention_backend import configure_vision_attention
    from base_semantics import install_dual_yam_remap
    configure_package_banner(root);configure_vision_attention('sdpa')
    install_dual_yam_remap(Path(os.environ['G05_OFFICIAL_BASE_CHECKPOINT']),Path(os.environ['G05_SEMANTIC_RECEIPT_DIR']))
    from g05.utils.checkpoint import checkpoint_utils
    from receipt_helpers import saved_checkpoint_identity,atomic_json
    profile=os.environ['G05_PROMPTFIX_PROFILE'];phase=os.environ['G05_PROMPTFIX_PHASE'];plan=budget(profile,phase,real=real)
    output=Path(os.environ['G05_SEMANTIC_RECEIPT_DIR']);successful={};original=checkpoint_utils.save_training_checkpoint
    def save(directory,*args,**kwargs):
        if args:raise ValueError('Native checkpoint metadata must remain explicit')
        step=int(kwargs['step'])
        if not permit_save(step,int(kwargs['batch_idx']),kwargs.get('optimizer') is not None,successful,profile,phase,real=real):
            return Path(successful[step]['path']) if step in successful else None
        result=original(directory,**kwargs);identity=saved_checkpoint_identity(result,directory,step)
        successful[step]=dict(identity,step=step,full_optimizer_scheduler=True)
        atomic_json(output/'diagnostics/promptfix_checkpoint_saves.json',dict(status='已通过',saves=list(successful.values())))
        return result
    checkpoint_utils.save_training_checkpoint=save
    witness=None
    if phase!='formal':
        import torch
        rank=int(os.environ['RANK']);names={};events=[];original_forward=torch.nn.parallel.DistributedDataParallel.forward
        original_step=torch.optim.AdamW.step
        def forward(ddp,*args,**kwargs):
            names.update({id(p):n for n,p in ddp.module.named_parameters()})
            result=original_forward(ddp,*args,**kwargs)
            if not math.isfinite(float(result[0].detach())):raise ValueError('Nonfinite actual FM loss')
            return result
        def step(optimizer,*args,**kwargs):
            selected=[]
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    if ('action_expert' in names.get(id(parameter),'') and parameter.grad is not None
                            and 64<=parameter.numel()<=65536 and bool(torch.isfinite(parameter.grad).all())
                            and int(torch.count_nonzero(parameter.grad))):
                        selected.append((parameter,parameter.detach().clone()))
                        if len(selected)==2:break
                if selected:break
            if not selected:raise ValueError('No actual action-expert gradient witness')
            lrs=[float(g['lr']) for g in optimizer.param_groups]
            if not all(math.isfinite(lr) and lr>0 for lr in lrs):raise ValueError('Invalid actual optimizer LR')
            result=original_step(optimizer,*args,**kwargs)
            changes=[float((p.detach()-before).abs().max()) for p,before in selected]
            if not max(changes)>0:raise ValueError('Actual optimizer did not change selected FM parameters')
            events.append(dict(actual_parameter_max_changes=changes,learning_rates=lrs))
            return result
        torch.nn.parallel.DistributedDataParallel.forward=forward;torch.optim.AdamW.step=step
        if phase=='reload':
            # Generic scalar-preserving same-architecture Adam validation. This
            # helper performs no real-v1 data selection or optimizer mutation.
            from receipt_helpers import validate_exact_adamw_resume
            def validate(optimizer):
                evidence=validate_exact_adamw_resume(optimizer,expected_step=2)
                atomic_json(output/f'diagnostics/reload_optimizer_rank_{rank}.json',evidence)
                return 0
            checkpoint_utils.fix_optimizer_state_after_resume=validate
        witness=(rank,events)
    try:
        runpy.run_path(str(root/'scripts/finetune.py'),run_name='__main__')
        if witness is not None:
            rank,events=witness
            if len(events)!=(2 if phase=='probe' else 1):raise ValueError('Bounded actual optimizer update count differs')
            atomic_json(output/f'diagnostics/promptfix_rank_{rank}.json',dict(status='已通过',contract=contract,
                phase=phase,profile=profile,world_size=8,events=events))
    finally:checkpoint_utils.save_training_checkpoint=original


if __name__=='__main__':main()
