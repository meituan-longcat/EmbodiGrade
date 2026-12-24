#!/usr/bin/env python3
"""Launch native G05 flow-matching training for Dual-YAM."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SFT = Path(__file__).resolve().parent
XPL = SFT / "runtime/XPolicyLab"
PACKAGED_NATIVE = SFT / "runtime/G05"
sys.path.insert(0, str(SFT.parents[1]))
from policy.common.registry import source_revision

sys.path[:0] = [str(SFT), str(XPL)]
from dual_yam_config import BASE_BYTES, BASE_REVISION, NATIVE_REVISION
from training_contract import ARX_CONTRACT, CONTRACT, PROFILES, budget, build_config, validate_data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('assets','data','raw','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--profile',choices=PROFILES,required=True)
    p.add_argument('--phase',choices=['formal','probe','reload'],default='formal')
    p.add_argument('--gpu-ids',default='0,1,2,3,4,5,6,7');p.add_argument('--resume',type=Path)
    p.add_argument('--config-only',type=Path);a=p.parse_args()
    for name in ('assets','data','raw'):
        setattr(a,name,getattr(a,name).resolve(strict=True))
    a.upstream = PACKAGED_NATIVE.resolve(strict=True)
    revision = source_revision("G05", "G05")
    if revision != NATIVE_REVISION:
        raise ValueError("Unexpected bundled GalaxeaVLA source revision")
    a.output = a.output.resolve()
    if a.config_only is not None:
        a.config_only = a.config_only.resolve()
    evidence = validate_data(a.data, a.raw)
    contract = ARX_CONTRACT if evidence["real"] else CONTRACT
    plan = budget(a.profile, a.phase, real=evidence["real"])
    ids=a.gpu_ids.split(',')
    if len(ids)!=8 or len(set(ids))!=8 or not all(v.isdigit() for v in ids):raise ValueError('Specify eight distinct GPU IDs')
    assets=json.loads((a.assets/'SIDECAR_MANIFEST.json').read_text());base=a.assets/'g05-base/checkpoints/model_state_dict.pt'
    if assets['repo_id']!='OpenGalaxea/G05' or assets['revision']!=BASE_REVISION or base.stat().st_size!=BASE_BYTES:
        raise ValueError('Exact official G05 initializer identity differs')
    sys.path[:0]=[str(a.upstream/'src'),str(a.upstream/'scripts'),str(a.upstream)]
    from omegaconf import OmegaConf
    os.chdir(a.upstream)
    cfg=build_config(a.assets,a.data,a.upstream,a.output,profile=a.profile,phase=a.phase,resume=a.resume,real=evidence["real"])
    if a.config_only:
        a.config_only.parent.mkdir(parents=True,exist_ok=True);OmegaConf.save(cfg,a.config_only)
        print(json.dumps({
            "status": "passed",
            "scope": "CPU configuration only",
            "budget": plan,
            "data": {key: evidence[key] for key in ("policy", "episodes", "frames", "dataset_root")},
        }), flush=True)
        return
    if a.output.exists() or a.output.is_symlink():raise FileExistsError(a.output)
    if Path(str(a.output)+'_runtime_cache').exists():raise FileExistsError('Fresh private JIT runtime required')
    cache_source=a.data/'hf_datasets_cache'
    if not any(cache_source.rglob('*.arrow')):raise ValueError('New CPU-built native Arrow cache required')
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu_ids
    import torch
    if torch.cuda.device_count()!=8:raise ValueError('Eight visible CUDA devices are required')
    a.output.mkdir(parents=True)
    shutil.copyfile(a.data/'raw_dual_yam_dataset_stats.json',a.output/'native_statistics.json')
    cache=a.output/'hf_datasets_cache';shutil.copytree(cache_source,cache,symlinks=True)
    OmegaConf.save(cfg,a.output/'native_config.yaml')
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=a.gpu_ids,G05_PROMPTFIX_CONTRACT=contract,G05_PROMPTFIX_PHASE=a.phase,
        G05_PROMPTFIX_PROFILE=a.profile,G05_PROMPTFIX_DATA=str(a.data),G05_PROMPTFIX_RAW=str(a.raw),G05_NATIVE_ROOT=str(a.upstream),
        G05_OFFICIAL_BASE_CHECKPOINT=str(base),G05_SEMANTIC_RECEIPT_DIR=str(a.output),
        HF_DATASETS_CACHE=str(cache),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',TORCHINDUCTOR_COMPILE_THREADS='1')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):env.pop(key,None)
    from receipt_helpers import native_ddp_command
    command=native_ddp_command(sys.executable,8,SFT/'worker.py',a.output,rank_cache_bootstrap=SFT/'training_jit_cache.py')
    # Preserve the status vocabulary in archived machine-readable receipts.
    receipt=dict(status='运行中',contract=contract,data_revision=evidence,budget=plan,command=command,
        base_revision=BASE_REVISION,native_revision=NATIVE_REVISION,base=str(base),data=str(a.data),output=str(a.output),
        native_statistics_write_target=str(a.output/'native_statistics.json'),head='FM-only',automatic_evaluation=False)
    def write():
        pending=a.output/'run_config.pending';pending.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n');pending.replace(a.output/'run_config.json')
    write()
    with (a.output/'main.log').open('x') as log:
        result=subprocess.run(command,cwd=a.upstream,env=env,stdout=log,stderr=subprocess.STDOUT)
    receipt.update(status='失败',exit_code=result.returncode,finished=time.time())
    if result.returncode==0:
        saves=[]
        for step in plan['save_steps']:
            path=a.output/f'checkpoints/step_{step}.pt';saved=torch.load(path,map_location='meta',mmap=True,weights_only=False)
            if saved['step']!=step or not saved['model_state_dict'] or not saved['optimizer_state_dict'] or not saved['scheduler_state_dict']:
                raise ValueError('Complete native recovery checkpoint required at every saved epoch/gate boundary')
            saves.append(dict(step=step,path=str(path),bytes=path.stat().st_size,full_optimizer_scheduler=True))
        if a.phase!='formal':
            for rank in range(8):
                row=json.loads((a.output/f'diagnostics/promptfix_rank_{rank}.json').read_text())
                if row.get('status')!='已通过':raise ValueError('Actual per-rank native update evidence missing')
        receipt.update(status='已通过',checkpoints=saves,scope='native training/complete saves only; no benchmark score')
    write();raise SystemExit(result.returncode)


if __name__=='__main__':main()
