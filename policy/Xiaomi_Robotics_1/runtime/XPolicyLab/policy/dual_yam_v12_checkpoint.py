"""Select an original Dual-YAM epoch checkpoint for inference without modifying it.

``step`` always means the true optimizer update, never Pi0's zero-based label
or OpenWAM's microstep filename. No weights are deserialized and no GPU is used.
The server environment is opt-in; existing selectors/defaults are unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

PROTOCOL = 'dual_yam_v12_epoch_v1'
DATASET = 'dual_yam_sim_v1_2'
PER_EPOCH = {'Pi_0':2451,'Pi_05':2451,'InternVLA_A1_5':1226,
             'GR00T_N17':959,'Xiaomi_Robotics_1':2452,'OpenWAM':2449}


def _file(path: Path) -> Path:
    if not path.is_file() or path.is_symlink() or path.stat().st_size < 1:
        raise ValueError(f'missing/unsafe inference file: {path}')
    return path


def _json(path: Path) -> dict:
    _file(path)
    if path.stat().st_size > 32*1024*1024:
        raise ValueError(f'oversized inference JSON: {path}')
    value=json.loads(path.read_text())
    if not isinstance(value,dict):
        raise ValueError(f'inference JSON must be an object: {path}')
    return value


def _exact(value: dict, expected: dict, label: str):
    for key,wanted in expected.items():
        if value.get(key)!=wanted or type(value.get(key)) is not type(wanted):
            raise ValueError(f'{label}: {key} does not match the Dual-YAM input contract')


def _path(value) -> Path:
    supplied=Path(value)
    if not supplied.is_absolute() or '..' in supplied.parts:
        raise ValueError('checkpoint must be an explicit absolute non-traversing path')
    if supplied.resolve(strict=True)!=supplied or supplied.is_symlink():
        raise ValueError('checkpoint must not select a symlink/latest alias')
    return resolve_checkpoint_root({'checkpoint_path':str(supplied)},supplied.parent,
                                   policy_dir=supplied.parent,explicit_keys=('checkpoint_path',))


def _epoch(policy, step):
    if policy not in PER_EPOCH or type(step) is not int or step < 1:
        raise ValueError('supported policy and positive integer optimizer step are required')
    unit=PER_EPOCH[policy]
    if step%unit or not 1<=step//unit<=10:
        raise ValueError('The optimizer step must match one of the ten Dual-YAM epoch boundaries')
    return step//unit


def validate_v12_checkpoint(policy: str, step: int, path) -> dict:
    """Validate one exact native epoch and return JSON-safe inference metadata."""
    epoch=_epoch(policy,step);q=_path(path)
    out={'policy':policy,'optimizer_step':step,'epoch':epoch,'checkpoint':str(q),
         'checkpoint_protocol':PROTOCOL,'dataset_contract':DATASET,'is_final':epoch==10,
         'validation_scope':'CPU metadata/structural inference bundle; not GPU reload'}
    if policy in ('Pi_0','Pi_05'):
        native=step-int(policy=='Pi_0')
        if q.name!=str(native) or q.parent.name!='checkpoints':
            raise ValueError('OpenPI epoch directory does not match its native saved step')
        run=q.parent.parent;config=_json(run/'run_config.json');final=_json(run/'finalize.json')
        _exact(config,{'policy':policy,'dataset_contract':DATASET},'OpenPI run')
        _exact(config['settings'],{'checkpoint_protocol':PROTOCOL,'full_epochs':10,
               'updates_per_epoch':2451,'budget_steps':24510},'OpenPI epoch schedule')
        if config.get('data',{}).get('episodes')!=950 or config.get('data',{}).get('frames')!=627702:
            raise ValueError('OpenPI source TRAIN identity differs')
        _exact(final,{'status':'passed','is_final':True,'checkpoint_protocol':PROTOCOL,
                      'observed_optimizer_steps':24510},'OpenPI final durability')
        if step not in final.get('saved_optimizer_steps',[]):raise ValueError('epoch not in saved ledger')
        metadata=_json(q/'_CHECKPOINT_METADATA')
        if metadata.get('commit_timestamp_nsecs',0)<=0:raise ValueError('Orbax checkpoint was not committed')
        _file(q/'params/_METADATA');_file(q/'assets/dual_yam/norm_stats.json')
        out.update(native_step=native,run_root=str(run),action_space='qpos',action_mode='abs')
    elif policy=='InternVLA_A1_5':
        if q.name!='pretrained_model' or q.parent.name!=f'{step:06d}' or q.parent.parent.name!='checkpoints':
            raise ValueError('InternVLA native epoch path differs')
        run=q.parents[2];contract=_json(run/'v12_run_contract.json')
        _exact(contract,{'policy':policy,'dataset_contract':DATASET,'checkpoint_protocol':PROTOCOL,
               'episodes':950,'frames':627702,'full_optimizer_steps':12260,
               'training_complete':True,'exit_code':0},'InternVLA run')
        if step not in contract.get('scheduled_checkpoint_steps',[]):raise ValueError('epoch not in native schedule')
        _file(q/'model.safetensors');_json(q/'config.json');_json(q/'stats.json')
        cfg=_json(q/'train_config.json')
        if cfg.get('dataset',{}).get('action_mode')!='delta':raise ValueError('InternVLA requires native delta restoration for Dual-YAM inference')
        out.update(native_step=step,run_root=str(run),action_space='qpos',action_mode='delta')
    elif policy=='GR00T_N17':
        if q.name!=f'checkpoint-{step}':raise ValueError('GR00T native checkpoint label differs')
        run=q.parent;contract=_json(run/'v12_run_contract.json')
        _exact(contract,{'policy':policy,'dataset_contract':DATASET,'checkpoint_protocol':PROTOCOL,
               'episodes':950,'frames':627702,'full_optimizer_steps':9590,
               'training_complete':True,'exit_code':0},'GR00T run')
        if step not in contract.get('scheduled_checkpoint_steps',[]):raise ValueError('epoch not in native schedule')
        _exact(_json(q/'.xpl_complete.json'),{'global_step':step,'world_size':8},'GR00T save marker')
        index=_json(q/'model.safetensors.index.json')
        shards=set(index.get('weight_map',{}).values())
        if not shards:raise ValueError('GR00T shard index is empty')
        for name in shards:
            if Path(name).name!=name:raise ValueError('unsafe GR00T shard name')
            _file(q/name)
        for name in ('config.json','statistics.json','processor_config.json','embodiment_id.json'):_json(q/name)
        out.update(native_step=step,run_root=str(run),action_space='qpos',action_mode='abs')
    elif policy=='Xiaomi_Robotics_1':
        expected=f'epoch_{epoch:02d}_step_{step:08d}.ckpt' if epoch<10 else 'last.ckpt'
        if q.name!=expected:raise ValueError('The Xiaomi checkpoint filename does not match the selected Dual-YAM epoch')
        artifact=q.parent;run=artifact.parents[1];contract=_json(run/'xpolicy_v12_contract.json')
        _exact(contract,{'dataset_contract':DATASET,'checkpoint_protocol':PROTOCOL,'epochs':10,
               'source_samples':627702,'optimizer_budget':24520,'eef_reframe':'identity'},'Xiaomi run')
        if contract.get('epoch_checkpoint_steps')!=[2452*i for i in range(1,11)]:
            raise ValueError('The Xiaomi epoch schedule differs from the expected Dual-YAM sample counts')
        identity=contract.get('train_metadata_identity',{})
        _exact(identity,{'identity_mode':'metadata','dataset_contract':DATASET,
               'episodes':950,'frames':627702,'eef_reframe':'identity'},'Xiaomi TRAIN provenance')
        marker=_json(q/'xpolicy_exact_checkpoint.json')
        _exact(marker,{'format_version':3,'epoch_index':epoch,'optimizer_step':step,
               'dataset_contract':DATASET,'checkpoint_protocol':PROTOCOL,'retained_model':True,
               'recovery_only':False,'final':epoch==10,'validation_only':False,
               'source_samples':627702,'epochs':10,'world_size':8,'micro_batch':8,'accumulation':4},'Xiaomi native save marker')
        if marker.get('train_metadata_identity')!=identity:raise ValueError('Xiaomi checkpoint/run TRAIN provenance differs')
        _exact(marker,{'phase':'tail' if epoch==10 else 'full',
                      'completed_samples':6277020 if epoch==10 else step*256},'Xiaomi sample coverage')
        _file(artifact/'config.py');_file(artifact/'config.yaml')
        state=_file(q/'checkpoint/mp_rank_00_model_states.pt')
        out.update(native_step=step,run_root=str(run),artifact_dir=str(artifact),state_file=str(state),
                   action_space='eef',action_mode='abs',eef_reframe='identity')
    else:
        micro=19586*epoch
        if q.name!=f'checkpoint_step_{micro}.safetensors':raise ValueError('OpenWAM optimizer/microstep mapping differs')
        from XPolicyLab.policy.OpenWAM.v12_epoch_eval_checkpoint import select_v12_epoch_checkpoint
        selected=select_v12_epoch_checkpoint(q.parent,epoch=epoch)
        if Path(selected['weights'])!=q or selected['optimizer_step']!=step:
            raise ValueError('The native OpenWAM selector returned a different Dual-YAM checkpoint')
        index=_json(q.parent.parent/'checkpoint_index.json')
        _exact(index,{'checkpoint_protocol':PROTOCOL,'checkpoint_count':10,
                      'action_target_protocol':'dual_yam_full_command_v1'},'OpenWAM Dual-YAM checkpoint ledger')
        entries=[r for r in index.get('eval_milestones',[]) if r.get('epoch')==epoch]
        if len(entries)!=1:raise ValueError('OpenWAM epoch missing/ambiguous in native checkpoint ledger')
        _exact(entries[0],{'optimizer_step':step,'native_micro_step':micro,'bytes':q.stat().st_size},'OpenWAM ledger entry')
        if Path(entries[0]['weights']).name!=q.name:raise ValueError('OpenWAM weight ledger names a different file')
        out.update(native_step=micro,run_root=str(q.parent.parent),native_dir=str(q.parent),
                   action_space='eef',action_mode='abs',normalization_stats=str(selected['normalization_stats']),
                   training_target='dual_yam_full_command_v1',input_color_order='bgr')
    return out


def v12_server_environment(policy: str, checkpoint, policy_env, model_root) -> dict[str,str]:
    """Flat explicit overrides consumed by existing setup_eval_policy_server.sh.

    The caller still owns ports, GPU assignment and process lifetime. This does
    not start a server or mutate environment/weights. Chunk10 is consumed by the
    evaluator; native policy inference lengths/precision remain unchanged.
    """
    q=Path(checkpoint);prefix=Path(policy_env);models=Path(model_root)
    if policy not in PER_EPOCH:raise ValueError('Unsupported policy for Dual-YAM epoch inference')
    if not prefix.is_absolute() or not os.access(prefix/'bin/python',os.X_OK):
        raise ValueError('exact shared policy environment is not executable')
    if not models.is_absolute() or not models.is_dir():raise ValueError('explicit shared model root required')
    if policy=='Pi_0':step=int(q.name)+1
    elif policy=='Pi_05':step=int(q.name)
    elif policy=='InternVLA_A1_5':step=int(q.parent.name)
    elif policy=='GR00T_N17':step=int(q.name.removeprefix('checkpoint-'))
    elif policy=='Xiaomi_Robotics_1':step=_json(q/'xpolicy_exact_checkpoint.json')['optimizer_step']
    else:
        micro=int(q.stem.removeprefix('checkpoint_step_'))
        if micro%19586:raise ValueError('OpenWAM weight is not an epoch')
        step=(micro//19586)*2449
    selected=validate_v12_checkpoint(policy,step,q)
    # The evaluator's client interpreter can differ from the model interpreter.
    # Never leak the client's libstdc++/CUDA paths into a native policy process.
    # Inspect directory metadata only; importing torch would initialize runtime
    # machinery in the client just to discover a library path.
    libraries=[prefix/'lib',*sorted(prefix.glob('lib/python*/site-packages/torch/lib'))]
    libraries=[p for p in libraries if p.is_dir()]
    env={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
         'LD_LIBRARY_PATH':':'.join(map(str,libraries))}
    if policy in ('Pi_0','Pi_05'):
        tokenizer=models/'pi05/openpi-assets/big_vision/paligemma_tokenizer.model';_file(tokenizer)
        env.update(OPENPI_DATA_HOME=str(tokenizer.parent.parent),XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   OPENPI_ASSETS_DIR=str(q/'assets'))
        env['PI0_EVAL_REPO_ID' if policy=='Pi_0' else 'PI05_EVAL_REPO_ID']='dual_yam'
    elif policy=='InternVLA_A1_5':
        qwen=models/'qwen3.5-2b'
        for name in ('config.json','tokenizer.json','model.safetensors.index.json'):_file(qwen/name)
        env.update(INTERNVLA_CKPT_PATH=str(q),INTERNVLA_ACTION_MODE='delta',INTERNVLA_INFER_HORIZON='20',
                   INTERNVLA_VLM_MODEL_PATH=str(qwen),INTERNVLA_PYTHON=str(prefix/'bin/python'))
    elif policy=='GR00T_N17':
        cosmos=models/'cosmos-reason2-2b';_file(cosmos/'config.json')
        env.update(GR00T_MODEL_DIR=str(q),GR00T_COSMOS_MODEL=str(cosmos),GR00T_VIDEO_BACKEND='pyav')
    elif policy=='Xiaomi_Robotics_1':
        qwen=models/'qwen3-vl-4b-instruct'
        for name in ('config.json','tokenizer.json','preprocessor_config.json'):_file(qwen/name)
        env.update(MIBOT_MODEL_DIR=str(q),MIBOT_EEF_REFRAME='identity',MIBOT_REPLAN_STEPS='0',
                   MIBOT_EVAL_OPTIMIZER_STEP=str(step),MIBOT_VLM_PROCESSOR_PATH=str(qwen),
                   MIBOT_CHECKPOINT_PROTOCOL=PROTOCOL,MIBOT_V12_EPOCH=str(selected['epoch']),
                   MIBOT_PYTHON=str(prefix/'bin/python'))
    else:
        source=models/'openwam/source'
        if not (source/'openwam').is_dir():raise ValueError('OpenWAM original runtime source missing')
        env.update(OPENWAM_PYTHON=str(prefix/'bin/python'),OPENWAM_SOURCE_ROOT=str(source),
                   OPENWAM_CHECKPOINT_DIR=selected['native_dir'],OPENWAM_NORMALIZATION_STATS=selected['normalization_stats'],
                   OPENWAM_FULL_COMMAND_TARGET='dual_yam_full_command_v1',OPENWAM_GRIPPER_TARGET='next_state',
                   OPENWAM_CHECKPOINT_PROTOCOL=PROTOCOL,OPENWAM_EVAL_EPOCH=str(selected['epoch']),
                   OPENWAM_EVAL_OPTIMIZER_STEP=str(step),OPENWAM_INPUT_COLOR_ORDER='bgr',
                   OPENWAM_DENOISE_STEPS='10',OPENWAM_REPLAN_STEPS='32',OPENWAM_DIT_CACHE='true')
    return env
