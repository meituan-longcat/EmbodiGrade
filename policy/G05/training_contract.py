"""Validate G05 Dual-YAM training data, optimizer budgets and checkpoints."""
import json
import math
from pathlib import Path

CONTRACT='dual_yam_sim_v12_promptfix_FM_20261101'
ARX_CONTRACT = 'arx-x5-real'
PROFILES={'h20-native16':(16,1),'h800-micro4ga4':(4,4)}


def budget(profile,phase='formal', *, real=False):
    if profile not in PROFILES or phase not in ('formal','probe','reload'):raise ValueError('Unknown G05 flow-matching profile or phase')
    episodes, frames = (210, 77231) if real else (950, 627702)
    micro,ga=PROFILES[profile];world=8;per_rank=math.ceil(frames/world)
    batches=math.ceil(per_rank/micro)
    # A short probe stops before the incomplete group at the end of a real epoch.
    limit = {'probe': 2, 'reload': 3}.get(phase)
    if batches % ga and (limit is None or limit * ga > batches):
        raise ValueError('Native incomplete accumulation groups would change the budget')
    steps = math.ceil(batches / ga)
    if steps != (604 if real else 4904) or world*micro*ga!=128:raise ValueError('G05 update budget or global batch changed')
    return dict(profile=profile,phase=phase,world_size=world,micro_batch=micro,gradient_accumulation=ga,
        global_batch=128,episodes=episodes,frames=frames,epochs=10,optimizer_steps_per_epoch=steps,
        optimizer_steps=limit if limit is not None else steps*10,
        save_steps=[steps*n for n in range(1,11)] if phase=='formal' else [2 if phase=='probe' else 3],
        micro_batches_per_epoch=batches,sampler_samples_per_rank=per_rank,
        tail_semantics='unchanged native per-micro mean/GA; no dropped group or sample reweighting')


def _provenance_path(value):
    path = Path(value)
    if not path.parts or ".." in path.parts:
        raise ValueError("Unsafe G05 training provenance path")
    return path


def validate_data(data, raw):
    """Verify the archived prompt correction records against explicitly supplied local paths."""
    data = Path(data).resolve(strict=True)
    raw = Path(raw).resolve(strict=True)
    info = json.loads((raw / "meta/info.json").read_text())
    real = info.get("robot_type") == "arx_x5"
    revision = "arx-x5-real" if real else "promptfix_20261101"
    episodes, frames = (210, 77231) if real else (950, 627702)
    affected = [] if real else list(range(880, 890))
    raw_receipt_path = raw / "prompt_revision.json"
    raw_receipt = json.loads(raw_receipt_path.read_text())
    if (raw_receipt.get("status") != "已通过" or raw_receipt.get("revision") != revision
            or (raw_receipt.get("episodes"), raw_receipt.get("frames")) != (episodes, frames)
            or (not real and (raw_receipt.get("nontext_parquet_verified") != 950
                              or raw_receipt.get("only_prompt_changes_confirmed") is not True))
            or raw_receipt.get("affected_episode_indices") != affected):
        raise ValueError("Raw training data provenance differs from the accepted archive")
    archived_raw = _provenance_path(raw_receipt["destination"])
    if real:
        registered = json.loads(Path(__file__).with_name("training_inputs.json").read_text())["arx_x5"]
        if raw_receipt.get("accepted_export_sha256") != registered["accepted_export_sha256"]:
            raise ValueError("The G05 ARX training export fingerprint differs")
    if (info.get("codebase_version") != "v2.1" or info.get("robot_type") not in {"arx_x5", "dual_yam"}
            or info.get("splits") != {"train": list(range(episodes)) if real else "0:950"}
            or (info.get("total_episodes"), info.get("total_frames")) != (episodes, frames)):
        raise ValueError("Raw TRAIN metadata differs from the registered profile")
    converted_path = data / "prompt_revision.json"
    converted = json.loads(converted_path.read_text())
    archived_data = _provenance_path(converted["destination"])
    if (archived_raw.is_absolute() != archived_data.is_absolute()
            or converted.get("source_raw") != raw_receipt.get("destination")
            or converted.get("status") != "已通过" or converted.get("revision") != revision
            or converted.get("policy") != "G05"
            or (converted.get("episodes"), converted.get("frames")) != (episodes, frames)
            or converted.get("verified_prompt_episodes") != episodes
            or converted.get("instructions_all_match_new_raw") is not True
            or converted.get("affected_episode_indices") != affected):
        raise ValueError("Converted G05 data does not match the raw acceptance")
    for name in ("CPU_STATS_ACCEPTANCE.json", "CPU_LOADER_ACCEPTANCE.json", "CPU_PROMPTFIX_CACHE_ACCEPTANCE.json"):
        row = json.loads((data / name).read_text())
        if (row.get("status") != "已通过" or row.get("revision") != revision
                or row.get("destination") != str(archived_data)
                or row.get("source_raw") != raw_receipt["destination"]
                or (row.get("episodes"), row.get("frames")) != (episodes, frames)):
            raise ValueError("Native CPU data/cache identity differs: " + name)
    cache = json.loads((data / "CPU_PROMPTFIX_CACHE_ACCEPTANCE.json").read_text())
    if (cache.get("old_arrow_reused") is not False or cache.get("fresh_cache_built") is not True
            or cache.get("actual_native_RGB_processor_and_collate") is not True
            or cache.get("cuda_initialized") is not False):
        raise ValueError("Fresh CPU Arrow and RGB acceptance required")
    files = cache.get("actual_native_arrow_cache_files", [])
    if not files or sum(row["rows"] for row in files) != frames:
        raise ValueError("Native Arrow rows differ")
    for row in files:
        relative = _provenance_path(row["path"]).relative_to(archived_data / "hf_datasets_cache")
        path = data / "hf_datasets_cache" / relative
        if not path.is_file() or path.stat().st_size != row["bytes"]:
            raise ValueError(f"Native Arrow cache file identity differs: {relative}")
    return {
        "data_revision": revision, "raw_root": str(raw), "dataset_root": str(data), "policy": "G05",
        "episodes": episodes, "frames": frames, "real": real, "affected_episode_indices": affected,
        "raw_acceptance": str(raw_receipt_path), "converted_acceptance": str(converted_path),
    }


def build_config(assets,data,upstream,output,*,profile,phase='formal',resume=None,real=False):
    from dual_yam_config import build_config as original
    cfg=original(Path(assets),Path(data),Path(upstream),Path(output),gate=False)
    plan=budget(profile,phase,real=real)
    cfg.model.batch_size=plan['micro_batch'];cfg.model.grad_accumulation_steps=plan['gradient_accumulation']
    cfg.model.max_epochs=10 if phase=='formal' else None
    cfg.model.max_steps=None if phase=='formal' else plan['optimizer_steps']
    cfg.checkpointing_steps=plan['optimizer_steps_per_epoch'] if phase=='formal' else plan['save_steps'][0]
    cfg.datastatics_path=str(Path(output)/'native_statistics.json')
    cfg.resume_ckpt=None if resume is None else str(Path(resume).resolve())
    if (phase=='reload')!=(resume is not None):raise ValueError('Only independent reload may select saved probe2')
    cfg.logger.task=ARX_CONTRACT if real else CONTRACT
    if real:
        cfg.model.warmup_ratio = None
        # Short probes require a nonzero first update. Keep the full epoch of warmup for training.
        cfg.model.warmup_steps = plan['optimizer_steps_per_epoch'] if phase == 'formal' else 0
        cfg.logger.log_steps = 1
    if phase!='formal':cfg.logger.log_steps=1
    return cfg


def permit_save(step,batch_idx,has_optimizer,successful,profile,phase,*,real=False):
    plan=budget(profile,phase,real=real)
    if not has_optimizer:return False # Never overwrite a complete recovery point with final inference-only duplicate.
    return step in plan['save_steps'] and batch_idx%plan['gradient_accumulation']==0 and step not in successful
