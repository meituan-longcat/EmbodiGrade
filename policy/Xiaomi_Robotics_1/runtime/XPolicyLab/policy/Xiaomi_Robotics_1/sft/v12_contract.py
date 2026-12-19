"""Validate Xiaomi Dual-YAM training inputs using metadata only.

The historical v1 hash contracts remain unchanged. This module never hashes
weights, manifests, videos or normalization statistics.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CONTRACT = os.environ.get('MIBOT_DUAL_YAM_DATASET_CONTRACT', 'dual_yam_sim_v1_2')
if CONTRACT not in {'dual_yam_sim_v1_2', 'arx-x5-real'}:
    raise ValueError('Unsupported Xiaomi training dataset')
REAL = CONTRACT == 'arx-x5-real'
ROBOT = 'arx_x5' if REAL else 'dual_yam'
DOMAIN = 'real_robot' if REAL else 'eva_sim'
EPISODES, FRAMES = (210, 77231) if REAL else (950, 627702)
TAIL_BATCH = 8 if REAL else 5
WARMUP_STEPS = 302 if REAL else 500
EPOCHS = 10
WORLD_SIZE = 8
MICRO_BATCH = 8
ACCUMULATION = 4
GLOBAL_BATCH = 256
FULL_STEPS, TAIL_SAMPLES = divmod(FRAMES * EPOCHS, GLOBAL_BATCH)
FINAL_STEP = FULL_STEPS + 1
CHECKPOINT_PROTOCOL = 'arx_x5_real_v14_epoch_v1' if REAL else 'dual_yam_v12_epoch_v1'
EPOCH_CHECKPOINT_STEPS = tuple((epoch * FRAMES + GLOBAL_BATCH - 1) // GLOBAL_BATCH
                               for epoch in range(1, EPOCHS + 1))
BASE_BYTES = 10226684862
BASE_REVISION = 'ee21d524b5c52ac961d941e1bc7d6d92836c3d5e'
BASE_RECORDED_ETAG = '94d55a79122050a654b379664b644e874ff90d64ccd30a6a633f816555bcecf7'
IDENTITY_MATRIX = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def file_metadata(path: Path) -> dict:
    info = path.stat()
    if not path.is_file() or info.st_size < 1:
        raise ValueError(f'missing or empty required asset: {path}')
    return {'size': info.st_size, 'mtime_ns': info.st_mtime_ns}


def train_identity(dataset: Path, provenance: dict | None = None) -> dict:
    dataset = Path(dataset).resolve(strict=True)
    provenance_path = dataset / 'train_provenance.json'
    provenance = provenance if provenance is not None else json.loads(provenance_path.read_text())
    if (provenance.get('dataset_contract') != CONTRACT or provenance.get('domain') != DOMAIN
            or provenance.get('split') != 'train' or provenance.get('source_format') != 'lerobot_v2.1_native_train'
            or provenance.get('selected_episodes') != EPISODES or provenance.get('selected_frames') != FRAMES
            or provenance.get('complete_train_split') is not True or provenance.get('conversion_complete') is not True
            or provenance.get('eef_reframe') != 'identity'
            or provenance.get('eef_matrices') != {'left': IDENTITY_MATRIX, 'right': IDENTITY_MATRIX}):
        raise ValueError('Xiaomi requires the complete training conversion with identity transforms for both arms')
    source = Path(provenance['source_root']).resolve(strict=True)
    info = json.loads((source / 'meta/info.json').read_text())
    rows = [json.loads(line) for line in (source / 'meta/episodes.jsonl').read_text().splitlines() if line]
    if (info.get('codebase_version') != 'v2.1' or info.get('robot_type') != ROBOT
            or info.get('splits') != {'train': list(range(EPISODES)) if REAL else f'0:{EPISODES}'}
            or len(rows) != EPISODES or sum(row['length'] for row in rows) != FRAMES):
        raise ValueError('The source dataset differs from the selected training split')
    metadata = {name: file_metadata(source / 'meta' / name)
                for name in ('info.json', 'episodes.jsonl', 'tasks.jsonl')}
    if provenance.get('source_metadata') != metadata:
        raise ValueError('Dual-YAM source metadata changed since conversion')
    files = sorted((dataset / 'data').glob('chunk-*/episode_*.json'))
    if len(files) != EPISODES or [p.name for p in files] != [f'episode_{i:07d}.json' for i in range(EPISODES)]:
        raise ValueError('Converted Dual-YAM episode files are missing or misnamed')
    if REAL and provenance.get('eef_semantics', {}).get('robot_type') != ROBOT:
        raise ValueError('Missing ARX X5 end-effector metadata')
    return {'identity_mode': 'metadata', 'dataset_contract': CONTRACT,
            **({'eef_semantics': provenance['eef_semantics']} if REAL else {}), 'dataset_root': str(dataset),
            'source_root': str(source), 'source_metadata': metadata,
            'provenance_metadata': file_metadata(provenance_path), 'episodes': EPISODES,
            'frames': FRAMES, 'eef_reframe': 'identity'}


def official_base_identity(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    if path.name != 'model_states.pt' or path.parent.name != 'native_hf_pretrain':
        raise ValueError('Initialize Dual-YAM training with the official native model_states.pt')
    meta = file_metadata(path)
    marker = path.parent / '.cache/huggingface/download/model_states.pt.metadata'
    lines = marker.read_text().splitlines()
    if meta['size'] != BASE_BYTES or len(lines) < 2 or lines[:2] != [BASE_REVISION, BASE_RECORDED_ETAG]:
        raise ValueError('Xiaomi official base size/revision metadata differs')
    return {'identity_mode': 'metadata', 'path': str(path), **meta,
            'repository': 'XiaomiRobotics/Xiaomi-Robotics-1-5B',
            'revision': lines[0], 'recorded_hf_etag': lines[1]}


def validate_recipe(cfg: dict, *, tail: bool = False) -> None:
    """Check the native composed config without modifying its optimization recipe."""
    data, trainer, model = cfg['data']['params']['train_datasets'], cfg['trainer'], cfg['model']['params']
    if (data['batch_size'] != 8 or data['action_length'] != 30 or data['color_jitter'] is not True
            or data.get('exact_epochs') != EPOCHS or data.get('gradient_accumulation_steps') != 4
            or trainer['precision'] != 'bf16-mixed' or trainer['accumulate_grad_batches'] != 4
            or trainer['max_steps'] != (FINAL_STEP if tail else FULL_STEPS)
            or trainer['save_interval'] != 0 or trainer.get('enable_checkpointing') is not False
            or trainer['gradient_clip_val'] != 1.0 or trainer['gradient_clip_algorithm'] != 'norm'):
        raise ValueError('Check the batch, precision, horizon, epoch, gradient clipping and checkpoint settings against the native Dual-YAM configuration')
    optimizer = trainer['optimizer']
    if optimizer['type'] != 'deepspeed.ops.adam.FusedAdam' or optimizer['params'] != {
        'lr': 1.0, 'betas': [0.9, 0.95], 'weight_decay': 0.1, 'eps': 1e-8}:
        raise ValueError('Dual-YAM training requires the native FusedAdam settings')
    scheduler = trainer['scheduler']
    if scheduler['type'] != 'mibot.utils.cosine_warmup.get_cosine_schedule_with_warmup' or scheduler['params'] != {
        'num_training_steps': 60000, 'num_warmup_steps': WARMUP_STEPS, 'warmup_lr_start': 5e-7,
        'max_lr': 1e-5, 'min_lr': 5e-7}:
        raise ValueError('Keep the 60,000-step learning rate schedule for Dual-YAM training and short validation runs')
    if trainer['strategy']['type'] != 'deepspeed' or trainer['strategy']['params'] != {
        'allgather_bucket_size': 5e8, 'reduce_bucket_size': 5e8}:
        raise ValueError('DeepSpeed strategy differs from the native Dual-YAM training configuration')
    if model['model'] != {'type': 'xr1', 'freq_coefficient': 1.0, 'freq_excluded_dims': [17, 18, 19],
                          'ffn_gradient_checkpointing': True, 'async_train': True}:
        raise ValueError('Model settings differ from the native Dual-YAM training configuration')
    for name, shape in {'mean': (30, 60), 'std': (30, 60), 'q01': (1, 60), 'q99': (1, 60)}.items():
        values = data.get(name)
        if not isinstance(values, list) or len(values) != shape[0] or any(len(row) != shape[1] for row in values):
            raise ValueError(f'Unexpected shape for Dual-YAM normalization statistic {name}')
