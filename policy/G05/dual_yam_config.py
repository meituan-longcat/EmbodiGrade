"""Build the native G05 flow-matching configuration for Dual-YAM."""
from pathlib import Path
import math
import json

BASE_REVISION = "e312be81e90c56a55bcb26b57429bd39a335b449"
BASE_BYTES = 11440519964
NATIVE_REVISION = "89f2322b4ad016e192437adc1a2c253b05bab246"

def build_config(assets: Path, data: Path, upstream: Path, output: Path, *, gate: bool):
    from XPolicyLab.utils.process_data import get_robot_action_dim_info
    from omegaconf import OmegaConf
    from g05.utils.config.config_resolvers import register_default_resolvers
    register_default_resolvers()
    cfg = OmegaConf.load(assets / "g05-robotwin20/.hydra/config.yaml")
    cfg.data = OmegaConf.load(data / "dual_yam_input_contract.yaml")
    provenance = json.loads((data / "prompt_revision.json").read_text())
    archived_data = Path(provenance["destination"])
    for group in cfg.data.embodiment_datasets.robotwin.dataset_groups:
        paths = []
        for name in group.dataset_dirs:
            recorded = Path(name)
            relative = recorded.relative_to(archived_data) if recorded.is_absolute() else recorded
            if not relative.is_relative_to("dataset_view_hf36") or ".." in relative.parts:
                raise ValueError("Data view must remain within the accepted G05 converted layout")
            target = data / relative
            if not target.is_dir():
                raise FileNotFoundError(target)
            paths.append(str(target))
        group.dataset_dirs = paths
    robot_dims = get_robot_action_dim_info("arx_x5" if provenance["revision"] == "arx-x5-real" else "dual_yam")
    expected_widths = {"left_arm":robot_dims["arm_dim"][0],"right_arm":robot_dims["arm_dim"][1],
                       "left_gripper":robot_dims["ee_dim"][0],"right_gripper":robot_dims["ee_dim"][1]}
    for section in (cfg.data.embodiment_datasets.robotwin.shape_meta, cfg.data.processors.dual_yam.shape_meta):
        for kind in ("action", "state"):
            actual = {meta.key:meta.raw_shape for meta in section[kind]}
            if actual != expected_widths:
                raise ValueError(f"Native joint metadata disagrees with shared dual_yam dimensions: {actual}")
    cfg.resume_ckpt = None
    cfg.model.pretrained_ckpt = str(assets / "g05-base/checkpoints/model_state_dict.pt")
    cfg.model.use_pretrained_norm_stats = False
    cfg.model.model_arch.hf_processor_path = str(assets / "qwen3_5_2b_base_processor")
    cfg.model.processor.tokenizer_params.pretrained_model_name_or_path = str(assets / "qwen3_5_2b_base_processor")
    cfg.tokenizer.vq_config.ckpt_dir = str(assets / "action_tokenizer.pt")
    cfg.datastatics_path = str(data / "raw_dual_yam_dataset_stats.json")
    cfg.model.batch_size = 1 if gate else 16
    cfg.model.grad_accumulation_steps = 1
    cfg.model.max_epochs = None if gate else 10
    cfg.model.max_steps = 1 if gate else None
    cfg.model.learning_rate = 4e-5
    cfg.checkpointing_steps = 1 if gate else math.ceil(math.ceil(provenance["frames"] / 8) / 16)
    cfg.eval_steps = 1000000000
    cfg.exp_name = output.name
    cfg.output_dir = str(output)
    cfg.logger.mode = "disabled"
    cfg.logger.task = "dual_yam_sim_fm"
    cfg.logger.experiment_name = output.name
    cfg.logger.dir = str(output)
    cfg.logger.metrics.enabled = False
    cfg.logger.metrics.enable_hooks = False
    cfg.logger.metrics.enable_writer = False
    cfg.logger.metrics.enable_tensorboard = False
    cfg.logger.metrics.tensorboard_dir = str(output / "tensorboard")
    cfg.logger.metrics.spike_event_dir = str(output / "logs/spikes")
    cfg.hydra = {"run": {"dir": str(output)}, "job": {"chdir": False}}
    if gate:
        cfg.model.num_workers = 0
        cfg.model.persistent_workers = False
        cfg.model.prefetch_factor = None
        cfg.logger.log_steps = 1
        cfg.overfit_batch = 1
    resolved = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert resolved.model.model_arch.discrete_action is False
    assert resolved.model.model_arch.continuous_action is True
    assert resolved.model.model_arch.ar.ce_weight == 0
    assert resolved.model.model_arch.fm.fm_weight == 1
    assert resolved.data.val_set_proportion == 0
    assert resolved.data.embodiment_datasets.robotwin.embodiment_type == "dual_yam"
    for section in (resolved.data.embodiment_datasets.robotwin.shape_meta, resolved.data.processors.dual_yam.shape_meta):
        assert {m.lerobot_key for m in section.action} == {"action.qpos"}
        assert {m.lerobot_key for m in section.state} == {"observations.state.qpos"}
    return resolved
