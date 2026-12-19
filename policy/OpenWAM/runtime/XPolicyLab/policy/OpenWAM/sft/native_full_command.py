"""Process-local full EEF-command supervision for explicitly enabled Dual-YAM.

The native implementation and the existing gripper-only adapter stay unchanged.
Only this opt-in entry replaces action labels and their normalization binding;
measured proprioception, image windows, indexing, padding and masks stay native.
"""

from __future__ import annotations


def enable_dual_yam_full_command_targets(*, protocol: str | None = None, dataset_root=None) -> dict:
    import inspect
    import json
    import os
    import textwrap
    from pathlib import Path

    import numpy as np

    try:
        from . import full_command_targets as targets
        from .native_real import enable_dual_yam_real
    except ImportError:
        import full_command_targets as targets
        from native_real import enable_dual_yam_real

    selected = targets.resolve_full_command_target(protocol)
    if selected == targets.NATIVE_TARGET:
        return {"action_target_protocol": selected, "patched": False}
    if os.environ.get("OPENWAM_FULL_COMMAND_TARGET") != targets.FULL_COMMAND_TARGET:
        raise ValueError("full command reader requires explicit OPENWAM_FULL_COMMAND_TARGET=dual_yam_full_command_v1")
    if os.environ.get("OPENWAM_GRIPPER_TARGET", targets.NATIVE_TARGET) != targets.NATIVE_TARGET:
        raise ValueError("full command reader cannot be combined with the legacy gripper-only patch")
    if os.environ.get("OPENWAM_IDENTITY_MODE") != "metadata":
        raise ValueError("full command reader requires OPENWAM_IDENTITY_MODE=metadata")
    root_value = dataset_root or os.environ.get("OPENWAM_DATASET_ROOT")
    if not root_value:
        raise ValueError("full command targets require an explicit OPENWAM_DATASET_ROOT")
    root = Path(root_value).resolve(strict=True)
    summary = json.loads((root / "meta/conversion_summary.json").read_text(encoding="utf-8"))
    targets.validate_dual_yam_full_metadata(summary)
    robot = summary["env_cfg_type"]
    if os.environ.get("OPENWAM_DATASET_CONTRACT", summary.get("dataset_contract")) != summary.get("dataset_contract"):
        raise ValueError("The OpenWAM training recipe and converted dataset contract differ")
    if (
        summary.get("action_target_protocol") != targets.FULL_COMMAND_TARGET
        or summary.get("gripper_target_protocol") != targets.FULL_COMMAND_TARGET
    ):
        raise ValueError("full command targets require a fresh dataset view with explicit target protocol")
    stats_path = targets.full_command_stats_path(root)
    payload = np.load(stats_path, allow_pickle=True).item()
    targets.validate_full_command_stats_payload(payload, summary)
    targets.validate_full_command_stats_identity(root, payload)

    enable_dual_yam_real()
    from openwam.dataloader import robodojo as native
    from openwam.dataloader.transforms.normalize import Normalizer, YAML_TO_NORM_MODE

    if getattr(native.RoboDojoDataset, "_xpl_gripper_target_root", None) is not None:
        raise ValueError("legacy gripper-only reader is already installed in this process")
    baseline_path = root / "meta" / targets.NATIVE_STATS_FILENAME.format(robot=robot)
    native_state_stats = native._load_validated_stats(baseline_path, None, variant="real", embodiment=robot)
    native._load_validated_stats(stats_path, None, variant="real", embodiment=robot)
    for key in targets.STAT_KEYS:
        if not np.array_equal(np.asarray(payload["eef_state"][key]), native_state_stats[key]):
            raise ValueError(f"full command statistics changed measured input normalization: {key}")

    installed = getattr(native.RoboDojoDataset, "_xpl_full_command_target_root", None)
    if installed is not None:
        if installed != str(root):
            raise ValueError("a full command target reader is already bound to another dataset")
        return {
            "action_target_protocol": selected, "patched": True,
            "dataset_root": str(root), "normalization_stats_path": str(stats_path),
        }

    original_init = native.RoboDojoDataset.__init__
    init_signature = inspect.signature(original_init)
    original_sample = native.RoboDojoDataset._build_sample
    sample_source = textwrap.dedent(inspect.getsource(original_sample))
    read_anchor = "        sampled_video = []\n"
    transform_anchor = (
        "    transformed = states\n"
        "    if self._normalizer is not None:\n"
        "        transformed = self._normalizer.normalize(transformed)\n"
    )
    anchors = (
        "def _build_sample(", read_anchor, transform_anchor,
        "    actual_length = min(self.num_frames, episode_length - start)\n",
        "    action = torch.from_numpy(transformed[1 : self.num_frames])\n",
        "        [action_index + 1 < actual_length for action_index in range(self.num_action_steps)],\n",
    )
    if any(sample_source.count(anchor) != 1 for anchor in anchors):
        raise RuntimeError("native RoboDojo sample binding changed; refusing full command target patch")

    def ensure_full_command_stats(dataset_dir, *, variant, embodiment):
        if variant != "real" or embodiment != robot or Path(dataset_dir).resolve(strict=True) != root:
            raise ValueError("dual_yam_full_command_v1 cannot select RoboDojo or an unknown dataset")
        return stats_path

    def init_full_command_dataset(self, *args, **kwargs):
        bound = init_signature.bind_partial(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        formal_root = values.get("dataset_root") or values.get("data_root")
        if (
            values.get("variant") != "real"
            or values.get("embodiment") != robot
            or formal_root is None
            or Path(formal_root).resolve(strict=True) != root
        ):
            raise ValueError("dual_yam_full_command_v1 cannot select RoboDojo or an unknown dataset")
        requested = values.get("normalization_stats_path")
        if requested is not None and Path(requested).resolve(strict=True) != stats_path:
            raise ValueError("full command reader must use its protocol-specific normalization statistics")
        bound.arguments["normalization_stats_path"] = stats_path
        original_init(*bound.args, **bound.kwargs)
        self._xpl_full_command_state_normalizer = None
        if self._normalizer is not None:
            state_stats = {key: np.asarray(payload["eef_state"][key], dtype=np.float32) for key in targets.STAT_KEYS}
            self._xpl_full_command_state_normalizer = Normalizer(
                mode=YAML_TO_NORM_MODE[self.normalize_mode], stats=state_stats,
            )

    def transform_full_command_window(dataset, states, commands, actual_length):
        if states.shape != (dataset.num_frames, 20) or commands.shape != (actual_length, 20):
            raise ValueError("native full command window no longer has the expected EEF20 shape")
        action = targets.full_eef20_targets(
            states[:actual_length], commands, num_action_steps=dataset.num_action_steps,
        )
        proprio = states[0:1]
        if dataset._normalizer is not None:
            action = dataset._normalizer.normalize(action)
            proprio = dataset._xpl_full_command_state_normalizer.normalize(proprio)
        return np.concatenate([proprio, action], axis=0)

    sample_source = sample_source.replace("def _build_sample(", "def _xpl_build_full_command_sample(", 1)
    sample_source = sample_source.replace(
        read_anchor,
        "        commands = _xpl_read_full_commands(handle, start, start + actual_length)\n" + read_anchor,
        1,
    )
    sample_source = sample_source.replace(
        transform_anchor,
        "    transformed = _xpl_transform_full_command_window(self, states, commands, actual_length)\n",
        1,
    )
    namespace = dict(native.__dict__)
    namespace.update(
        _xpl_read_full_commands=targets.read_dual_yam_full_commands,
        _xpl_transform_full_command_window=transform_full_command_window,
    )
    exec(compile(sample_source, str(Path(__file__).resolve()), "exec"), namespace)
    # Publish the patch only after every identity check and source anchor passed.
    native.RoboDojoDataset.__init__ = init_full_command_dataset
    native.RoboDojoDataset._build_sample = namespace["_xpl_build_full_command_sample"]
    native.RoboDojoDataset._xpl_full_command_target_root = str(root)
    native.ensure_robodojo_stats = ensure_full_command_stats
    return {
        "action_target_protocol": selected, "patched": True,
        "dataset_root": str(root), "normalization_stats_path": str(stats_path),
    }
