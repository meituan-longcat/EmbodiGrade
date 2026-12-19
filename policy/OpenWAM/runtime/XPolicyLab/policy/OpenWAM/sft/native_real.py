"""Register dual_yam with OpenWAM's existing real-robot EEF contract.

The mounted native source only lists its original RoboDojo embodiments.  Its
real reader is otherwise robot-agnostic: it consumes per-arm-base xyz+wxyz
poses without a calibration transform.  Keep this narrow compatibility change
in the adapter so the shared native source remains an unchanged base input.
"""

from __future__ import annotations


def enable_dual_yam_real() -> dict:
    from openwam.dataloader import robodojo_contract as contract

    expected = {
        "contract_id": "robodojo-real-native-eef20-v1",
        "source_frame": "per_arm_robot_base_position_and_orientation_wxyz",
        "target_frame": "per_arm_robot_base",
    }
    actual = {
        "contract_id": contract.ROBODOJO_REAL_CONTRACT_ID,
        "source_frame": contract.ROBODOJO_REAL_SOURCE_FRAME,
        "target_frame": contract.ROBODOJO_TARGET_FRAME,
    }
    if actual != expected:
        raise RuntimeError(f"OpenWAM real EEF contract changed: {actual}")
    if "dual_yam" not in contract.ROBODOJO_REAL_EMBODIMENTS:
        contract.ROBODOJO_REAL_EMBODIMENTS = (
            *contract.ROBODOJO_REAL_EMBODIMENTS,
            "dual_yam",
        )
    try:
        from .identity_contract import identity_mode
    except ImportError:
        from identity_contract import identity_mode
    if identity_mode() == "metadata":
        from openwam.dataloader import robodojo as native
        if not getattr(native, "_xpl_metadata_frame_identity", False):
            original = native.real_frame_contract_fingerprint

            def pinned_dual_yam_frame_identity(embodiment):
                if embodiment == "arx_x5":
                    return "metadata-only:arx_x5:real-v14:per-arm-base_link:link6:metre:wxyz"
                if embodiment != "dual_yam":
                    raise ValueError("metadata-only frame identity requires Dual-YAM or ARX X5")
                # Previously verified schema marker, reused verbatim. No hash
                # function is called in the metadata-only contract.
                return "eec37b4a311fb50188ba90cf72210fd5d3ef20cc5a338533791dd05dc1a956f0"

            native.real_frame_contract_fingerprint = pinned_dual_yam_frame_identity
            native._xpl_metadata_frame_identity = original
    return contract.robodojo_real_frame_contract("dual_yam")


def enable_dual_yam_gripper_targets(*, protocol: str | None = None, dataset_root=None) -> dict:
    """Patch the process-local reader only for a verified command dataset view.

    Copy the native sample function at runtime and replace its raw target and
    normalization binding. Camera loading, window indexing, padding, masks,
    augmentation, and unified action mapping remain the native implementation.
    The shared OpenWAM source tree is never written.
    """
    import inspect
    import json
    import os
    import textwrap
    from pathlib import Path

    import numpy as np

    try:
        from . import gripper_targets as targets
    except ImportError:
        import gripper_targets as targets
    COMMAND_TARGET = targets.COMMAND_TARGET
    NATIVE_TARGET = targets.NATIVE_TARGET
    NATIVE_STATS_FILENAME = targets.NATIVE_STATS_FILENAME
    STAT_KEYS = targets.STAT_KEYS
    command_stats_path = targets.command_stats_path
    mixed_eef20_targets = targets.mixed_eef20_targets
    read_dual_yam_commands = targets.read_dual_yam_commands
    resolve_gripper_target = targets.resolve_gripper_target
    validate_command_stats_payload = targets.validate_command_stats_payload
    validate_command_stats_identity = targets.validate_command_stats_identity
    validate_dual_yam_metadata = targets.validate_dual_yam_metadata

    selected = resolve_gripper_target(protocol)
    if selected == NATIVE_TARGET:
        return {"gripper_target_protocol": selected, "patched": False}
    root_value = dataset_root or os.environ.get("OPENWAM_DATASET_ROOT")
    if not root_value:
        raise ValueError("command gripper targets require an explicit OPENWAM_DATASET_ROOT")
    root = Path(root_value).resolve(strict=True)
    raw_summary = (root / "meta/conversion_summary.json").read_bytes()
    summary = json.loads(raw_summary)
    validate_dual_yam_metadata(summary)
    if summary.get("gripper_target_protocol") != COMMAND_TARGET:
        raise ValueError("command targets require a fresh dataset view with explicit target protocol")
    stats_path = command_stats_path(root)
    payload = np.load(stats_path, allow_pickle=True).item()
    validate_command_stats_payload(payload, summary)
    validate_command_stats_identity(root, payload)
    enable_dual_yam_real()
    from openwam.dataloader import robodojo as native
    from openwam.dataloader.transforms.normalize import Normalizer, YAML_TO_NORM_MODE

    baseline_path = root / "meta" / NATIVE_STATS_FILENAME
    native_state_stats = native._load_validated_stats(baseline_path, None, variant="real", embodiment="dual_yam")
    native._load_validated_stats(stats_path, None, variant="real", embodiment="dual_yam")
    for key in STAT_KEYS:
        if not np.array_equal(np.asarray(payload["eef_state"][key]), native_state_stats[key]):
            raise ValueError(f"command statistics changed measured input normalization: {key}")

    installed = getattr(native.RoboDojoDataset, "_xpl_gripper_target_root", None)
    if installed is not None:
        if installed != str(root):
            raise ValueError("a command target reader is already bound to another dataset")
        return {"gripper_target_protocol": selected, "patched": True, "dataset_root": str(root)}

    original_init = native.RoboDojoDataset.__init__
    init_signature = inspect.signature(original_init)
    original_sample = native.RoboDojoDataset._build_sample

    def ensure_command_stats(dataset_dir, *, variant, embodiment):
        if variant != "real" or embodiment != "dual_yam" or Path(dataset_dir).resolve(strict=True) != root:
            raise ValueError("dual_yam_command_v1 cannot select RoboDojo or an unknown dataset")
        return stats_path

    def init_command_dataset(self, *args, **kwargs):
        bound = init_signature.bind_partial(self, *args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        formal_root = values.get("dataset_root") or values.get("data_root")
        if (
            values.get("variant") != "real"
            or values.get("embodiment") != "dual_yam"
            or Path(formal_root).resolve(strict=True) != root
        ):
            raise ValueError("dual_yam_command_v1 cannot select RoboDojo or an unknown dataset")
        requested = values.get("normalization_stats_path")
        if requested is not None and Path(requested).resolve(strict=True) != stats_path:
            raise ValueError("command reader must use its protocol-specific normalization statistics")
        # Binding preserves positional native calls as well as keyword calls.
        bound.arguments["normalization_stats_path"] = stats_path
        original_init(*bound.args, **bound.kwargs)
        self._xpl_state_normalizer = None
        if self._normalizer is not None:
            state_stats = {key: np.asarray(payload["eef_state"][key], dtype=np.float32) for key in STAT_KEYS}
            self._xpl_state_normalizer = Normalizer(
                mode=YAML_TO_NORM_MODE[self.normalize_mode], stats=state_stats,
            )

    def transform_command_window(dataset, states, commands, actual_length):
        targets = mixed_eef20_targets(
            states[:actual_length], commands, num_action_steps=dataset.num_action_steps,
        )
        proprio = states[0:1]
        if dataset._normalizer is not None:
            targets = dataset._normalizer.normalize(targets)
            proprio = dataset._xpl_state_normalizer.normalize(proprio)
        return np.concatenate([proprio, targets], axis=0)

    sample_source = textwrap.dedent(inspect.getsource(original_sample))
    read_anchor = "        sampled_video = []\n"
    transform_anchor = (
        "    transformed = states\n"
        "    if self._normalizer is not None:\n"
        "        transformed = self._normalizer.normalize(transformed)\n"
    )
    if sample_source.count(read_anchor) != 1 or sample_source.count(transform_anchor) != 1:
        raise RuntimeError("native RoboDojo sample binding changed; refusing command target patch")
    sample_source = sample_source.replace("def _build_sample(", "def _xpl_build_command_sample(", 1)
    sample_source = sample_source.replace(
        read_anchor,
        "        commands = _xpl_read_commands(handle, start, start + actual_length)\n" + read_anchor,
        1,
    )
    sample_source = sample_source.replace(
        transform_anchor,
        "    transformed = _xpl_transform_command_window(self, states, commands, actual_length)\n",
        1,
    )
    # The function retains native globals and uses only two adapter callbacks.
    namespace = dict(native.__dict__)
    namespace.update(_xpl_read_commands=read_dual_yam_commands, _xpl_transform_command_window=transform_command_window)
    exec(compile(sample_source, str(Path(__file__).resolve()), "exec"), namespace)
    native.RoboDojoDataset.__init__ = init_command_dataset
    native.RoboDojoDataset._build_sample = namespace["_xpl_build_command_sample"]
    native.RoboDojoDataset._xpl_gripper_target_root = str(root)
    native.ensure_robodojo_stats = ensure_command_stats
    return {"gripper_target_protocol": selected, "patched": True, "dataset_root": str(root), "normalization_stats_path": str(stats_path)}
