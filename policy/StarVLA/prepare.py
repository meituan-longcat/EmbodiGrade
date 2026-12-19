"""Build a compact StarVLA joint dataset for the registered data mix."""

from policy.common.native_view import main
from policy.common.prepare_data import CAMERAS, write_json


class StarVLA:
    model = "StarVLA"
    real_subdirectory = "arx_x5_v1_4_real_train_direct"
    subdirectory = "dual_yam_v1_2_promptfix_train_direct"

    def convert(self, table, per_episode):
        return table

    def finish(self, output, meta, info, frames):
        parts = {
            "left_joints": (0, 6),
            "left_gripper": (6, 7),
            "right_joints": (7, 13),
            "right_gripper": (13, 14),
        }
        modality = {}
        for name, key in (("state", "observations.state.qpos"), ("action", "action.qpos")):
            modality[name] = {
                part: {"original_key": key, "start": start, "end": end}
                for part, (start, end) in parts.items()
            }
        modality["video"] = {key.split(".")[-1]: {"original_key": key} for key in CAMERAS}
        modality["annotation"] = {"human.action.task_description": {"original_key": "task_index"}}
        write_json(meta / "modality.json", modality)


if __name__ == "__main__":
    main(StarVLA)
