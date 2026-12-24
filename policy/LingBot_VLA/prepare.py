"""Build the RGB-v4b LeRobot aliases and training-only LingBot normalization."""

from policy.common.native_view import main
from policy.common.prepare_data import write_json


class LingBot:
    model = "LingBot_VLA"
    subdirectory = ""
    aliases = {"observation.state": "observations.state.qpos", "action": "action.qpos"}

    def __init__(self):
        from lingbotvla.utils.normalize import RunningStats

        self.stats = {name: RunningStats() for name in self.aliases}
        self.batches = {name: [] for name in self.aliases}

    def convert(self, table, per_episode):
        import numpy as np

        for name, key in self.aliases.items():
            table = table.append_column(name, table[key])
            per_episode[name] = per_episode[key]
            if self.robot_type == "arx_x5":
                self.batches[name].append(np.asarray(table[key].to_pylist(), dtype=np.float64))
            else:
                self.stats[name].update(np.asarray(table[key].to_pylist(), dtype=np.float32))
        return table

    def finish(self, output, meta, info, frames):
        groups = {"arm": [*range(6), *range(7, 13)], "effector": [6, 13]}
        normalization = {}
        for name, key in self.aliases.items():
            info["features"][name] = info["features"][key]
            if self.robot_type == "arx_x5":
                import numpy as np

                # The real TRAIN export uses one batch for its histogram bounds.
                batch = np.asfortranarray(np.concatenate(self.batches.pop(name)))
                self.stats[name].update(batch)
            if self.stats[name]._count != frames:
                raise ValueError(f"Missing normalization frames for {name}")
            values = self.stats[name].get_statistics()
            fields = {key: getattr(values, key) for key in ("mean", "std", "q01", "q99")}
            if self.robot_type == "arx_x5":
                fields.update(q02=values.q02, q98=values.q98, min=batch.min(0), max=batch.max(0))
            for part, indices in groups.items():
                normalization[f"{name}.{part}.position"] = {
                    field: vector[indices].tolist() for field, vector in fields.items()
                }
        write_json(output / "train_norm_stats.json", {"norm_stats": normalization, "count": frames})


if __name__ == "__main__":
    main(LingBot)
