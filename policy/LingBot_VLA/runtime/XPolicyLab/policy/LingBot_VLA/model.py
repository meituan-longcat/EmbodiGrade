"""Lazy backend selection; the existing adapter remains the default."""
from importlib import import_module

from XPolicyLab.model_template import ModelTemplate


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        backend = model_cfg.get("native_backend")
        if backend is None or backend == "legacy_20261023":
            module = import_module(".model_legacy_20261023", __package__)
        elif backend == "robotwin_20261029":
            module = import_module(".native_robotwin20261029", __package__)
        else:
            raise ValueError(f"Unsupported explicit LingBot backend: {backend!r}")
        self._impl = module.Model(model_cfg)

    def __getattr__(self, name):
        return getattr(self._impl, name)

    def update_obs(self, obs):
        return self._impl.update_obs(obs)

    def update_obs_batch(self, obs_list):
        return self._impl.update_obs_batch(obs_list)

    def get_action(self, **kwargs):
        return self._impl.get_action(**kwargs)

    def get_action_batch(self, env_idx_list=None, **kwargs):
        return self._impl.get_action_batch(env_idx_list=env_idx_list, **kwargs)

    def reset(self, *args, **kwargs):
        return self._impl.reset(*args, **kwargs)

    def prepare_case(self, case_meta=None):
        return self._impl.prepare_case(case_meta)

    def on_trial_end(self, result=None):
        return self._impl.on_trial_end(result)


def __getattr__(name):
    # Preserve imports of legacy utility symbols, but do not eagerly import
    # the old lerobot.common model when selecting the new native checkpoint.
    return getattr(import_module(".model_legacy_20261023", __package__), name)
