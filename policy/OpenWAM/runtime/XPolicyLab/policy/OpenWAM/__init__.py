from .deploy import eval_one_episode, eval_one_episode_batch

__all__ = ["Model", "eval_one_episode", "eval_one_episode_batch"]


def __getattr__(name):
    if name == "Model":
        from .model import Model

        return Model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
