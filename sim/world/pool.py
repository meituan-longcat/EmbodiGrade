"""Ray actors with one Env each; local GPU selection or an existing cluster's allocation.

EnvPool runs independent worlds in parallel for batched evaluation, stepped by slot index
synchronously or asynchronously.
"""

import gc
import os
from math import ceil, floor

import ray

from sim.world.env import Env


class EnvPool:
    def __init__(
        self,
        n=1,
        gpus=(2,),
        gpu_fraction=None,
        render=True,
        obs_exclude=("privileged",),
        cache_size=2,
        address=None,
        _worker=False,
    ):
        self._worker = _worker
        if _worker:
            # Avoid CUDA/Vulkan scheduling stalls before Newton creates its context.
            if render:
                os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
            assigned = tuple(str(g) for g in ray.get_gpu_ids())
            if gpus is not None and any(g not in tuple(map(str, gpus)) for g in assigned):
                raise ValueError(f"Ray assigned GPUs {assigned}, outside requested {gpus}")
            self.env = Env(render=render, obs_exclude=obs_exclude)
            self.scenes, self.cache_size = [], cache_size
            return
        if n < 1 or cache_size < 1 or (gpus is not None and not gpus):
            raise ValueError("n, cache_size and GPU count must be positive")
        fraction = gpu_fraction if gpu_fraction is not None else 1 / ceil(n / len(gpus or (0,)))
        if not 0 < fraction <= 1:
            raise ValueError("gpu_fraction must be in (0, 1]")
        if not ray.is_initialized():
            if address or os.environ.get("RAY_ADDRESS"):
                ray.init(address=address)
            else:
                if gpus is None:
                    raise ValueError("local clusters require an explicit GPU list")
                if len(set(gpus)) != len(gpus) or n > floor(1 / fraction) * len(gpus):
                    raise ValueError("actors must fit concurrently on distinct requested GPUs")
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
                ray.init(address="local", num_gpus=len(gpus), include_dashboard=False)
        actor = ray.remote(
            num_cpus=1,
            num_gpus=fraction,
            runtime_env={"env_vars": {"PYTHONPATH": os.environ.get("PYTHONPATH", "")}},
        )(EnvPool)
        self.actors = [
            actor.remote(
                gpus=gpus, render=render, obs_exclude=obs_exclude, cache_size=cache_size, _worker=True
            )
            for _ in range(n)
        ]
        self.pending = [None] * n

    def reset(self, tasks, indices=None, states=None, *, scoring=None):
        """Reset each slot, optionally constructing its scoring object from a task factory."""
        if self._worker:
            task, env = tasks, self.env
            key = task.scene_key()
            if env.task is not None and env.task.scene_key() != key:
                self.scenes.append((env.task.scene_key(), env.task, env.physics, env.renderer))
                env.task = env.physics = env.renderer = None
                env._arm_solvers = ()
            hit = next((i for i, scene in enumerate(self.scenes) if scene[0] == key), None)
            if hit is not None:
                _, env.task, env.physics, env.renderer = self.scenes.pop(hit)
            while len(self.scenes) >= self.cache_size:
                _, _, _, renderer = self.scenes.pop(0)
                if renderer is not None:
                    renderer.close()
                gc.collect()  # evicted Physics is a reference cycle holding device memory (see Env.close)
            return self._call(
                lambda t: env.reset_scene(t, states or (), scoring=scoring(t) if scoring else None), task
            )
        slots = self._slots(tasks, indices)
        self._idle(slots)
        return ray.get(
            [
                self.actors[i].reset.remote(t, states=s, scoring=term)
                for i, t, s, term in zip(
                    slots,
                    tasks,
                    states or [()] * len(tasks),
                    [None] * len(tasks) if scoring is None else scoring,
                    strict=True,
                )
            ]
        )

    def step(self, actions, indices=None, render=True):
        if self._worker:
            return self._call(lambda action: self.env.step(action, render), actions)
        slots = self._slots(actions, indices)
        refs = self.step_async(actions, slots, render)
        try:
            return ray.get(refs)
        finally:
            for i in slots:
                self.pending[i] = None

    def step_async(self, actions, indices=None, render=True):
        slots = self._slots(actions, indices)
        self._idle(slots)
        refs = [self.actors[i].step.remote(a, render=render) for i, a in zip(slots, actions, strict=True)]
        for i, ref in zip(slots, refs, strict=True):
            self.pending[i] = ref
        return refs

    def poll(self, timeout=0.0):
        """Return ready steps. If one raises, the other slots remain available to poll."""
        refs = [ref for ref in self.pending if ref is not None]
        if not refs:
            return []
        ready, _ = ray.wait(refs, num_returns=1, timeout=timeout)
        if not ready:
            return []
        more, _ = ray.wait(refs, num_returns=len(refs), timeout=0)
        results = []
        for ref in more:
            i = self.pending.index(ref)
            try:
                value = ray.get(ref)
            except Exception:
                self.pending[i] = None
                raise
            results.append((i, value))
        for i, _ in results:
            self.pending[i] = None
        return results

    def _call(self, method, value):
        try:
            return method(value)
        except Exception as exc:
            # USD exceptions contain native objects Ray cannot pickle.
            raise RuntimeError(f"{type(exc).__name__}: {exc}") from None

    def _slots(self, values, indices):
        slots = list(range(len(self.actors))) if indices is None else list(indices)
        if len(slots) != len(values) or len(set(slots)) != len(slots):
            raise ValueError("provide one value per unique slot")
        if any(i < 0 or i >= len(self.actors) for i in slots):
            raise IndexError("environment slot outside pool")
        return slots

    def _idle(self, slots):
        if any(self.pending[i] is not None for i in slots):
            raise RuntimeError("slot has an outstanding step; consume it before submitting again")

    def close(self):
        if self._worker:
            self.env.close()
            for _, _, _, renderer in self.scenes:
                if renderer is not None:
                    renderer.close()
            self.scenes.clear()
        else:
            try:
                ray.get([actor.close.remote() for actor in self.actors], timeout=30)
            finally:
                for actor in self.actors:
                    ray.kill(actor)
                self.actors.clear()
