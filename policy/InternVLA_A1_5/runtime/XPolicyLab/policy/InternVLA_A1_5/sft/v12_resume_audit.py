"""Opt-in evidence for native same-run resume; never changes trainer state.

The original native loader restores model/optimizer/scheduler and rank RNGs.
This observer checks that loaded state and records the next two real updates
while the same formal process continues. It does not create an extra checkpoint
or restart the scheduler. DataLoader worker augmentation RNG is not checkpointed
by the native trainer; no bitwise uninterrupted-trajectory claim is made.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _publish(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def optimizer_witnesses(optimizer, checkpoint):
    """Compare tiny exact samples of already-loaded native state, without hashes."""
    from safetensors import safe_open

    state = optimizer.state_dict()["state"]
    if not state:
        raise ValueError("native resume optimizer state is empty")
    witnesses = []
    with safe_open(str(Path(checkpoint) / "training_state/optimizer_state.safetensors"),
                   framework="pt", device="cpu") as saved:
        for key, tensors in list(state.items())[:3]:
            for name in ("step", "exp_avg", "exp_avg_sq"):
                actual = tensors.get(name)
                field = f"state/{key}/{name}"
                if actual is None or field not in saved.keys():
                    raise ValueError(f"native optimizer witness missing: {field}")
                shape = saved.get_slice(field).get_shape()
                recorded = (saved.get_tensor(field).item() if not shape else
                            saved.get_slice(field)[tuple(0 for _ in shape)].item())
                observed = actual.detach().reshape(-1)[0].item()
                if not math.isfinite(observed) or observed != recorded:
                    raise ValueError(f"native optimizer restore witness differs: {field}")
                witnesses.append({"field": field, "value": observed})
    return witnesses


class ResumeAudit:
    def __init__(self, directory, cfg, accelerator, step, optimizer, scheduler):
        import torch
        from safetensors.torch import load_file
        from lerobot.utils.random_utils import serialize_rng_state

        self.directory = Path(directory).resolve(strict=True)
        request = read_json(self.directory / "request.json")
        self.request = request
        self.rank = accelerator.process_index
        self.step = step
        if (request.get("schema") != "internvla_native_resume_audit_v1"
                or not cfg.resume or step != request["resume_step"]
                or Path(cfg.checkpoint_path).resolve() != Path(request["checkpoint"]).resolve()
                or Path(cfg.output_dir).resolve() != Path(request["output"]).resolve()
                or cfg.steps != request["total_steps"]
                or accelerator.num_processes != request["world_size"]
                or cfg.batch_size != request["micro_batch"]
                or accelerator.gradient_accumulation_steps != request["gradient_accumulation"]):
            raise ValueError("explicit native resume audit identity/recipe mismatch")
        if not 0 <= self.rank < request["world_size"]:
            raise ValueError("native resume audit rank out of range")
        self.path = self.directory / f"rank_{self.rank:02d}.json"
        if self.path.exists():
            raise FileExistsError("resume audit rank receipt already exists; explicit new attempt required")
        checkpoint = Path(cfg.checkpoint_path)
        saved_scheduler = read_json(checkpoint / "training_state/scheduler_state.json")
        actual_scheduler = scheduler.state_dict()
        for key in ("last_epoch", "_step_count", "_last_lr"):
            if actual_scheduler.get(key) != saved_scheduler.get(key):
                raise ValueError(f"native scheduler restore differs: {key}")
        if actual_scheduler["last_epoch"] != step:
            raise ValueError("native scheduler did not resume the saved optimizer step")
        witnesses = optimizer_witnesses(optimizer, checkpoint)
        saved_rng = load_file(str(checkpoint / "training_state" /
                                  f"rng_state_rank_{self.rank}.safetensors"))
        current_rng = serialize_rng_state()
        if set(saved_rng) != set(current_rng) or any(
                not torch.equal(saved_rng[key].cpu(), current_rng[key].detach().cpu())
                for key in saved_rng):
            raise ValueError("native per-rank RNG restore differs from saved state")
        self.record = {
            "schema": request["schema"], "status": "运行中", "rank": self.rank,
            "pid": os.getpid(), "checkpoint": str(checkpoint), "resumed_step": step,
            "total_steps": cfg.steps, "world_size": accelerator.num_processes,
            "micro_batch": cfg.batch_size,
            "gradient_accumulation": accelerator.gradient_accumulation_steps,
            "optimizer_witnesses": witnesses, "scheduler_restored": True,
            "scheduler_last_epoch": actual_scheduler["last_epoch"],
            "rank_rng_exactly_restored": True, "rank_rng_keys": sorted(saved_rng),
            "cursor": None, "actual_updates": [], "observed_unix": time.time(),
            "scope": "native full-state restore plus first two actual optimizer updates; not training completion",
            "not_proven": "DataLoader worker augmentation RNG continuity and bitwise uninterrupted trajectory",
        }
        _publish(self.path, self.record)

    def cursor(self, epoch, microstep, samples):
        expected_epoch, group = divmod(self.step, self.request["updates_per_epoch"])
        if (epoch, microstep, samples) != (expected_epoch, group * self.request["gradient_accumulation"],
                                          self.request["samples_per_epoch"] * expected_epoch):
            raise ValueError("native strict sampler resume cursor differs")
        # This repair deliberately selects a complete epoch boundary.
        if group:
            raise ValueError("this recovery only accepts an existing complete-epoch checkpoint")
        self.record["cursor"] = {"epoch_zero_based": epoch, "microstep": microstep,
                                 "samples": samples}
        _publish(self.path, self.record)

    def after_update(self, step, scheduler, loss):
        if len(self.record["actual_updates"]) == 2:
            return
        expected = self.step + len(self.record["actual_updates"]) + 1
        if (step != expected or scheduler.state_dict()["last_epoch"] != step
                or self.record["cursor"] is None or not math.isfinite(float(loss))):
            raise ValueError("native resume did not perform the next finite optimizer update")
        self.record["actual_updates"].append({"step": step, "scheduler_last_epoch": step,
                                               "finite_loss": float(loss)})
        if len(self.record["actual_updates"]) == 2:
            self.record["status"] = "已通过"
        self.record["observed_unix"] = time.time()
        _publish(self.path, self.record)

