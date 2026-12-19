import dataclasses
import functools
import json
import logging
import os
import platform
import time
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
from openpi.training.prefetch import DevicePrefetch
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


def local_validation_target(configured_steps: int, start_step: int) -> tuple[int, bool]:
    """Bound an explicitly local probe without changing its native recipe."""
    requested = os.environ.get("OPENPI_LOCAL_VALIDATION_STOP_AFTER_UPDATES")
    if requested is None:
        return configured_steps, False
    if os.environ.get("OPENPI_LOCAL_VALIDATION") != "1":
        raise ValueError("a bounded stop requires OPENPI_LOCAL_VALIDATION=1")
    updates = int(requested)
    if updates < 1 or start_step < 0 or start_step + updates >= configured_steps:
        raise ValueError("local validation must stop after positive updates before the configured final")
    return start_step + updates, True


def v12_epoch_checkpoint_mode(configured_steps: int, save_interval: int) -> bool:
    """Enable epoch checkpoints for the ten-epoch Dual-YAM training schedule."""
    if os.environ.get("OPENPI_V12_EPOCH_CHECKPOINTS") != "1":
        return False
    if (os.environ.get("OPENPI_V12_TRAIN_CONTRACT") != "dual_yam_sim_v1_2"
            or configured_steps != 24510 or save_interval != 2451
            or os.environ.get("OPENPI_SAVE_FIRST_STEP") == "1"):
        raise ValueError("Dual-YAM epoch checkpoints require 2,451 updates per epoch for ten epochs with first-step saving disabled")
    return True


def v12_epoch_save_due(completed_steps: int, save_interval: int, runtime_target: int,
                       local_validation: bool) -> bool:
    return completed_steps % save_interval == 0 or (local_validation and completed_steps == runtime_target)


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")
    local_validation_target(config.num_train_steps, 0)
    epoch_checkpoint_mode = v12_epoch_checkpoint_mode(config.num_train_steps, config.save_interval)
    resumable_run = os.environ.get("OPENPI_RESUMABLE_RUN") == "1"

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax_cache_dir = epath.Path(os.environ.get("JAX_COMPILATION_CACHE_DIR", "~/.cache/jax")).expanduser()
    jax.config.update("jax_compilation_cache_dir", str(jax_cache_dir))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    output_root = config.checkpoint_dir.parent
    output_root.mkdir(parents=True, exist_ok=True)
    config_path = output_root / "training_config.json"
    resolved_config = json.loads(json.dumps(dataclasses.asdict(config), default=str))
    if config_path.exists():
        allow_base_restart = (
            resumable_run
            and config.resume
            and os.environ.get("OPENPI_ALLOW_NO_CHECKPOINT_RESTART") == "1"
            and not resuming
            and tuple(checkpoint_manager.all_steps()) == ()
        )
        if not resuming and not allow_base_restart:
            raise FileExistsError(f"Existing training config without a restorable checkpoint: {config_path}")
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        for key, value in resolved_config.items():
            if key not in {"resume", "overwrite"} and previous_config.get(key) != value:
                raise ValueError(f"Training recipe changed on resume: {key}")
        if allow_base_restart:
            logging.warning("no_completed_checkpoint: restarting this unchanged run from its official base")
    else:
        config_path.write_text(json.dumps(resolved_config, indent=2) + "\n", encoding="utf-8")
    loss_path = config.checkpoint_dir / "loss.jsonl"
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, None)

    start_step = int(train_state.step)
    runtime_target, local_validation = local_validation_target(config.num_train_steps, start_step)
    if epoch_checkpoint_mode and not local_validation and start_step % config.save_interval:
        raise ValueError("Resume Dual-YAM training from an epoch checkpoint")
    if resumable_run:
        expected_start_step = int(os.environ["OPENPI_EXPECTED_START_STEP"])
        if start_step != expected_start_step:
            raise ValueError(
                f"Orbax train_state.step={start_step} differs from committed checkpoint cursor={expected_start_step}"
            )
    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
        skip_batches=start_step if resumable_run else 0,
    )
    prefetch_buffer = int(
        os.environ.get("OPENPI_DEVICE_PREFETCH_BUFFER", str(max(1, config.num_workers)))
    )
    data_iter = iter(DevicePrefetch(data_loader, buffer_size=max(1, prefetch_buffer)))
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=start_step)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    pbar = tqdm.tqdm(
        range(start_step, runtime_target),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    started_at = time.monotonic()
    window_started_at = started_at
    window_start_step = start_step
    data_wait_seconds = 0.0
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        current_step = step + 1
        if current_step == 1 or current_step % config.log_interval == 0 or current_step == runtime_target:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            observed_at = time.monotonic()
            elapsed = observed_at - started_at
            window_steps = current_step - window_start_step
            window_rate = window_steps / max(observed_at - window_started_at, 1e-6)
            completed_steps = current_step - start_step
            steps_per_second = completed_steps / max(elapsed, 1e-6)
            event = {
                "event": "progress",
                "global_step": current_step,
                "num_train_steps": config.num_train_steps,
                "elapsed_seconds": elapsed,
                "steps_per_second": steps_per_second,
                "samples_per_second": steps_per_second * config.batch_size,
                "window_steps_per_second": window_rate,
                "mean_data_wait_seconds": data_wait_seconds / window_steps,
                "device_memory": {
                    str(device.id): device.memory_stats() for device in jax.local_devices()
                },
                "eta_seconds": (config.num_train_steps - current_step)
                / max(window_rate, 1e-6),
                **{key: float(value) for key, value in reduced_info.items()},
            }
            with loss_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")
            pbar.write(json.dumps(event))
            wandb.log(reduced_info, step=current_step)
            infos = []
            window_started_at = observed_at
            window_start_step = current_step
            data_wait_seconds = 0.0
        legacy_save_due = (
            (resumable_run and (current_step == 1 or current_step % config.save_interval == 0))
            or (not resumable_run and step % config.save_interval == 0 and step > start_step)
            or current_step == runtime_target
        )
        save_due = (v12_epoch_save_due(current_step, config.save_interval, runtime_target, local_validation)
                    if epoch_checkpoint_mode else legacy_save_due)
        if save_due:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            if not epoch_checkpoint_mode and resumable_run and current_step == 1:
                # Make the first restart point complete before the next data
                # fetch can stall or the worker enters a later failure path.
                checkpoint_manager.wait_until_finished()

        if current_step < runtime_target:
            data_started_at = time.monotonic()
            batch = next(data_iter)
            data_wait_seconds += time.monotonic() - data_started_at

    data_iter.close()
    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()
    if local_validation:
        result = {"event": "local_validation_stopped", "global_step": runtime_target,
                  "configured_num_train_steps": config.num_train_steps, "start_step": start_step,
                  "checkpoint_step": runtime_target - 1, "is_final": False}
        (output_root / "local_validation_stop.json").write_text(json.dumps(result) + "\n", encoding="utf-8")
        logging.info(json.dumps(result))
    else:
        logging.info(json.dumps({"event": "complete", "global_step": config.num_train_steps}))


if __name__ == "__main__":
    main(_config.cli())
