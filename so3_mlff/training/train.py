"""Single-device AdamW with sample-based scheduling and native Orbax saves."""

import hashlib
import json
from contextlib import ExitStack
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from ase import Atoms

from so3_mlff.predict import energy_forces, graph


def initialize_parameters(model, seed):
    """Initialize eagerly on a small isolated graph to preserve seeded weight rounding."""
    water = Atoms("HHO", positions=[[0, 0, 0], [0, 0, 0.8], [0, 0.8, 0]])
    example = graph(water, model.cutoff)
    example["positions"] = jnp.asarray(water.positions, jnp.float32)
    example["edge_mask"] = example["idx_i"] != example["idx_j"]
    # All directed pairs in this molecule lie inside the short-range cutoff.
    backbone = getattr(model, "model", None)
    if getattr(backbone, "use_les", False) or getattr(backbone, "so3lr", False):
        for key in ("idx_i", "idx_j", "edge_mask"):
            example[key + "_lr"] = example[key]
    return model.init(jax.random.PRNGKey(seed), example)


def training_schedule(recipe, size):
    """Use completed samples so a resumed step gets exactly the same stage."""
    if recipe.get("constant_rate"):
        return lambda seen: (recipe["learning_rate"], recipe["energy_weight"])
    if "decay_rate" in recipe:
        rate = optax.exponential_decay(
            recipe["learning_rate"], 500_000, recipe["decay_rate"]
        )
        return lambda step: (rate(step), 0.0)
    cosine = optax.cosine_decay_schedule(
        recipe["learning_rate"], recipe["epochs"] * size, alpha=recipe["min_lr_factor"]
    )
    if recipe.get("warmup_epochs"):
        cosine = optax.warmup_cosine_decay_schedule(
            init_value=0.2 * recipe["learning_rate"],
            peak_value=recipe["learning_rate"],
            warmup_steps=int(recipe["warmup_epochs"] * size),
            decay_steps=recipe["epochs"] * size,
            end_value=recipe["learning_rate"] * recipe["min_lr_factor"],
        )
    stage = recipe["stage_two"]

    def schedule(seen):
        rate = cosine(seen)
        weight = recipe["energy_weight"]
        if stage:
            active = seen >= stage["start_epoch"] * size
            weight = jnp.where(active, stage["energy_weight"], weight)
            if "constant_learning_rate" in stage:
                rate = jnp.where(active, stage["constant_learning_rate"], rate)
        return rate, weight

    return schedule


def make_optimizer(recipe):
    """Apply the sample-based learning rate separately, after clipping and AdamW."""
    return optax.chain(
        optax.clip_by_global_norm(recipe["clip_norm"]),
        optax.adamw(1.0, weight_decay=recipe["weight_decay"]),
    )


def transfer_loss(outputs, forces, batch, recipe):
    """Pool per-structure MSEs, omitting missing targets and padding."""
    mask = batch["graph_mask"]

    def node_mse(prediction, label):
        finite = jnp.isfinite(label)
        valid = batch["node_mask"] & finite.reshape(len(label), -1).all(axis=1)
        delta = jnp.where(finite, prediction - label, 0)
        error = jnp.mean(delta.reshape(len(label), -1) ** 2, axis=1)

        def pool(x):
            return jax.ops.segment_sum(
                x, batch["batch_segments"], num_segments=len(mask)
            )

        counts = pool(valid.astype(error.dtype))
        means = pool(jnp.where(valid, error, 0)) / jnp.maximum(counts, 1)
        selected = mask & (counts > 0)
        return jnp.where(selected, means, 0).sum() / jnp.maximum(selected.sum(), 1)

    target = batch["dipole_vec"]
    valid = mask[:, None] & jnp.isfinite(target)
    delta = jnp.where(valid, outputs["dipole_vec"] - target, 0) / jnp.maximum(
        batch["num_nodes"][:, None], 1
    )
    return (
        recipe["force_weight"] * node_mse(forces, batch["forces"])
        + recipe["dipole_weight"] * (delta**2).sum() / jnp.maximum(valid.sum(), 1)
        + recipe["hirshfeld_weight"]
        * node_mse(outputs["a0_ratios"], batch["a0_ratios"])
    )


def training_step(model, optimizer, schedule, scales, recipe):
    def loss(params, batch, energy_weight):
        if "dipole_weight" in recipe:
            outputs, forces = energy_forces(
                model, params, batch, training=True, auxiliary=True
            )
            return transfer_loss(outputs, forces, batch, recipe)
        energy, forces = energy_forces(model, params, batch, training=True)
        per_atom = (energy - batch["energy"]) / jnp.maximum(batch["num_nodes"], 1)
        energy_loss = (
            jnp.abs(per_atom).sum() / batch["graph_mask"].sum() / scales.energy_per_atom
        )
        # Mean Euclidean error per atom, not componentwise force MAE.
        squared = jnp.sum(
            ((forces - batch["forces"]) / scales.force_scale) ** 2, axis=-1
        )
        valid = batch["node_mask"] & (squared != 0)
        norms = jnp.sqrt(jnp.where(valid, squared, 1.0))
        force_loss = jnp.where(valid, norms, 0.0).sum() / batch["node_mask"].sum()
        return energy_weight * energy_loss + recipe["force_weight"] * force_loss

    @jax.jit
    def update(params, ema, opt_state, seen, batch):
        rate, weight = schedule(
            opt_state[1][0].count if "decay_rate" in recipe else seen
        )
        value, grads = jax.value_and_grad(loss)(params, batch, weight)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(
            params, optax.tree_utils.tree_scale(rate, updates)
        )
        decay = jnp.float32(recipe["ema_decay"])
        ema = jax.tree.map(
            lambda old, new: old + (1 - decay) * (new - old), ema, params
        )
        return params, ema, opt_state, value, jnp.isfinite(optax.global_norm(grads))

    return update


def train_model(
    model,
    config,
    loaders,
    output,
    recipe,
    *,
    scales,
    dataset_metadata,
    progress=None,
    log_metrics=None,
    checkpoint_requested=None,
    on_checkpoint=None,
    max_steps=None,
    stop_after_epochs=None,
):
    """Resume deterministically at the next graph in the epoch permutation.

    Optional callbacks report progress and save recovery checkpoints.
    """
    output.mkdir(exist_ok=True, parents=True)
    if (output / "checkpoints").exists() and not (output / "training.json").exists():
        raise ValueError(
            "Choose a new training directory; this one contains an external checkpoint"
        )
    settings = {"recipe": recipe, "dataset": dataset_metadata}
    for filename, values in [
        ("hyperparameters.json", config),
        ("training.json", settings),
    ]:
        path = output / filename
        if path.exists() and json.loads(path.read_text()) != values:
            raise ValueError(f"Cannot resume with different settings: {path}")
        path.write_text(json.dumps(values, indent=2) + "\n")
    train = loaders["train"]
    size = len(train)
    total = recipe["epochs"] * size
    limits = train.graph_limits
    optimizer = make_optimizer(recipe)
    schedule = training_schedule(recipe, size)
    update = training_step(model, optimizer, schedule, scales, recipe)
    params = initialize_parameters(model, recipe["seed"])
    code = int(
        hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:7],
        16,
    )
    state = {
        "params": params,
        "ema_params": params,
        "opt_state": optimizer.init(params),
        "step": 0,
        "epoch": 0,
        "samples_processed": 0,
        "data_samples_seen_in_epoch": 0,
        "data_epoch_size": size,
        "data_batch_size": recipe["batch_size"],
        "data_graph_limits": limits,
        "data_shuffle_seed_offset": 0,
        "training_config_code": code,
        "ema_decay": recipe["ema_decay"],
        "ema_warmup_steps": 0,
        "num_averaged": 0,
        "lr_rop_state": None,
    }
    evaluate = jax.jit(lambda p, b: energy_forces(model, p, b)[1])

    with ExitStack() as stack:

        def manager(folder, prefix):
            options = ocp.CheckpointManagerOptions(step_prefix=prefix, max_to_keep=1)
            return stack.enter_context(
                ocp.CheckpointManager((output / folder).resolve(), options=options)
            )

        epochs = manager("checkpoints", "ckpt_epoch")
        recovery = manager("recovery", "ckpt")
        for saved in (epochs, recovery):
            if saved.latest_step() is not None:
                candidate = saved.restore(
                    saved.latest_step(), args=ocp.args.StandardRestore(state)
                )
                if candidate["step"] > state["step"]:
                    state = candidate
        if progress:
            progress(state["samples_processed"], total)
        last_report = last_save = monotonic()
        # A short replay must retain the full recipe's learning-rate schedule.
        end_epoch = recipe["epochs"] if stop_after_epochs is None else stop_after_epochs
        if not 1 <= end_epoch <= recipe["epochs"]:
            raise ValueError("stop_after_epochs must be within the training schedule")
        for epoch in range(state["epoch"], end_epoch):
            if max_steps is not None and state["step"] >= max_steps:
                return
            for batch in train.start_epoch(
                epoch, skip_samples=state["data_samples_seen_in_epoch"]
            ):
                num_samples = int(batch["graph_mask"].sum())
                p, ema, opt, loss, finite = update(
                    state["params"],
                    state["ema_params"],
                    state["opt_state"],
                    state["samples_processed"],
                    batch,
                )
                if not finite or not np.isfinite(float(loss)):
                    raise FloatingPointError(
                        f"Nonfinite loss or gradient at step {state['step']}"
                    )
                state.update(
                    params=p,
                    ema_params=ema,
                    opt_state=opt,
                    step=state["step"] + 1,
                    data_samples_seen_in_epoch=state["data_samples_seen_in_epoch"]
                    + num_samples,
                    samples_processed=state["samples_processed"] + num_samples,
                )
                now = monotonic()
                if log_metrics and (state["step"] == 1 or state["step"] % 100 == 0):
                    seen = state["samples_processed"] - num_samples
                    rate, _ = schedule(state["step"] - 1 if "decay_rate" in recipe else seen)
                    log_metrics({
                        "epoch": epoch,
                        "samples_processed": state["samples_processed"],
                        "train/loss": float(loss),
                        "train/learning_rate": float(rate),
                    }, step=state["step"], commit=state["data_samples_seen_in_epoch"] < size)
                if now - last_report >= 60 or state["step"] == 1:
                    print(f"Step {state['step']}: loss {float(loss):.6g}", flush=True)
                    if progress:
                        progress(state["samples_processed"], total)
                    last_report = now
                requested = checkpoint_requested and checkpoint_requested()
                stop = (
                    max_steps
                    and state["step"] >= max_steps
                    and state["data_samples_seen_in_epoch"] < size
                )
                if requested or stop or now - last_save >= 900:
                    recovery.save(state["step"], args=ocp.args.StandardSave(state))
                    recovery.wait_until_finished()
                    if on_checkpoint:
                        on_checkpoint(
                            output, epoch, state["step"], epoch_boundary=False
                        )
                    if requested or stop:
                        return
                    last_save = now

            # Use EMA weights for the monitoring split.
            error = count = 0
            for batch in loaders["valid"].start_epoch(None):
                pred = np.asarray(evaluate(state["ema_params"], batch))
                delta = (pred - batch["forces"])[batch["node_mask"]]
                error += np.abs(delta).sum()
                count += delta.size
            print(
                f"Epoch {epoch + 1}, monitor force MAE {1000 * error / count:.4f} meV/Å",
                flush=True,
            )
            state.update(epoch=epoch + 1, data_samples_seen_in_epoch=0)
            epochs.save(epoch, args=ocp.args.StandardSave(state))
            epochs.wait_until_finished()
            if log_metrics:
                log_metrics({
                    "epoch": epoch,
                    "samples_processed": state["samples_processed"],
                    "val/force_mae": float(error / count),
                }, step=state["step"], commit=True)
            if progress:
                progress(state["samples_processed"], total)
            if on_checkpoint:
                on_checkpoint(output, epoch + 1, state["step"], epoch_boundary=True)
            if max_steps and state["step"] >= max_steps:
                return
