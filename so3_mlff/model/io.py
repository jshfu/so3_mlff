"""Reconstruct registered models and read their native Orbax state."""

import json
from pathlib import Path

import jax
import orbax.checkpoint as ocp

from .registry import get_init_function


def create_model(init_function_name, model_args):
    constructor = get_init_function(init_function_name)
    model, _ = constructor(**model_args)
    return model


def create_model_from_config(config):
    return create_model(config["init_function"], config["args"])


def load_model_params(ckpt_dir, ckpt_prefix="ckpt_epoch", ckpt_step=None, use_ema_params=True):
    options = ocp.CheckpointManagerOptions(
        step_prefix=ckpt_prefix, read_only=True, create=False, save_interval_steps=0
    )
    with ocp.CheckpointManager(Path(ckpt_dir).resolve(), options=options) as manager:
        step = manager.latest_step() if ckpt_step is None else ckpt_step
        if step is None or step not in manager.all_steps():
            raise FileNotFoundError(f"No {ckpt_prefix} checkpoint for step {step} in {ckpt_dir}")
        device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
        state = manager.restore(step, args=ocp.args.StandardRestore(fallback_sharding=device))
    return state["ema_params" if use_ema_params else "params"]


def with_cutoff_splines(model, params):
    """Tabulate SO3Former radial filters over the full neighbor cutoff."""
    from .so3former import compute_splines

    tables = compute_splines(params, model)
    if not tables or any(t["rad"][0].domain_end != model.cutoff for t in tables):
        raise ValueError("Radial spline domain does not match model cutoff")
    print(f"Radial spline domain: 0–{model.cutoff} Å ({len(tables)} layers)", flush=True)
    return model.clone(model=model.model.clone(splines=tables))


def load_model(
    model_dir,
    ckpt_prefix="ckpt_epoch",
    ckpt_step=None,
    use_ema_params=True,
    *,
    use_splines=False,
    return_hyperparams=False,
):
    """Return a Flax model and its unmodified variables, including the params collection."""
    root = Path(model_dir)
    config = json.loads((root / "hyperparameters.json").read_text())
    model = create_model_from_config(config)
    params = load_model_params(root / "checkpoints", ckpt_prefix, ckpt_step, use_ema_params)
    if use_splines and config["init_function"] == "init_so3former":
        model = model.clone(model=model.model.with_splines(params))
    if return_hyperparams:
        return model, params, config
    return model, params
