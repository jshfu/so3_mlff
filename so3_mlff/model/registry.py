"""SO3Former energy scaling, elemental shifts, and serializable construction."""

from functools import wraps
from inspect import signature

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class WrappedModel(nn.Module):
    model: nn.Module
    cutoff: float
    energy_shifts: jax.Array | None = None
    energy_scale: float = 1.0

    @nn.compact
    def __call__(self, inputs, *args, **kwargs):
        outputs = dict(self.model(inputs, *args, **kwargs))
        energy = outputs["energy"] * self.energy_scale
        if self.energy_shifts is not None:
            atom_shifts = jnp.take(self.energy_shifts, inputs["atomic_numbers"])
            energy += jax.ops.segment_sum(
                atom_shifts,
                inputs["batch_segments"],
                num_segments=inputs["graph_mask"].shape[0],
            )
        outputs["energy"] = energy
        return outputs


_constructors = {}


def register_model(build_model):
    """Register a constructor by the name stored in hyperparameters.json."""
    parameters = signature(build_model)

    @wraps(build_model)
    def initialize(*, energy_shifts=None, energy_scale=1.0, **kwargs):
        bound = parameters.bind(**kwargs)
        bound.apply_defaults()
        args = dict(bound.arguments)
        shifts = None
        if energy_shifts is not None:
            shifts = np.zeros((119,), dtype=np.float32)
            for number, energy in energy_shifts.items():
                shifts[int(number)] = energy
            shifts = jnp.asarray(shifts)
        model = WrappedModel(
            model=build_model(**args),
            cutoff=float(args["cutoff"]),
            energy_shifts=shifts,
            energy_scale=float(energy_scale),
        )
        config = {
            "init_function": build_model.__name__,
            "args": {
                **args,
                "energy_shifts": energy_shifts,
                "energy_scale": energy_scale,
            },
        }
        return model, config

    _constructors[build_model.__name__] = initialize
    return initialize


def get_init_function(name):
    if name not in _constructors:
        raise ValueError(
            f"Unknown model {name!r}. Registered constructors: {sorted(_constructors)}"
        )
    return _constructors[name]
