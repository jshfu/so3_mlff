"""SO3LR molecular observables on all directed intramolecular pairs."""

import flax.linen as nn
import jax
import jax.numpy as jnp
from ase.units import Bohr, Hartree, alpha
from jax.ops import segment_sum

from so3_mlff.utils.mask import safe_scale

# Free-atom reference values in atomic units, indexed by Z - 1 (H through Ar).
POLARIZABILITY = (
    4.5,
    1.38,
    164.2,
    38.0,
    21.0,
    12.0,
    7.4,
    5.4,
    3.8,
    2.67,
    162.7,
    71.0,
    60.0,
    37.0,
    25.0,
    19.6,
    15.0,
    11.1,
)
C6 = (
    6.5,
    1.46,
    1387.0,
    214.0,
    99.5,
    46.6,
    24.2,
    15.6,
    9.52,
    6.38,
    1556.0,
    627.0,
    528.0,
    305.0,
    185.0,
    134.0,
    94.6,
    64.3,
)


class Hirshfeld(nn.Module):
    width: int

    @nn.compact
    def __call__(self, inputs):
        x, z = inputs["x"], inputs["atomic_numbers"]
        width = x.shape[-1] // 2
        shift = nn.Embed(100, 1)(z).squeeze(-1)
        query = nn.Embed(100, width)(z)
        y = nn.Dense(self.width // 2, name="hirshfeld_ratios_dense_regression")(x)
        key = nn.Dense(width, name="hirshfeld_ratios_dense_final")(y)
        ratio = jnp.abs(shift + (query * key / jnp.sqrt(width)).sum(axis=-1))
        return safe_scale(ratio, inputs["node_mask"])


class PartialCharges(nn.Module):
    width: int

    @nn.compact
    def __call__(self, inputs):
        shift = nn.Embed(100, 1)(inputs["atomic_numbers"]).squeeze(-1)
        y = nn.Dense(self.width, name="charge_dense_regression_vec")(inputs["x"])
        q = nn.Dense(1, name="charge_dense_final_vec")(y).squeeze(-1)
        q = safe_scale(q + shift, inputs["node_mask"])
        ids = inputs["batch_segments"]
        n = len(inputs["graph_mask"])
        total = segment_sum(q, ids, num_segments=n)
        count = segment_sum(inputs["node_mask"].astype(q.dtype), ids, num_segments=n)
        correction = (1 / jnp.maximum(count, 1)) * (inputs["total_charge"] - total)
        return q + correction[ids]


def pairs(inputs):
    i, j = inputs["idx_i_lr"], inputs["idx_j_lr"]
    dx = inputs["positions"][j] - inputs["positions"][i]
    if "cell_offset_lr" in inputs:
        dx += inputs["cell_offset_lr"] @ inputs["cell"]
    r2 = jnp.sum(dx**2, axis=-1)
    valid = inputs["edge_mask_lr"] & inputs["node_mask"][i] & inputs["node_mask"][j] & (r2 > 0)
    return i, j, jnp.sqrt(jnp.where(valid, r2, 1.0)), valid


class Electrostatics(nn.Module):
    width: int

    @nn.compact
    def __call__(self, inputs):
        q = PartialCharges(self.width, name="partial_charges")(inputs)
        i, j, r, valid = pairs(inputs)
        energy = 0.5 * 14.399645351950548 * q[i] * q[j] * jax.lax.erf(r / 4.0) / r
        return q, segment_sum(jnp.where(valid, energy, 0), i, num_segments=len(q))


def dispersion(inputs):
    """Damped quantum Drude oscillator interaction, with radii in bohr."""
    i, j, r, valid = pairs(inputs)
    z = jnp.maximum(inputs["atomic_numbers"], 1) - 1
    v = jnp.where(inputs["node_mask"], jnp.maximum(inputs["a0_ratios"], 1e-12), 1.0)
    polar = jnp.take(jnp.asarray(POLARIZABILITY), z) * v
    coef = jnp.take(jnp.asarray(C6), z) * v**2
    a = (polar[i] + polar[j]) / 2
    denom = polar[i] ** 2 * coef[j] + polar[j] ** 2 * coef[i]
    c6 = 2 * coef[i] * coef[j] * polar[j] * polar[i] / jnp.maximum(denom, 1e-12)
    radius = alpha ** jnp.asarray(-4 / 21, r.dtype) * a ** (1 / 7)
    sigma = -0.00078893 * radius**3 + 0.04125273 * radius**2 + 0.24428889 * radius - 0.00433008
    gamma = 0.5 / jnp.maximum(sigma**2, 1e-24)
    damping = 1.2 * 2 * 2.54 * a ** (1 / 7)
    distance = r / Bohr
    c8 = 5 / gamma * c6
    c10 = 245 / 8 / gamma**2 * c6
    energy = -sum(c / (distance**n + damping**n) for n, c in ((6, c6), (8, c8), (10, c10)))
    return segment_sum(jnp.where(valid, 0.5 * energy * Hartree, 0), i, num_segments=len(z))
