"""Short-range cutoff envelopes."""

import jax.numpy as jnp


def phys(distances, r_cut):
    x = distances / r_cut
    return jnp.where(x < 1, 1 - 6 * x**5 + 15 * x**4 - 10 * x**3, 0)


def cosine(distances, r_cut):
    return jnp.where(
        distances < r_cut,
        0.5 * (jnp.cos(jnp.pi * distances / r_cut) + 1),
        0.0,
    )
