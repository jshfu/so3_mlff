"""PhysNet radial basis used by the SO3Former geometry embedding."""

import flax.linen as nn
import jax.numpy as jnp


class PhysNetBasis(nn.Module):
    n_rbf: int
    r_cut: float

    def __call__(self, distances):
        cutoff = jnp.asarray(self.r_cut, dtype=distances.dtype)
        offsets = jnp.linspace(jnp.exp(-cutoff), jnp.asarray(1, dtype=distances.dtype), self.n_rbf)
        coefficient = ((2 / self.n_rbf) * (1 - jnp.exp(-cutoff))) ** (-2)
        return jnp.exp(-abs(coefficient) * (jnp.exp(-distances) - offsets) ** 2)


def physnet(**kwargs):
    return PhysNetBasis(**kwargs)
