from collections.abc import Callable, Sequence

import flax.linen as nn
import jax

from so3_mlff.nn.mlp.mlp import MLP


class RadialFilter(nn.Module):
    rad_features: Sequence[int]
    activation_fn: Callable = jax.nn.silu

    @nn.compact
    def __call__(self, rbf_ij, training=False):
        mlp_rad = MLP(
            self.rad_features,
            self.activation_fn,
            name="MLP_rad",
            kernel_init=jax.nn.initializers.xavier_uniform(),
        )
        w_rad = mlp_rad(rbf_ij, update_stats=training)
        return w_rad


class SphericalFilter(nn.Module):
    sph_features: Sequence[int]
    activation_fn: Callable = jax.nn.silu

    @nn.compact
    def __call__(self, ev_ij_ctr):
        mlp_sph = MLP(
            self.sph_features,
            self.activation_fn,
            name="MLP_sph",
            activation_on_last=True,
            kernel_init=jax.nn.initializers.xavier_uniform(),
        )
        w_sph = mlp_sph(ev_ij_ctr)
        return w_sph
