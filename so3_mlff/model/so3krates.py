"""Neutral SO3krates: scalar and spherical attention with feature exchange."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax.ops import segment_sum

from so3_mlff.model.registry import register_model
from so3_mlff.model.so3former import SO3former
from so3_mlff.nn.embed.embed import AtomTypeEmbed, GeometryEmbed
from so3_mlff.nn.mlp.mlp import MLP
from so3_mlff.nn.observable.observable import Energy


class SphericalGeometry(GeometryEmbed):
    avg_num_neighbors: float

    def __call__(self, inputs):
        geometry = super().__call__(inputs)
        harmonics = jnp.concatenate(geometry["ylm_ij"], axis=-1)
        weights = geometry["cut"] * inputs["edge_mask"]
        ev = segment_sum(
            harmonics * weights[:, None], inputs["idx_i"], len(inputs["atomic_numbers"])
        )
        return dict(geometry, ylm_ij=harmonics, ev=ev / self.avg_num_neighbors)


def invariants(ev, degrees):
    """The scalar Clebsch–Gordan contraction is diagonal within each degree."""
    sizes = [2 * l + 1 for l in degrees]
    blocks = jnp.split(ev, np.cumsum(sizes)[:-1], axis=-1)
    return jnp.stack(
        [
            jnp.sum(block**2 / jnp.sqrt(size), axis=-1)
            for block, size in zip(blocks, sizes, strict=True)
        ],
        axis=-1,
    )


def expand(weights, degrees):
    sizes = np.array([2 * l + 1 for l in degrees])
    return jnp.repeat(weights, sizes, axis=-1, total_repeat_length=int(sizes.sum()))


class AttentionBlock(nn.Module):
    degrees: tuple
    heads: int
    neighbors: float

    @nn.compact
    def __call__(self, x, ev, i, j, radial, harmonics, envelope):
        n, width = x.shape
        angular = invariants(ev[j] - ev[i], self.degrees)
        init = jax.nn.initializers.lecun_normal(batch_axis=(0,))

        def filter_mlp(name, inputs, hidden):
            y = nn.Dense(hidden, name=name + "_layer_1")(inputs)
            return nn.Dense(width, name=name + "_layer_2")(nn.silu(y))

        def attention(index, heads):
            filters = filter_mlp(f"radial_filter{index}", radial, width)
            filters += filter_mlp(f"spherical_filter{index}", angular, width // 4)
            shape = (heads, width // heads, width // heads)
            features = x.reshape(n, heads, -1)
            query = self.param(f"Wq{index}", init, shape)
            key = self.param(f"Wk{index}", init, shape)
            q = jnp.einsum("hij,nhj->nhi", query, features)[i]
            k = jnp.einsum("hij,nhj->nhi", key, features)[j]
            scores = (q * filters.reshape(q.shape) * k).sum(-1) / self.neighbors
            return scores * envelope[:, None]

        scalar = attention(1, self.heads)
        spherical = attention(2, len(self.degrees))
        dim = width // self.heads
        value = self.param("Wv1", init, (self.heads, dim, dim))
        v = jnp.einsum("hij,nhj->nhi", value, x.reshape(n, self.heads, dim))[j]
        return (
            segment_sum(scalar[..., None] * v, i, n).reshape(x.shape),
            segment_sum(expand(spherical, self.degrees) * harmonics, i, n),
        )


class ExchangeBlock(nn.Module):
    degrees: tuple

    @nn.compact
    def __call__(self, x, ev):
        features = jnp.concatenate((x, invariants(ev, self.degrees)), axis=-1)
        update = MLP([features.shape[-1]])(features)
        scalar, gates = jnp.split(update, [x.shape[-1]], axis=-1)
        return scalar, expand(gates, self.degrees) * ev


class SO3kratesLayer(nn.Module):
    degrees: tuple
    heads: int
    neighbors: float
    normalization: tuple
    residual: tuple

    @nn.compact
    def __call__(self, x, ev, idx_i, idx_j, rbf_ij, ylm_ij, cut, edge_mask, **kwargs):
        dx, de = AttentionBlock(self.degrees, self.heads, self.neighbors, name="attention_block")(
            x, ev, idx_i, idx_j, rbf_ij, ylm_ij, cut * edge_mask
        )
        x, ev = x + dx, ev + de
        if self.normalization[0]:
            x = nn.LayerNorm(name="layer_normalization_1")(x)
        for index in (1, 2):
            if self.residual[index - 1]:
                y = nn.Dense(x.shape[-1], name=f"res_mlp_{index}_layer_1")(nn.silu(x))
                x += nn.Dense(x.shape[-1], name=f"res_mlp_{index}_layer_2")(nn.silu(y))
            if index == 1:
                dx, de = ExchangeBlock(self.degrees, name="exchange_block")(x, ev)
                x, ev = x + dx, ev + de
        if self.normalization[1]:
            x = nn.LayerNorm(name="layer_normalization_2")(x)
        return {"x": x, "ev": ev}


@register_model
def init_so3krates(
    *,
    num_layers=3,
    num_features=132,
    num_heads=4,
    num_features_head=33,
    radial_basis_fn="physnet",
    num_radial_basis_fn=32,
    cutoff_fn="phys",
    cutoff=5.0,
    degrees=(1, 2, 3),
    residual_mlp_1=True,
    residual_mlp_2=False,
    layer_normalization_1=True,
    layer_normalization_2=True,
    avg_num_neighbors=18.0,
    output_is_zero_at_init=False,
    energy_regression_dim=132,
    energy_activation_fn="silu",
    energy_learn_atomic_type_scales=True,
    energy_learn_atomic_type_shifts=True,
):
    if num_features != num_heads * num_features_head or num_features % len(degrees):
        raise ValueError("Feature width must match the heads and divide evenly among degrees")
    geometry = SphericalGeometry(
        degrees, radial_basis_fn, num_radial_basis_fn, cutoff_fn, cutoff, avg_num_neighbors
    )
    layers = tuple(
        SO3kratesLayer(
            tuple(degrees),
            num_heads,
            avg_num_neighbors,
            (layer_normalization_1, layer_normalization_2),
            (residual_mlp_1, residual_mlp_2),
        )
        for _ in range(num_layers)
    )
    energy = Energy(
        energy_regression_dim,
        energy_activation_fn,
        energy_learn_atomic_type_shifts,
        output_is_zero_at_init,
        learn_scales=energy_learn_atomic_type_scales,
    )
    return SO3former(
        geometry_embeddings=(geometry,),
        feature_embeddings=(AtomTypeEmbed(num_features),),
        layers=layers,
        observables=(energy,),
        readout_from_layers=(num_layers - 1,),
    )
