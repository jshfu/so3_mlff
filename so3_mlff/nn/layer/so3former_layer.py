"""SO3Former message passing and low-rank or blockwise self-interaction."""

from collections.abc import Sequence
from typing import Literal

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from so3_mlff.nn.filter.filter import RadialFilter, SphericalFilter
from so3_mlff.nn.mlp.mlp import MLP
from so3_mlff.utils import mask
from so3_mlff.utils.indexing import gather_nbrs
from so3_mlff.utils.splines import eval_splines

from .product import SimpleEquivariantBilinearTensorProduct, TensorProductRefinement


class EquivariantLayerNorm(nn.Module):
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x, ev):
        x = x - jnp.mean(x, axis=1, keepdims=True)
        total = jnp.sum(x**2, axis=1)
        if ev is not None:
            for block in ev:
                total = total + jnp.sum(block**2, axis=(1, 2))
        scale = lax.rsqrt(total + self.eps)
        x = x * scale[:, None]
        ev = None if ev is None else [block * scale[:, None, None] for block in ev]
        x = x * self.param("affine_weight_l0", nn.initializers.ones, (x.shape[-1],))
        if ev is not None:
            ev = [
                block
                * self.param(
                    f"affine_weight_l{i + 1}", nn.initializers.ones, (block.shape[-1],)
                )[None, None, :]
                for i, block in enumerate(ev)
            ]
        x = x + self.param("affine_bias", nn.initializers.zeros, (x.shape[-1],))
        return x, ev


class GeometricShiftBlock(nn.Module):
    distance_dim: int
    direction_dim: int

    @nn.compact
    def __call__(self, ev, ylm, idx_i, idx_j, training):
        shape = (ev.shape[-1], max(self.distance_dim, self.direction_dim))
        project_i = self.param(
            "ev_projection_R_i", jax.nn.initializers.orthogonal(), shape
        )
        project_j = self.param(
            "ev_projection_R_j", jax.nn.initializers.orthogonal(), shape
        )
        ev_i = jnp.einsum("amc,cb->amb", ev, project_i)
        ev_j = jnp.einsum("amc,cb->amb", ev, project_j)
        delta = gather_nbrs(ev_j, idx_j, training) - gather_nbrs(ev_i, idx_i, training)
        squared = jnp.sum(delta[..., : self.distance_dim] ** 2, axis=-2)
        projected = jnp.sum(
            delta[..., : self.direction_dim] * ylm[..., :, None], axis=-2
        )
        return squared, projected


def fused_branch(q, m, values, i, j, *, spherical):
    """Gather query and contract grouped messages during the neighbor reduction."""
    from math import gcd

    import cuequivariance as cue
    import cuequivariance_jax as cuex

    nodes, width, groups = q.shape
    angular = values.shape[1]
    tp = cue.SegmentedTensorProduct.from_subscripts(
        "gu,gu,m,mu" if spherical else "gu,gu,mu,mu"
    )
    tp.add_path(None, None, None, None, c=1.0, dims={"g": groups, "u": width, "m": angular})
    tp = tp.flatten_modes("gm").split_mode("u", gcd(32, width))
    (result,) = cuex.segmented_polynomial(
        cue.SegmentedPolynomial.eval_last_operand(tp),
        [
            q.swapaxes(1, 2).reshape(nodes, -1),
            m.swapaxes(1, 2).reshape(len(i), -1),
            values.reshape(len(values), -1),
        ],
        [jax.ShapeDtypeStruct((nodes, angular * width), q.dtype)],
        indices=[i, None, None if spherical else j, i],
        method="uniform_1d",
        options={"math_dtype": "float32"},
    )
    return result.reshape(nodes, angular, width)


class MessageBlock(nn.Module):
    degrees: Sequence[int]
    degree_dimensions: Sequence[int]
    num_features: int
    geom_shift_dimensions_ev: Sequence[int]
    geom_shift_dimensions_ylm: Sequence[int]
    eq_feature_message: bool = True
    fused_messages: bool = False

    @nn.compact
    def __call__(
        self,
        x,
        ev,
        rbf_ij,
        d_ij,
        ylm_ij,
        cut,
        idx_i,
        idx_j,
        edge_mask,
        splines=None,
        training=False,
    ):
        def aggregate(values):
            return jax.ops.segment_sum(
                values,
                segment_ids=idx_i,
                num_segments=x.shape[0],
                mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
                indices_are_sorted=False,
            )

        if splines is not None and "rad" in splines:
            settings, coefficients = splines["rad"]
            radial = eval_splines(settings, coefficients, d_ij)
        else:
            radial = RadialFilter(
                rad_features=(self.num_features, self.num_features),
                name="radial_filter",
            )(rbf_ij)
        if ev is not None:
            shifts = []
            for i, block in enumerate(ev):
                squared, projected = GeometricShiftBlock(
                    self.geom_shift_dimensions_ev[i],
                    self.geom_shift_dimensions_ylm[i],
                    name=f"geom_shift_block_l{self.degrees[i]}",
                )(block, ylm_ij[i], idx_i, idx_j, training)
                shifts.extend((squared, projected))
            shifts = jnp.concatenate(shifts, axis=-1)
            self.sow("intermediates", "ev_ij_inv", shifts)
            radial = radial + SphericalFilter(
                sph_features=(self.num_features,), name="spherical_filter"
            )(shifts)
        key = MLP(
            features=(self.num_features,),
            activation_on_last=False,
            kernel_init=jax.nn.initializers.xavier_uniform(),
        )(x, update_stats=training)
        message = radial * gather_nbrs(key, idx_j, training)
        message = mask.safe_scale(message, (cut * edge_mask)[:, None])
        # Narrow degrees split the message across the spherical and feature
        # branches. Wider ones share it and learn a full query per branch.
        num_vectors = 2 if self.eq_feature_message and ev is not None else 1
        expanded = [
            self.num_features % (num_vectors * width) != 0
            for width in self.degree_dimensions
        ]
        if any(self.num_features % width for width in self.degree_dimensions):
            raise ValueError("Each degree width must divide the message width")
        query_widths = [
            self.num_features * (num_vectors if full else 1) for full in expanded
        ]
        query = MLP(
            features=(self.num_features, sum(query_widths)),
            activation_fn=jax.nn.silu,
        )(x)
        queries = jnp.split(query, np.cumsum(query_widths)[:-1], axis=-1)
        updates = []
        for i, width in enumerate(self.degree_dimensions):
            q = queries[i].reshape(x.shape[0], num_vectors, width, -1)
            m = message.reshape(
                message.shape[0], 1 if expanded[i] else num_vectors, width, -1
            )
            if self.fused_messages and jax.default_backend() == "gpu":
                update = fused_branch(
                    q[:, 0], m[:, 0], ylm_ij[i], idx_i, idx_j, spherical=True
                )
                if num_vectors == 2:
                    features = fused_branch(
                        q[:, 1], m[:, -1], ev[i], idx_i, idx_j, spherical=False
                    )
                    update = jnp.concatenate((update, features), axis=-1)
            else:
                q_i = gather_nbrs(q, idx_i, training)
                weights = jnp.sum(q_i * m, axis=-1)
                update = aggregate(ylm_ij[i][:, :, None] * weights[:, 0, None, :])
                if num_vectors == 2:
                    feature_message = weights[:, 1, None, :] * gather_nbrs(
                        ev[i], idx_j, training
                    )
                    update = jnp.concatenate(
                        (update, aggregate(feature_message)), axis=-1
                    )
            if num_vectors == 2:
                projection = self.param(
                    f"ev_proj_l{i}",
                    jax.nn.initializers.orthogonal(),
                    (update.shape[-1], width),
                )
                update = jnp.einsum("amc,cb->amb", update, projection)
            updates.append(update / jnp.sqrt(sum(self.degree_dimensions)))
        scalar_sum = aggregate(message) / jnp.sqrt(self.num_features)
        scalar_query = MLP(
            features=(
                self.num_features,
                int(1.5 * self.num_features),
                self.num_features,
            ),
            activation_fn=jax.nn.silu,
            kernel_init=jax.nn.initializers.xavier_uniform(),
        )(x)
        scalar_sum = MLP(features=(self.num_features,), activation_fn=jax.nn.silu)(
            scalar_sum
        )
        return scalar_query * scalar_sum, updates


class SpectralAtomwise(nn.Module):
    """Scalar gates for each degree and hidden channel, with norm invariants."""

    scalar_only: bool

    @nn.compact
    def __call__(self, x, ev):
        features = jnp.concatenate([x, *(jnp.sum(v**2, axis=1) for v in ev)], axis=-1)
        width = features.shape[-1]
        gates = nn.Dense(len(ev) * width, name="scalar_dense")(features)
        gates = nn.sigmoid(nn.silu(gates)).reshape(len(x), len(ev), width)

        def init(key, shape, dtype=jnp.float32):
            bound = 1 / jnp.sqrt(shape[0] + 1e-12)
            return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

        def project(v, l, out):
            h = nn.Dense(
                width, use_bias=l == 0, kernel_init=init, name=f"so3_linear_1_l{l}"
            )(v)
            h = nn.silu(h) if l == 0 else h * gates[:, l - 1, None, :]
            return nn.Dense(
                out, use_bias=l == 0, kernel_init=init, name=f"so3_linear_2_l{l}"
            )(h)

        scalar = project(features, 0, x.shape[-1])
        return scalar, None if self.scalar_only else [
            project(v, l, v.shape[-1]) for l, v in enumerate(ev, 1)
        ]


class StaticSelfInteraction(nn.Module):
    """Bias-free channel mixing, independently at each angular degree."""

    @nn.compact
    def __call__(self, x, ev):
        def initialize(key, shape, dtype=jnp.float32):
            bound = 1 / jnp.sqrt(shape[0])
            return jax.random.uniform(key, shape, dtype, minval=-bound, maxval=bound)

        mixed = [
            nn.Dense(
                v.shape[-1], use_bias=False, kernel_init=initialize, name=f"linear_l{i}"
            )(v)
            for i, v in enumerate([x, *ev])
        ]
        return mixed[0], mixed[1:]


class SO3formerLayer(nn.Module):
    degrees: Sequence[int]
    degree_dimensions: Sequence[int]
    degree_dimensions_out: Sequence[int] | None
    num_features: int
    geom_shift_dimensions_ev: Sequence[int]
    geom_shift_dimensions_ylm: Sequence[int]
    tp_hidden_channels: int | None
    tp_channel_mix_before_gate: bool
    post_tp_hidden_channels: int | None
    post_tp_channel_mix_before_gate: bool
    pre_message_passing_norm: bool
    static_mixing: bool = False
    spectral_mixing: bool = False
    fused_messages: bool = False
    tp_only_stages: int = 0
    separate_mlps: bool = False
    eq_feature_message: bool = True
    post_block_norm: bool = True
    interaction_dimension: int | None = None
    iv_low_rank_dimension: int = 1
    iv_low_rank_dimension_out: int | None = None
    eq_low_rank_dimensions: Sequence[int] | None = None
    eq_low_rank_dimensions_out: Sequence[int] | None = None
    iv_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"] = (
        "block_diagonal"
    )
    eq_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"] = "low_rank"

    @nn.compact
    def __call__(
        self,
        x,
        ev,
        rbf_ij,
        d_ij,
        ylm_ij,
        cut,
        idx_i,
        idx_j,
        edge_mask,
        phi=None,
        splines=None,
        training=False,
        **kwargs,
    ):
        inputs = (
            EquivariantLayerNorm()(x, ev) if self.pre_message_passing_norm else (x, ev)
        )
        message_x, message_ev = MessageBlock(
            degrees=self.degrees,
            degree_dimensions=self.degree_dimensions,
            num_features=self.num_features,
            geom_shift_dimensions_ev=self.geom_shift_dimensions_ev,
            geom_shift_dimensions_ylm=self.geom_shift_dimensions_ylm,
            eq_feature_message=self.eq_feature_message,
            fused_messages=self.fused_messages,
            name="message_block",
        )(
            *inputs,
            rbf_ij,
            d_ij,
            ylm_ij,
            cut,
            idx_i,
            idx_j,
            edge_mask,
            splines=splines,
            training=training,
        )
        if self.post_block_norm:
            message_x, message_ev = EquivariantLayerNorm()(message_x, message_ev)
        x = x + message_x
        ev = message_ev if ev is None else [a + b for a, b in zip(ev, message_ev)]
        interaction_x, interaction_ev = EquivariantLayerNorm()(x, ev)
        if self.spectral_mixing:
            interaction_x, interaction_ev = SpectralAtomwise(
                self.degree_dimensions_out is None
            )(interaction_x, interaction_ev)
        elif self.static_mixing:
            interaction_x, interaction_ev = StaticSelfInteraction()(
                interaction_x, interaction_ev
            )
        elif self.tp_only_stages:
            interaction_x, interaction_ev = TensorProductRefinement(
                self.degrees,
                self.tp_hidden_channels,
                self.tp_channel_mix_before_gate,
                self.tp_only_stages,
                name="bilinear_tp_node_refinement",
            )(interaction_x, interaction_ev, self.degree_dimensions_out is None)
        else:
            phi, interaction_x, interaction_ev = SelfInteractionBlock(
                separate_mlps=self.separate_mlps,
                degrees=self.degrees,
                degree_dimensions_out=self.degree_dimensions_out,
                iv_low_rank_dimension=self.iv_low_rank_dimension,
                iv_low_rank_dimension_out=self.iv_low_rank_dimension_out,
                eq_low_rank_dimensions=self.eq_low_rank_dimensions,
                eq_low_rank_dimensions_out=self.eq_low_rank_dimensions_out,
                tp_hidden_channels=self.tp_hidden_channels,
                tp_channel_mix_before_gate=self.tp_channel_mix_before_gate,
                post_tp_hidden_channels=self.post_tp_hidden_channels,
                post_tp_channel_mix_before_gate=self.post_tp_channel_mix_before_gate,
                interaction_dimension=self.interaction_dimension,
                iv_dynamic_interaction_mode=self.iv_dynamic_interaction_mode,
                eq_dynamic_interaction_mode=self.eq_dynamic_interaction_mode,
            )(interaction_x, interaction_ev)
        if self.post_block_norm:
            interaction_x, interaction_ev = EquivariantLayerNorm()(
                interaction_x, interaction_ev
            )
        x = x + interaction_x
        if self.degree_dimensions_out is None:
            ev = None
        else:
            ev = [a + b for a, b in zip(ev, interaction_ev)]
        return {"x": x, "ev": ev, "phi": phi}


class InvariantSelfContraction(nn.Module):
    low_rank_dim: int

    @nn.compact
    def __call__(self, values):
        if self.low_rank_dim == 1:
            return values
        projection = self.param(
            "low_rank_proj",
            jax.nn.initializers.normal(),
            (self.low_rank_dim, values.shape[-1]),
        )
        return jnp.einsum("pc,ac,ad->apd", projection, values, values).reshape(
            values.shape[0], -1
        )


class EquivariantSelfContraction(nn.Module):
    low_rank_dim: int | None = None

    @nn.compact
    def __call__(self, values):
        width = values.shape[-1]
        if self.low_rank_dim == 1:
            return jnp.sum(values**2, axis=-2)
        if self.low_rank_dim is not None:
            projection = self.param(
                "low_rank_proj",
                jax.nn.initializers.normal(),
                (self.low_rank_dim, width),
            )
            return jnp.einsum("pc,amc,amd->apd", projection, values, values).reshape(
                values.shape[0], -1
            )
        gram = jnp.einsum("amc,amd->acd", values, values).reshape(values.shape[0], -1)
        gram = nn.Dense(
            width * (width + 1) // 2,
            kernel_init=nn.initializers.xavier_uniform(),
            name="symmetric_proj",
        )(gram)
        return jax.nn.silu(gram)


class SelfInteractionParameterFeatures(nn.Module):
    width: int

    @nn.compact
    def __call__(self, features):
        return MLP(
            (self.width,),
            activation_fn=jax.nn.silu,
            activation_on_last=True,
            kernel_init=nn.initializers.xavier_uniform(),
        )(features)


class SelfInteractionBlock(nn.Module):
    separate_mlps: bool
    degrees: Sequence[int]
    degree_dimensions_out: Sequence[int] | None
    iv_low_rank_dimension: int
    iv_low_rank_dimension_out: int | None
    eq_low_rank_dimensions: Sequence[int] | None
    eq_low_rank_dimensions_out: Sequence[int] | None
    interaction_dimension: int | None
    tp_hidden_channels: int | None
    tp_channel_mix_before_gate: bool
    post_tp_hidden_channels: int | None
    post_tp_channel_mix_before_gate: bool
    iv_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"]
    eq_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"]
    natural: bool = False

    @nn.compact
    def __call__(self, x, ev):
        if self.tp_hidden_channels:
            x, ev = SimpleEquivariantBilinearTensorProduct(
                self.degrees,
                self.tp_hidden_channels,
                self.tp_channel_mix_before_gate,
                natural=self.natural,
            )(x, ev)
        scalar_features = [
            InvariantSelfContraction(
                self.iv_low_rank_dimension, name="x_self_contraction"
            )(x)
        ]
        for i, degree in enumerate(self.degrees):
            rank = (
                None
                if self.eq_low_rank_dimensions is None
                else self.eq_low_rank_dimensions[i]
            )
            scalar_features.append(
                EquivariantSelfContraction(rank, name=f"ev_self_contraction_l{degree}")(
                    ev[i]
                )
            )
        if self.separate_mlps:
            width = x.shape[-1]
            outputs = SelfInteractionParameterFeatures(
                width * (1 + self.iv_low_rank_dimension_out),
                name="interaction_params_l0",
            )(scalar_features[0])
        else:
            features = jnp.concatenate(scalar_features, axis=-1)
            outputs = SelfInteractionParameterFeatures(
                x.shape[-1] + (self.interaction_dimension or features.shape[-1]),
                name="interaction_params",
            )(features)
        cx, phi = jnp.split(outputs, (x.shape[-1],), axis=-1)
        x = InvariantDynamicInteraction(
            matrix_is_input=self.separate_mlps,
            low_rank_dim=self.iv_low_rank_dimension_out or self.iv_low_rank_dimension,
            mode=self.iv_dynamic_interaction_mode,
        )(x, cx, phi)
        ev_out = None
        if (
            self.degree_dimensions_out is not None
            or self.post_tp_hidden_channels
            or self.tp_hidden_channels
        ):
            ev_out = [
                EquivariantDynamicInteraction(
                    matrix_is_input=self.separate_mlps,
                    low_rank_dim=None
                    if self.eq_low_rank_dimensions_out is None
                    else self.eq_low_rank_dimensions_out[i],
                    mode=self.eq_dynamic_interaction_mode,
                    name=f"ev_dynamic_interaction_l{degree}",
                )(
                    ev[i],
                    SelfInteractionParameterFeatures(
                        self.eq_low_rank_dimensions_out[i] * ev[i].shape[-1],
                        name=f"interaction_params_l{degree}",
                    )(scalar_features[i + 1])
                    if self.separate_mlps
                    else phi,
                )
                for i, degree in enumerate(self.degrees)
            ]
        if self.post_tp_hidden_channels:
            x, ev_out = SimpleEquivariantBilinearTensorProduct(
                self.degrees,
                self.post_tp_hidden_channels,
                self.post_tp_channel_mix_before_gate,
                natural=self.natural,
            )(x, ev_out, scalar_only=self.degree_dimensions_out is None)
        return phi, x, ev_out


class InvariantDynamicInteraction(nn.Module):
    """Sample-dependent invariant channel mixing."""

    low_rank_dim: int | None = 1
    matrix_is_input: bool = False
    mode: Literal["block_diagonal", "low_rank"] = "block_diagonal"
    use_frob_norm: bool = True
    frob_norm_eps: float = 1e-8

    @nn.compact
    def __call__(self, f, f_upd, phi):
        width = f.shape[-1]
        if self.mode == "block_diagonal":
            block_size = width if self.low_rank_dim is None else self.low_rank_dim
            if block_size <= 0 or width % block_size:
                raise ValueError("channel width must be divisible by block size")
            blocks = width // block_size
            matrix = (
                phi
                if self.matrix_is_input
                else nn.Dense(blocks * block_size**2, name="M_up", use_bias=False)(phi)
            )
            matrix = matrix.reshape(phi.shape[0], blocks, block_size, block_size)
            if block_size > 1 and self.use_frob_norm:
                norm = jnp.sqrt(jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps)
                matrix = matrix / (norm[:, :, None, None] + self.frob_norm_eps)
            return jnp.einsum(
                "nbc,nbco->nbo",
                f_upd.reshape(f_upd.shape[0], blocks, block_size),
                matrix,
            ).reshape(f_upd.shape)
        if self.mode == "low_rank":
            rank = self.low_rank_dim
            if rank is None:
                matrix = nn.Dense(width**2, name="M_up", use_bias=False)(phi)
                matrix = matrix.reshape(phi.shape[0], width, width)
                if width > 1 and self.use_frob_norm:
                    norm = jnp.sqrt(
                        jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps
                    )
                    matrix = matrix / (norm[:, None, None] + self.frob_norm_eps)
                return jnp.einsum("nc,nco->no", f_upd, matrix)
            if rank <= 0:
                raise ValueError("low-rank dimension must be positive")
            projection = self.param(
                "low_rank_proj", jax.nn.initializers.normal(), (width, rank)
            )
            matrix = nn.Dense(rank * width, name="M_up", use_bias=False)(phi)
            matrix = matrix.reshape(phi.shape[0], rank, width)
            if rank * width > 1 and self.use_frob_norm:
                norm = jnp.sqrt(jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps)
                matrix = matrix / (norm[:, None, None] + self.frob_norm_eps)
            return jnp.einsum("nc,cr,nro->no", f_upd, projection, matrix)
        raise ValueError(f"unknown dynamic interaction mode: {self.mode}")


class EquivariantDynamicInteraction(nn.Module):
    matrix_is_input: bool = False
    """Sample-dependent channel mixing shared across irrep components."""

    low_rank_dim: int | None = None
    mode: Literal["block_diagonal", "low_rank"] = "low_rank"
    use_frob_norm: bool = True
    frob_norm_eps: float = 1e-8

    @nn.compact
    def __call__(self, f, phi):
        width = f.shape[-1]
        if self.mode == "block_diagonal":
            block_size = width if self.low_rank_dim is None else self.low_rank_dim
            if block_size <= 0 or width % block_size:
                raise ValueError("channel width must be divisible by block size")
            blocks = width // block_size
            matrix = nn.Dense(blocks * block_size**2, name="M_up", use_bias=False)(phi)
            matrix = matrix.reshape(phi.shape[0], blocks, block_size, block_size)
            if block_size > 1 and self.use_frob_norm:
                norm = jnp.sqrt(jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps)
                matrix = matrix / (norm[:, :, None, None] + self.frob_norm_eps)
            return jnp.einsum(
                "nmbc,nbco->nmbo",
                f.reshape(f.shape[0], f.shape[1], blocks, block_size),
                matrix,
            ).reshape(f.shape)
        if self.mode == "low_rank":
            rank = self.low_rank_dim
            if rank is None:
                matrix = nn.Dense(width**2, name="M_up", use_bias=False)(phi)
                matrix = matrix.reshape(phi.shape[0], width, width)
                if width > 1 and self.use_frob_norm:
                    norm = jnp.sqrt(
                        jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps
                    )
                    matrix = matrix / (norm[:, None, None] + self.frob_norm_eps)
                return jnp.einsum("nmc,nco->nmo", f, matrix)
            if rank <= 0:
                raise ValueError("low-rank dimension must be positive")
            projection = self.param(
                "low_rank_proj", jax.nn.initializers.normal(), (width, rank)
            )
            matrix = (
                phi
                if self.matrix_is_input
                else nn.Dense(rank * width, name="M_up", use_bias=False)(phi)
            )
            matrix = matrix.reshape(phi.shape[0], rank, width)
            if rank * width > 1 and self.use_frob_norm:
                norm = jnp.sqrt(jnp.sum(matrix**2, axis=(-2, -1)) + self.frob_norm_eps)
                matrix = matrix / (norm[:, None, None] + self.frob_norm_eps)
            return jnp.einsum("nmc,cr,nro->nmo", f, projection, matrix)
        raise ValueError(f"unknown dynamic interaction mode: {self.mode}")
