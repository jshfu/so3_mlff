"""Build a single-scale SO3Former from the serialized architecture."""

from collections.abc import Sequence
from typing import Literal

import flax.linen as nn
import jax.numpy as jnp

from so3_mlff.model.registry import register_model
from so3_mlff.nn.embed.embed import AtomTypeEmbed, ElectronicEmbed, GeometryEmbed
from so3_mlff.nn.filter.filter import RadialFilter
from so3_mlff.nn.layer.so3former_layer import SO3formerLayer
from so3_mlff.nn.les import LatentElectrostatics
from so3_mlff.nn.observable.observable import Energy, ZBLRepulsion
from so3_mlff.utils import radial_basis_fn
from so3_mlff.utils.splines import compute_hermite_splines


@register_model
def init_so3former(
    *,
    cutoff: float = 5.0,
    num_layers: int = 3,
    num_features: int,
    degrees: Sequence[int] = (1, 2, 3),
    degree_dimensions: Sequence[int],
    geom_shift_dimensions_ev: Sequence[int],
    geom_shift_dimensions_ylm: Sequence[int],
    num_radial_basis_fn: int = 32,
    interaction_dimension: int | Sequence[int],
    iv_low_rank_dimension: int,
    iv_dynamic_block_count: int | None,
    radial_basis_fn: str = "physnet",
    cutoff_fn: str = "cosine",
    energy_regression_dim: int | None = None,
    energy_activation_fn: str = "identity",
    energy_learn_atomic_type_shifts: bool = True,
    output_is_zero_at_init: bool = False,
    readout_from_all_layers: bool = True,
    tp_hidden_channels: int | Sequence[int] | None = None,
    tp_symmetric: bool = False,
    tp_channel_mix_before_gate: bool = True,
    tp_num_layers: int = 1,
    post_tp_hidden_channels: int | Sequence[int] | None = None,
    post_tp_channel_mix_before_gate: bool | None = None,
    post_tp_num_layers: int | None = None,
    eq_low_rank_dimensions: Sequence[int] | None = None,
    eq_low_rank_dimensions_out: Sequence[int] | None = None,
    iv_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"] = "block_diagonal",
    eq_dynamic_interaction_mode: Literal["block_diagonal", "low_rank"] = "low_rank",
    eq_feature_message: bool = False,
    pre_message_passing_norm: bool = True,
    post_block_norm: bool = True,
    use_les: bool = False,
    use_charge_embed: bool = False,
    use_spin_embed: bool = False,
    use_zbl_repulsion: bool = False,
    static_mixing: bool = False,
    spectral_mixing: bool = False,
    fused_messages: bool = False,
    tp_only_stages: int = 0,
    self_interaction_separate_mlps: bool = False,
    so3lr: bool = False,
    les_sigma: float = 1.0,
    les_output_scale: float = 0.1,
    les_kspace_method: str | None = "pme",
    les_cutoff_lr: float = 10.0,
    les_kspace_interp_nodes: int = 4,
):
    if not degrees or len(set(degrees)) != len(degrees) or len(degrees) != len(degree_dimensions):
        raise ValueError("Expected distinct degrees and one width per degree")
    if min(num_layers, num_features, num_radial_basis_fn, cutoff, *degree_dimensions) <= 0:
        raise ValueError("Widths, layer count and cutoff must be positive")
    if radial_basis_fn != "physnet" or cutoff_fn != "cosine":
        raise ValueError("Only PhysNet features and cosine cutoff are implemented")
    if (tp_hidden_channels or post_tp_hidden_channels) and tp_symmetric is not True:
        raise ValueError("Only symmetric tensor products are implemented")
    if tp_num_layers not in (0, 1) or post_tp_num_layers not in (None, 0, 1):
        raise ValueError("Expected at most one tensor product on each side of the interaction")
    if tp_only_stages and (tp_only_stages not in (1, 2) or not tp_hidden_channels or static_mixing):
        raise ValueError("TP-only refinement requires one or two stages and a hidden width")
    if post_tp_hidden_channels is None:
        post_tp_hidden_channels = tp_hidden_channels
    if post_tp_channel_mix_before_gate is None:
        post_tp_channel_mix_before_gate = tp_channel_mix_before_gate
    if post_tp_num_layers is None:
        post_tp_num_layers = tp_num_layers
    if iv_dynamic_interaction_mode not in ("block_diagonal", "low_rank"):
        raise ValueError("invalid invariant interaction mode")
    if eq_dynamic_interaction_mode not in ("block_diagonal", "low_rank"):
        raise ValueError("invalid equivariant interaction mode")
    if iv_dynamic_interaction_mode == "block_diagonal":
        if iv_dynamic_block_count is None or iv_dynamic_block_count < 1:
            raise ValueError("block-diagonal interaction requires iv_dynamic_block_count")
        if num_features % iv_dynamic_block_count:
            raise ValueError("num_features must be divisible by iv_dynamic_block_count")
        block_size = num_features // iv_dynamic_block_count
    else:
        if iv_dynamic_block_count is not None:
            raise ValueError("set iv_dynamic_block_count=None for low-rank interaction")
        block_size = None

    geometry = GeometryEmbed(
        degrees=degrees,
        radial_basis_fn=radial_basis_fn,
        num_radial_basis_fn=num_radial_basis_fn,
        cutoff_fn=cutoff_fn,
        cutoff=cutoff,
    )

    def per_layer(value, index):
        if not isinstance(value, (tuple, list)):
            return value
        if len(value) != num_layers:
            raise ValueError("Expected one setting per layer")
        return value[index]

    def per_degree(values, index):
        if values is None:
            return None
        if values and isinstance(values[0], (list, tuple)):
            values = per_layer(values, index)
        if len(values) != len(degrees):
            raise ValueError("Expected one setting per degree")
        return tuple(values)

    layers = []
    for index in range(num_layers):
        layers.append(
            SO3formerLayer(
                degrees=degrees,
                degree_dimensions=degree_dimensions,
                degree_dimensions_out=None if index == num_layers - 1 else degree_dimensions,
                num_features=num_features,
                geom_shift_dimensions_ev=per_degree(geom_shift_dimensions_ev, index),
                geom_shift_dimensions_ylm=per_degree(geom_shift_dimensions_ylm, index),
                tp_hidden_channels=per_layer(tp_hidden_channels, index) if tp_num_layers else None,
                tp_channel_mix_before_gate=tp_channel_mix_before_gate,
                post_tp_hidden_channels=per_layer(post_tp_hidden_channels, index)
                if post_tp_num_layers
                else None,
                post_tp_channel_mix_before_gate=post_tp_channel_mix_before_gate,
                pre_message_passing_norm=pre_message_passing_norm,
                static_mixing=static_mixing,
                spectral_mixing=spectral_mixing,
                fused_messages=fused_messages,
                tp_only_stages=tp_only_stages,
                separate_mlps=self_interaction_separate_mlps,
                eq_feature_message=eq_feature_message,
                post_block_norm=post_block_norm,
                interaction_dimension=per_layer(interaction_dimension, index),
                iv_low_rank_dimension=iv_low_rank_dimension,
                iv_low_rank_dimension_out=block_size,
                eq_low_rank_dimensions=per_degree(eq_low_rank_dimensions, index),
                eq_low_rank_dimensions_out=per_degree(eq_low_rank_dimensions_out, index),
                iv_dynamic_interaction_mode=iv_dynamic_interaction_mode,
                eq_dynamic_interaction_mode=eq_dynamic_interaction_mode,
                name=f"layers_{index}",
            )
        )
    energy = Energy(
        regression_dim=energy_regression_dim or num_features,
        activation=energy_activation_fn,
        learn_offsets=energy_learn_atomic_type_shifts,
        zero_init=output_is_zero_at_init,
        zbl_repulsion=ZBLRepulsion() if use_zbl_repulsion else None,
        so3lr=so3lr,
        name="observables_0",
    )
    embeddings = [AtomTypeEmbed(num_features=num_features)]
    if use_charge_embed:
        embeddings.append(ElectronicEmbed(num_features, "total_charge"))
    if use_spin_embed:
        embeddings.append(ElectronicEmbed(num_features, "num_unpaired_electrons"))
    observables = [energy]
    if use_les:
        if les_kspace_method not in (None, "pme"):
            raise ValueError("Only PME is supported for periodic LES")
        observables.append(
            LatentElectrostatics(
                les_output_scale,
                les_sigma,
                les_cutoff_lr,
                les_kspace_interp_nodes,
                name="observables_1",
            )
        )
    return SO3former(
        geometry_embeddings=(geometry,),
        feature_embeddings=tuple(embeddings),
        layers=tuple(layers),
        observables=tuple(observables),
        use_les=use_les,
        so3lr=so3lr,
        readout_from_layers=tuple(range(num_layers))
        if readout_from_all_layers
        else (num_layers - 1,),
    )


class SO3former(nn.Module):
    geometry_embeddings: Sequence[nn.Module]
    feature_embeddings: Sequence[nn.Module]
    layers: Sequence[nn.Module]
    observables: Sequence[nn.Module]
    readout_from_layers: Sequence[int]
    splines: Sequence[dict] | None = None
    use_les: bool = False
    so3lr: bool = False

    @nn.nowrap
    def with_splines(self, params):
        # MD uses a 0–5 Å interpolation grid for all models. The radial basis
        # uses the model cutoff (6 Å for LES).
        return self.clone(splines=compute_splines(params, self, domain_end=5.0))

    @nn.compact
    def __call__(self, inputs, splines=None, training=False):
        if splines is None:
            splines = self.splines
        quantities = dict(inputs)
        quantities["training"] = training
        if "edge_mask" not in quantities:
            quantities["edge_mask"] = jnp.ones_like(quantities["idx_i"], dtype=bool)
        # Padded zero vectors have undefined mixed derivatives in the spherical basis.
        sentinel = jnp.asarray(
            [2.0 * self.geometry_embeddings[0].cutoff, 0.0, 0.0],
            dtype=quantities["displacements"].dtype,
        )
        quantities["displacements"] = jnp.where(
            quantities["edge_mask"][:, None], quantities["displacements"], sentinel
        )
        quantities.update(self.geometry_embeddings[0](quantities))
        quantities["x"] = sum(embed(quantities) for embed in self.feature_embeddings) / jnp.sqrt(
            len(self.feature_embeddings)
        )

        readout = []
        for index, layer in enumerate(self.layers):
            layer_inputs = dict(quantities)
            if splines is not None:
                layer_inputs["splines"] = splines[index]
            quantities.update(layer(**layer_inputs))
            if index in self.readout_from_layers:
                readout.append(quantities["x"])
        quantities["x"] = jnp.concatenate(readout, axis=-1)
        outputs = {}
        if self.so3lr:
            from so3_mlff.nn.so3lr import Hirshfeld

            ratios = Hirshfeld(self.observables[0].regression_dim, name="observables_2")(quantities)
            quantities["a0_ratios"] = ratios
            outputs["a0_ratios"] = ratios
        for observable in self.observables:
            outputs.update(observable(quantities))
        if self.use_les:
            outputs["energy"] += outputs["les_energy"]
        return outputs


def compute_splines(
    params,
    model,
    *,
    rad_num_intervals: int = 128,
    domain_end: float | None = None,
):
    backbone = model.model if hasattr(model, "model") else model
    model_params = params["params"]["model"]
    geometry = backbone.geometry_embeddings[0]
    basis = getattr(radial_basis_fn, geometry.radial_basis_fn)(
        n_rbf=geometry.num_radial_basis_fn, r_cut=geometry.cutoff
    )
    splines = []
    for index, layer in enumerate(backbone.layers):
        filter_module = RadialFilter(rad_features=(layer.num_features, layer.num_features))
        filter_params = model_params[f"layers_{index}"]["message_block"]["radial_filter"]

        def radial_filter(distances, module=filter_module, weights=filter_params):
            rbf = basis(jnp.expand_dims(distances, axis=-1))
            return module.apply({"params": weights}, rbf)

        settings, coefficients = compute_hermite_splines(
            0.0,
            geometry.cutoff if domain_end is None else domain_end,
            radial_filter,
            rad_num_intervals,
        )
        splines.append({"rad": (settings, coefficients)})
    return tuple(splines)


def make_spline_apply(model, rad_num_intervals=128):
    def apply(params, inputs):
        return model.apply(
            params, inputs, compute_splines(params, model, rad_num_intervals=rad_num_intervals)
        )

    return apply
