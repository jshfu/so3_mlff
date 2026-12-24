"""Per-atom energy readout for SO3Former."""

import flax.linen as nn
import jax.numpy as jnp
from jax.ops import segment_sum

from so3_mlff.utils.mask import safe_scale


class ZBLRepulsion(nn.Module):
    """Trainable screened nuclear repulsion with a smooth 1.5 Å switch."""

    @nn.compact
    def __call__(self, inputs):
        def positive(name, initial):
            inverse = initial + jnp.log(-jnp.expm1(-initial))
            return nn.softplus(self.param(name, nn.initializers.constant(inverse), (1,)))

        def sigma(t):
            return jnp.where(t > 0, jnp.exp(-1 / jnp.where(t > 0, t, 1)), 0)

        a = [positive(f"a{i}", v) for i, v in enumerate((3.2, 0.9423, 0.4028, 0.2016), 1)]
        c = [positive(f"c{i}", v) for i, v in enumerate((0.1818, 0.5099, 0.2802, 0.02817), 1)]
        p = positive("p", 0.23)
        d = positive("d", 1 / (0.8854 * 0.5291772105638411))
        i, j = inputs["idx_i"], inputs["idx_j"]
        z = inputs["atomic_numbers"]
        r = inputs["d_ij"]
        active = inputs["edge_mask"] & (r > 0)
        zi, zj = jnp.where(active, z[i], 1), jnp.where(active, z[j], 1)
        scaled = r * (zi**p + zj**p) * d
        norm = sum(c)
        screening = sum(v / norm * jnp.exp(-u * scaled) for u, v in zip(a, c, strict=True))
        switch = sigma(1 - r / 1.5) / (sigma(1 - r / 1.5) + sigma(r / 1.5))
        pair = 14.399645351950548 * inputs["cut"] * (zi * zj / jnp.where(active, r, 1))
        return segment_sum(
            jnp.where(active, switch * pair * screening / 2, 0), i, num_segments=len(z)
        )


class Energy(nn.Module):
    regression_dim: int
    activation: str
    learn_offsets: bool
    zero_init: bool
    learn_scales: bool = False
    zbl_repulsion: nn.Module | None = None
    so3lr: bool = False

    @nn.compact
    def __call__(self, inputs):
        initializer = nn.initializers.zeros if self.zero_init else nn.initializers.lecun_normal()
        hidden = nn.Dense(
            self.regression_dim,
            kernel_init=initializer,
            name="energy_dense_regression",
        )(inputs["x"])
        if self.activation == "silu":
            hidden = nn.silu(hidden)
        elif self.activation != "identity":
            raise ValueError(f"Unknown readout activation: {self.activation}")
        atomic_energy = nn.Dense(
            1,
            kernel_init=initializer,
            name="energy_dense_final",
        )(hidden).squeeze(-1)
        if self.learn_scales:
            scales = self.param("atomic_scales", nn.initializers.ones_init(), (119,))
            atomic_energy *= scales[inputs["atomic_numbers"]]
        if self.learn_offsets:
            offsets = self.param("energy_offset", nn.initializers.zeros_init(), (119,))
            atomic_energy = atomic_energy + jnp.take(offsets, inputs["atomic_numbers"])
        atomic_energy = safe_scale(atomic_energy, inputs["node_mask"])
        if self.zbl_repulsion is not None:
            atomic_energy += self.zbl_repulsion(inputs)
        outputs = {}
        if self.so3lr:
            from so3_mlff.nn.so3lr import Electrostatics, dispersion

            charges, coulomb = Electrostatics(self.regression_dim, name="electrostatic_energy")(
                inputs
            )
            atomic_energy += coulomb
            atomic_energy += dispersion(inputs)
            dipole = segment_sum(
                inputs["positions"] * charges[:, None],
                inputs["batch_segments"],
                num_segments=len(inputs["graph_mask"]),
            )
            outputs["dipole_vec"] = safe_scale(dipole, inputs["graph_mask"][:, None])
            outputs["partial_charges"] = charges
        energy = segment_sum(
            atomic_energy,
            inputs["batch_segments"],
            num_segments=inputs["graph_mask"].shape[0],
        )
        return {"energy": safe_scale(energy, inputs["graph_mask"]), **outputs}
