"""Gaussian latent charges: isolated pairs or periodic real space plus PME."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import jaxpme


class LatentElectrostatics(nn.Module):
    output_scale: float
    sigma: float
    cutoff_lr: float = 10.0
    interpolation_nodes: int = 4

    def reciprocal_energy(self, charges, inputs):
        cell = inputs["cell"]
        grid = inputs["k_grid"]
        reciprocal = jaxpme.kspace.get_reciprocal(cell)
        positions = inputs["positions"]
        vectors = jaxpme.kspace.generate_kvectors(
            reciprocal, grid.shape, dtype=positions.dtype, for_ewald=False
        )
        solver = jaxpme.solvers.pme(
            jaxpme.potentials.potential(), interpolation_nodes=self.interpolation_nodes
        )
        potentials = solver.kspace(
            inputs["k_smearing"],
            charges,
            reciprocal,
            grid,
            vectors,
            positions,
            jnp.abs(jnp.linalg.det(cell)),
            cell,
            jnp.ones(3, dtype=bool),
        )
        return jnp.sum(charges * potentials) * (90.4756 / (2 * jnp.pi))

    @nn.compact
    def __call__(self, inputs):
        periodic = "cell" in inputs
        if periodic and ("k_grid" not in inputs or inputs["cell"].shape != (3, 3)):
            raise ValueError("Periodic LES requires one cell and a PME mesh")
        charges = nn.Dense(1, name="charge_dense")(inputs["x"]).squeeze(-1)
        charges *= self.output_scale * inputs["node_mask"]
        i, j = inputs["idx_i_lr"], inputs["idx_j_lr"]
        vectors = (
            inputs["displacements_lr"]
            if periodic
            else inputs["positions"][j] - inputs["positions"][i]
        )
        squared = jnp.sum(vectors**2, axis=-1)
        valid = (squared > 0) & inputs.get("edge_mask_lr", True)
        distance = jnp.sqrt(jnp.where(valid, squared, 1.0))
        kernel = jax.scipy.special.erf(distance / (self.sigma * jnp.sqrt(2.0))) / distance
        if periodic:
            kernel -= (
                jax.scipy.special.erf(distance / (inputs["k_smearing"] * jnp.sqrt(2.0))) / distance
            )
        # Coulomb prefactor: 90.4756 / (2π) eV Å.
        pair = (
            inputs.get("lr_pair_weight", 0.5)
            * charges[i]
            * charges[j]
            * kernel
            * (90.4756 / (2 * jnp.pi))
        )
        energy = jax.ops.segment_sum(
            jnp.where(valid, pair, 0),
            inputs["batch_segments"][i],
            num_segments=len(inputs["graph_mask"]),
        )
        if periodic:
            energy += self.reciprocal_energy(charges, inputs)
        return {"les_energy": energy * inputs["graph_mask"], "latent_charges": charges}
