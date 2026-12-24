"""Energy and Cartesian gradients on fixed neighbor graphs."""

import jax
import jax.numpy as jnp
import numpy as np
from ase.neighborlist import neighbor_list


def make_batch(atoms, cutoff, *, neighbors=neighbor_list):
    """A fixed periodic graph and one padding node in a second graph."""
    i, j, offset = neighbors("ijS", atoms, cutoff)
    n = len(atoms)
    return {
        "positions": np.pad(atoms.positions.astype("f"), ((0, 1), (0, 0))),
        "atomic_numbers": np.pad(atoms.numbers.astype("i"), (0, 1)),
        "idx_i": i.astype("i"),
        "idx_j": j.astype("i"),
        "cell_offset": offset.astype("f"),
        "cell": atoms.cell.array.astype("f"),
        "node_mask": np.arange(n + 1) < n,
        "batch_segments": (np.arange(n + 1) == n).astype("i"),
        "graph_mask": np.array([True, False]),
    }


def energy_forces(model, params, batch, training=False, *, auxiliary=False):
    """Conservative forces for packed graphs, including periodic cell offsets."""
    i, j = batch["idx_i"], batch["idx_j"]

    def total(positions):
        vectors = positions[j] - positions[i]
        if "cell_offset" in batch:
            vectors += batch["cell_offset"] @ batch["cell"]
        inputs = dict(batch, positions=positions, displacements=vectors)
        outputs = model.apply(params, inputs, training=training)
        energies = outputs["energy"]
        return -energies.sum(), outputs if auxiliary else energies

    (_, energies), forces = jax.value_and_grad(total, has_aux=True)(batch["positions"])
    return energies, forces


def graph(atoms, cutoff):
    i, j, d = neighbor_list("ijD", atoms, cutoff)
    return {
        "atomic_numbers": jnp.asarray(atoms.numbers, jnp.int32),
        "idx_i": jnp.asarray(i, jnp.int32),
        "idx_j": jnp.asarray(j, jnp.int32),
        "displacements": jnp.asarray(d, jnp.float32),
        "node_mask": jnp.ones(len(atoms), bool),
        "batch_segments": jnp.zeros(len(atoms), jnp.int32),
        "graph_mask": jnp.ones(1, bool),
        "total_charge": jnp.asarray([atoms.info.get("charge", 0)], jnp.int32),
        "num_unpaired_electrons": jnp.asarray(
            [atoms.info.get("multiplicity", atoms.info.get("spin", 1)) - 1], jnp.int32
        ),
    }


def predict(model, params, batch):
    i, j, vectors = batch["idx_i"], batch["idx_j"], batch["displacements"]

    def energy(d):
        return model.apply(params, dict(batch, displacements=d))["energy"].sum()

    e, gradient = jax.value_and_grad(energy)(vectors)
    forces = (
        jnp.zeros((len(batch["atomic_numbers"]), 3), vectors.dtype)
        .at[i]
        .add(gradient)
        .at[j]
        .add(-gradient)
    )
    return {"energy": e, "forces": forces, "strain_gradient": vectors.T @ gradient}
