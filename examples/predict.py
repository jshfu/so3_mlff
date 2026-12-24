"""Compare a batched bond scan with the analytic H2 reference."""

import argparse

import jax
import numpy as np
from ase import Atoms

from examples import configure_libraries
from examples.dataset import reference
from so3_mlff.model import load_model
from so3_mlff.predict import energy_forces, make_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="outputs/so3former")
    args = parser.parse_args()
    configure_libraries()
    model, params = load_model(args.checkpoint)
    distances = np.linspace(0.60, 1.10, 11)
    # Every geometry has the same two directed edges and a padding atom.
    atoms = Atoms("H2", positions=[[0, 0, 0], [distances[0], 0, 0]])
    batch = make_batch(atoms, model.cutoff)
    positions = np.tile(batch["positions"], (len(distances), 1, 1))
    positions[:, 1, 0] = distances

    def evaluate(xyz):
        energy, forces = energy_forces(model, params, dict(batch, positions=xyz))
        return energy[0], forces[1, 0]

    energy, force = jax.jit(jax.vmap(evaluate))(positions)
    e_ref, f_ref = reference(distances)
    print("r [Å]   E [eV]     E_ref     Fx [eV/Å]   Fx_ref")
    for row in zip(distances, energy, e_ref, force, f_ref, strict=True):
        print("%5.2f  %8.4f  %8.4f  %10.4f  %9.4f" % row)


if __name__ == "__main__":
    main()
