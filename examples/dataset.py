"""Generate isolated H2 structures labeled by an analytic Morse potential."""

from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write


def reference(distance):
    """Return E(r) in eV and the axial force on the second H in eV/Å."""
    depth, width, equilibrium = 4.75, 1.94, 0.741
    x = np.exp(-width * (distance - equilibrium))
    return depth * (1 - x) ** 2, -2 * depth * width * x * (1 - x)


def main():
    frames = []
    for r in np.linspace(0.58, 1.15, 256):
        atoms = Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]])
        energy, force = reference(r)
        atoms.calc = SinglePointCalculator(
            atoms, energy=energy, forces=[[-force, 0, 0], [force, 0, 0]]
        )
        frames.append(atoms)
    path = Path("outputs/h2.extxyz")
    path.parent.mkdir(exist_ok=True)
    write(path, frames)
    print(f"Wrote {len(frames)} structures to {path}")


if __name__ == "__main__":
    main()
