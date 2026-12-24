"""Follow a stretched H2 molecule with ASE's velocity Verlet integrator."""

import argparse
from pathlib import Path

from ase import Atoms, units
from ase.md.verlet import VelocityVerlet

from examples import configure_libraries
from so3_mlff.inference.ase import MLFFCalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="outputs/so3former")
    args = parser.parse_args()
    configure_libraries()
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])
    atoms.calc = MLFFCalculator.from_checkpoint(args.checkpoint)
    path = Path("outputs/h2.traj")
    path.parent.mkdir(exist_ok=True)
    with VelocityVerlet(atoms, timestep=0.1 * units.fs, trajectory=str(path)) as md:

        def report():
            r = atoms.get_distance(0, 1)
            print(
                f"{md.get_time() / units.fs:5.1f} fs   {r:.4f} Å   {atoms.get_total_energy():.6f} eV"
            )

        md.attach(report, interval=10)
        md.run(100)


if __name__ == "__main__":
    main()
