"""ASE neighbor caching, periodic images, padding and electronic metadata."""

import unittest
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
from ase import Atoms

from so3_mlff.inference import ase


class Springs:
    cutoff = 2.0

    def __init__(self):
        self.traces = 0

    def apply(self, params, batch):
        self.traces += 1
        squared = jnp.sum(batch["displacements"] ** 2, axis=1)
        energy = jnp.sum(squared * batch["edge_mask"]) / 4
        energy += batch["total_charge"][0] + 2 * batch["num_unpaired_electrons"][0]
        return {"energy": jnp.array([energy])}


class ASECalculatorTest(unittest.TestCase):
    def test_skin_and_recompile(self):
        model = Springs()
        atoms = Atoms("HH", positions=[[0, 0, 0], [2.05, 0, 0]])
        atoms.calc = ase.MLFFCalculator(model, None, skin=0.4)
        with patch.object(ase, "neighbour_list", wraps=ase.neighbour_list) as build:
            self.assertEqual(atoms.get_potential_energy(), 0)
            atoms.positions[1, 0] = 1.95
            np.testing.assert_allclose(atoms.get_forces()[:, 0], [1.95, -1.95])
            self.assertEqual(build.call_count, 1)
            atoms.positions[1, 0] = 3.0
            self.assertEqual(atoms.get_potential_energy(), 0)
            self.assertEqual(build.call_count, 2)
            atoms.positions[1, 0] = 1.5
            self.assertAlmostEqual(atoms.get_potential_energy(), 1.125)
            self.assertEqual(build.call_count, 3)
            self.assertEqual(model.traces, 1)

    def test_periodic_images_and_state(self):
        atoms = Atoms("H", cell=[1.5, 6, 6], pbc=True)
        atoms.calc = ase.MLFFCalculator(Springs(), None)
        self.assertAlmostEqual(atoms.get_potential_energy(), 1.125)
        atoms.cell[0, 0] = 3.0
        self.assertEqual(atoms.get_potential_energy(), 0)
        atoms.info.update(charge=-1, multiplicity=2)
        self.assertEqual(atoms.get_potential_energy(), 1)
        atoms += Atoms("H", positions=[[2.5, 0, 0]])
        np.testing.assert_allclose(atoms.get_forces()[:, 0], [-0.5, 0.5])
        atoms.pbc = False
        np.testing.assert_array_equal(atoms.get_forces(), 0)
