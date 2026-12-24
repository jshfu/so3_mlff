"""Molecular readers and graph batching with temporary, labeled structures."""

import tempfile
import unittest
from pathlib import Path

import ase.db
import h5py
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

from so3_mlff.data.dataset import ResidualEnergyDataset
from so3_mlff.data.format.ase_db import AseDBDataset, ShardedASE
from so3_mlff.data.format.ase_xyz import AseXYZDataset
from so3_mlff.data.format.flat import FlatMolecules
from so3_mlff.data.loader import (
    DataLoader,
    DataLoaderWorkerError,
    compute_dataset_scales,
)
from so3_mlff.utils.batch import graph_to_batch_fn


def frame(energy, symbols="H2"):
    atoms = Atoms(symbols)
    atoms.positions[:, 0] = np.arange(len(atoms)) * 0.8
    forces = np.zeros_like(atoms.positions)
    forces[[0, -1], 0] = [1, -1]
    atoms.calc = SinglePointCalculator(atoms, energy=float(energy), forces=forces)
    return atoms


def energies(loader, seed=None, skip=0):
    return [
        e
        for batch in loader.start_epoch(seed=seed, skip_samples=skip)
        for e in batch["energy"][batch["graph_mask"]]
    ]


class MolecularData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def xyz(self, frames, cutoff_lr=None):
        path = self.root / "input.extxyz"
        write(path, frames)
        return AseXYZDataset(path, cutoff=1.0, cutoff_lr=cutoff_lr)

    def loader(self, dataset, **options):
        loader = DataLoader(
            dataset,
            batch_size=2,
            reserve_padding_graph=True,
            graph_to_batch_fn=graph_to_batch_fn,
            num_workers=options.pop("num_workers", 0),
            **options,
        )
        self.addCleanup(loader.close)
        return loader

    def test_xyz_labels_and_directed_neighbors(self):
        atoms = frame(-3, "HOH")
        graph, pairs = self.xyz([atoms])[0]
        self.assertIsNone(pairs)
        np.testing.assert_array_equal(graph.nodes["atomic_numbers"], [1, 8, 1])
        np.testing.assert_allclose(graph.nodes["forces"], atoms.get_forces())
        np.testing.assert_array_equal(graph.globals["energy"], [-3])
        self.assertCountEqual(zip(graph.senders, graph.receivers), [(0, 1), (1, 0), (1, 2), (2, 1)])

    def test_reject_periodic_training_frame(self):
        atoms = frame(0)
        atoms.set_cell([5, 5, 5])
        atoms.pbc = True
        with self.assertRaisesRegex(ValueError, "isolated"):
            self.xyz([atoms])[0]

    def test_residual_energy_before_float32_conversion(self):
        original = self.xyz([frame(-99999999.875, "HOH")])
        residual = ResidualEnergyDataset(original, {1: -1, 8: -99999998})
        (batch,) = self.loader(residual).start_epoch(seed=None)
        self.assertEqual(batch["energy"][0], 0.125)
        self.assertEqual(original[0][0].globals["energy"][0], -99999999.875)

    def test_scales_use_energy_per_atom_and_force_components(self):
        dataset = self.xyz([frame(2), frame(9, "HOH")])
        scales = compute_dataset_scales(dataset)
        self.assertAlmostEqual(scales.energy_per_atom, 1)
        self.assertAlmostEqual(scales.force_scale, np.sqrt(4 / 15))

    def test_padding_and_incomplete_batch(self):
        dataset = self.xyz([frame(1), frame(2, "HOH"), frame(3)])
        full, last = self.loader(dataset).start_epoch(seed=None)
        self.assertEqual(full["positions"].shape, last["positions"].shape)
        for batch, counts in [(full, (2, 5, 6)), (last, (1, 2, 2))]:
            self.assertNotIn("idx_i_lr", batch)
            for kind, count in zip(("graph", "node", "edge"), counts):
                mask = batch[f"{kind}_mask"]
                np.testing.assert_array_equal(mask, np.arange(len(mask)) < count)
        self.assertEqual(energies(self.loader(dataset, drop_last=True)), [1, 2])

    def test_long_range_pairs_do_not_cross_molecules(self):
        dataset = self.xyz([frame(1), frame(2, "HOH")], cutoff_lr=np.inf)
        (batch,) = self.loader(dataset).start_epoch(seed=None)
        mask = batch["edge_mask_lr"]
        pairs = zip(batch["idx_i_lr"][mask], batch["idx_j_lr"][mask])
        expected = [(i, j) for group in ([0, 1], [2, 3, 4]) for i in group for j in group if i != j]
        self.assertCountEqual(pairs, expected)
        self.assertEqual(batch["edge_mask"].sum(), 6)

    def test_pair_budget_splits_batches_without_losing_samples(self):
        dataset = self.xyz([frame(i, "HOH") for i in range(5)], cutoff_lr=np.inf)
        limits = {"n_graph": 3, "n_node": 10, "n_edge": 12, "n_pairs": 7, "max_n_node": 3}
        batches = list(self.loader(dataset, graph_limits=limits).start_epoch(seed=None))
        self.assertEqual([b["energy"][0] for b in batches], list(range(5)))
        self.assertTrue(all(b["edge_mask_lr"].sum() == 6 for b in batches))

    def test_shards_preserve_charge_spin_and_order(self):
        for name, value in [("b", 2), ("a", 1)]:
            path = self.root / name / "part.aselmdb"
            path.parent.mkdir()
            with ase.db.connect(path) as db:
                db.write(frame(value), data={"charge": -value, "multiplicity": value + 1})
        dataset = ShardedASE(self.root, cutoff=1.0)
        self.addCleanup(dataset.close)
        (batch,) = self.loader(dataset).start_epoch(seed=None)
        np.testing.assert_array_equal(batch["energy"][:2], [1, 2])
        np.testing.assert_array_equal(batch["total_charge"][:2], [-1, -2])
        np.testing.assert_array_equal(batch["num_unpaired_electrons"][:2], [1, 2])

    def test_lmdb_workers_resume_in_seeded_order(self):
        path = self.root / "frames.aselmdb"
        with ase.db.connect(path) as db:
            for i in range(9):
                db.write(frame(i))
        dataset = AseDBDataset(path, cutoff=1.0)
        self.addCleanup(dataset.close)
        serial = self.loader(dataset)
        parallel = self.loader(
            dataset, num_workers=2, queue_batch_size=1, graph_limits=serial.graph_limits
        )
        order = energies(serial, seed=7)
        self.assertCountEqual(order, range(9))
        self.assertNotEqual(order, list(range(9)))
        self.assertEqual(energies(parallel, seed=7), order)
        self.assertEqual(energies(parallel, seed=7, skip=3), order[3:])
        self.assertEqual(energies(parallel), list(range(9)))

    def test_worker_failure_reaches_consumer(self):
        dataset = self.xyz([frame(0)])
        loader = self.loader(
            dataset, idx=[0, 1], num_workers=1, graph_limits=self.loader(dataset).graph_limits
        )
        with self.assertRaisesRegex(DataLoaderWorkerError, "IndexError"):
            energies(loader)

    def test_hdf5_offsets_and_auxiliary_labels(self):
        path = self.root / "molecules.h5"
        with h5py.File(path, "w") as f:
            f["structure_ptr"] = [0, 2, 5]
            f["atomic_numbers"] = [1, 1, 1, 8, 1]
            f["positions"] = np.vstack([frame(0).positions, frame(1, "HOH").positions])
            f["forces"] = np.arange(15).reshape(5, 3)
            f["energy"] = [-1.0, -2.0]
            f["dipole"] = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]
            f["charge"] = [np.nan, -1.0]
            f["multiplicity"] = [1, 2]
            f["hirshfeld_ratios"] = [1.0, 1.0, 0.7, 1.6, 0.7]
            f["pbc"] = np.zeros((2, 3), bool)
        dataset = FlatMolecules(path, cutoff=1.0)
        self.addCleanup(dataset.close)
        (batch,) = self.loader(dataset).start_epoch(seed=None)
        np.testing.assert_array_equal(batch["forces"][2], [6, 7, 8])
        np.testing.assert_allclose(batch["a0_ratios"][2:5], [0.7, 1.6, 0.7])
        np.testing.assert_array_equal(batch["total_charge"][:2], [0, -1])
        np.testing.assert_array_equal(batch["dipole_vec"][1], [1, 2, 3])
        self.assertEqual(batch["edge_mask_lr"].sum(), 8)
