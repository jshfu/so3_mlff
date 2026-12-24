"""Round-trip a small SO3krates model through the training checkpoint format."""

import json
import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp
from ase.build import molecule

from so3_mlff.inference.ase import MLFFCalculator
from so3_mlff.model import init_so3krates, load_model
from so3_mlff.predict import energy_forces, make_batch
from so3_mlff.training.train import initialize_parameters


class Checkpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.model, config = init_so3krates(
            num_layers=1,
            num_features=12,
            num_features_head=3,
            energy_regression_dim=12,
            energy_shifts={1: -1.5, 8: -4.0},
            energy_scale=2.0,
        )
        (cls.root / "hyperparameters.json").write_text(json.dumps(config))
        cls.raw = initialize_parameters(cls.model, seed=7)
        cls.ema = initialize_parameters(cls.model, seed=9)
        options = ocp.CheckpointManagerOptions(step_prefix="ckpt_epoch")
        with ocp.CheckpointManager(cls.root / "checkpoints", options=options) as manager:
            for step, ema in enumerate((cls.raw, cls.ema)):
                state = {"params": cls.raw, "ema_params": ema}
                manager.save(step, args=ocp.args.StandardSave(state))

    def test_latest_ema_matches_direct_prediction(self):
        atoms = molecule("H2O")
        batch = make_batch(atoms, self.model.cutoff)
        energy, forces = energy_forces(self.model, self.ema, batch)
        atoms.calc = MLFFCalculator.from_checkpoint(self.root)
        self.assertAlmostEqual(atoms.get_potential_energy(), float(energy[0]), places=5)
        np.testing.assert_allclose(atoms.get_forces(), forces[:-1], atol=1e-5)

    def test_select_raw_weights_or_earlier_epoch(self):
        for options in ({"use_ema_params": False}, {"ckpt_step": 0}):
            with self.subTest(options=options):
                _, params = load_model(self.root, **options)
                self.assertEqual(jax.tree.structure(params), jax.tree.structure(self.raw))
                jax.tree.map(np.testing.assert_array_equal, params, self.raw)

    def test_missing_epoch_is_not_silently_replaced(self):
        with self.assertRaisesRegex(FileNotFoundError, "step 5"):
            load_model(self.root, ckpt_step=5)
