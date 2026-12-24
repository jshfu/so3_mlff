"""Numerical identities for a two-layer TAS model; no checkpoint or dataset needed."""

import unittest
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from ase import Atoms
from scipy.spatial.transform import Rotation

from so3_mlff.model import init_so3former
from so3_mlff.nn.layer.product import SimpleEquivariantBilinearTensorProduct
from so3_mlff.nn.layer.so3former_layer import SelfInteractionBlock
from so3_mlff.predict import energy_forces, graph, make_batch, predict
from so3_mlff.training.train import make_optimizer, training_schedule, training_step

DEFAULTS = {
    "seed": 0,
    "epochs": 300,
    "batch_size": 256,
    "learning_rate": 0.001,
    "min_lr_factor": 0.01,
    "weight_decay": 0.001,
    "clip_norm": 1.0,
    "ema_decay": 0.999,
    "energy_weight": 0.01,
    "force_weight": 0.99,
    "stage_two": None,
}

ROTATION = Rotation.from_rotvec([0.49, -0.83, 1.27]).as_matrix()


def first_step(model, params, atoms):
    """Mixed parameter/position derivatives through both TAS stages on a padded graph."""
    batch = make_batch(atoms, model.cutoff)
    batch.update(
        num_nodes=np.array([len(atoms), 1], np.int32),
        energy=np.array([-0.37, 0.0], np.float32),
        forces=np.array(
            [[0.2, 0.1, 0], [-0.2, 0, 0.1], [0, -0.1, 0], [0, 0, -0.1], [0, 0, 0]], np.float32
        ),
    )
    scales = SimpleNamespace(energy_per_atom=1.0, force_scale=1.0)
    optimizer = make_optimizer(DEFAULTS)
    step = training_step(model, optimizer, training_schedule(DEFAULTS, 951005), scales, DEFAULTS)
    _, _, state, loss, finite = step(params, params, optimizer.init(params), 0, batch)
    if not finite:
        raise FloatingPointError("Nonfinite TAS gradient")
    # First Adam moment = (1 - beta1) times the clipped parameter gradient.
    leaves = jax.tree_util.tree_flatten_with_path(state[1][0].mu)[0]
    return {"loss": np.asarray(loss), **{jax.tree_util.keystr(k): np.asarray(v) for k, v in leaves}}


class TASFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atoms = Atoms(
            "CONH",
            positions=[[0, 0, 0], [1.3, 0.2, 0], [0.2, -1.2, 0.3], [0.1, 0.2, 1.1]],
            cell=[12, 13, 14],
            pbc=True,
        )
        cls.model, _ = init_so3former(
            num_layers=2,
            num_features=16,
            degrees=(1, 2),
            degree_dimensions=(4, 4),
            geom_shift_dimensions_ev=(1, 1),
            geom_shift_dimensions_ylm=(1, 1),
            interaction_dimension=16,
            iv_dynamic_block_count=4,
            iv_low_rank_dimension=2,
            eq_low_rank_dimensions=(2, 2),
            eq_low_rank_dimensions_out=(2, 2),
            tp_hidden_channels=4,
            tp_symmetric=True,
            eq_feature_message=True,
        )
        inputs = graph(cls.atoms, cls.model.cutoff)
        cls.params = cls.model.init(jax.random.key(42), inputs)
        cls.evaluate = staticmethod(jax.jit(partial(predict, cls.model)))
        cls.base = cls.evaluate(cls.params, inputs)
        if np.linalg.norm(cls.base["forces"]) < 1e-5:
            raise AssertionError("Trivial force fixture")


class Symmetry(TASFixture):
    def test_rigid_motion_and_permutation(self):
        order = [2, 0, 3, 1]
        atoms = self.atoms[order]
        atoms.positions = atoms.positions @ ROTATION + [2, -1, 3]
        result = self.evaluate(self.params, graph(atoms, self.model.cutoff))
        for field, expected in {
            "energy": self.base["energy"],
            "forces": np.asarray(self.base["forces"])[order] @ ROTATION,
            "strain_gradient": ROTATION.T @ self.base["strain_gradient"] @ ROTATION,
        }.items():
            np.testing.assert_allclose(result[field], expected, atol=2e-5, rtol=3e-5, err_msg=field)

    def test_force_training_step(self):
        moments = first_step(self.model, self.params, self.atoms)
        loss = moments.pop("loss")
        self.assertTrue(np.isfinite(loss) and loss > 0)
        self.assertTrue(all(np.isfinite(value).all() for value in moments.values()))
        self.assertTrue(any(np.any(value) for value in moments.values()))

    def test_cutoff(self):
        # Rigidly separate two fragments so only their closest pair enters the cutoff.
        pair = Atoms("COHH", positions=[[-1.2, 0, 0], [0, 0, 0], [5, 0, 0], [5.8, 0.2, 0]])
        values = []
        for delta in (-1e-4, 1e-4):
            atoms = pair.copy()
            atoms.positions[2:, 0] += delta
            values.append(self.evaluate(self.params, graph(atoms, self.model.cutoff)))
        np.testing.assert_allclose(values[0]["energy"], values[1]["energy"], atol=2e-5)
        np.testing.assert_allclose(values[0]["forces"], values[1]["forces"], atol=1e-4)

    def test_wrapped_padded_batch(self):
        atoms = self.atoms.copy()
        atoms.positions[1] += atoms.cell[0]
        batch = make_batch(atoms, self.model.cutoff)
        self.assertTrue(batch["cell_offset"].any())
        # Two independent copies plus one padded node and masked self-edge.
        n = len(atoms)
        for k in ("positions", "atomic_numbers", "node_mask"):
            batch[k] = np.concatenate([batch[k][:-1], batch[k]])
        batch["batch_segments"] = np.repeat([0, 1, 2], [n, n, 1]).astype("i")
        batch["graph_mask"] = np.array([True, True, False])
        for k in ("idx_i", "idx_j"):
            batch[k] = np.r_[batch[k], batch[k] + n, 2 * n].astype("i")
        batch["cell_offset"] = np.vstack([batch["cell_offset"]] * 2 + [[0, 0, 0]]).astype("f")
        batch["edge_mask"] = batch["idx_i"] != batch["idx_j"]
        e, f = jax.jit(partial(energy_forces, self.model))(self.params, batch)
        np.testing.assert_allclose(e, [self.base["energy"]] * 2 + [0], atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(
            f[:-1], np.tile(self.base["forces"], (2, 1)), atol=3e-5, rtol=3e-5
        )
        np.testing.assert_array_equal(f[-1], np.zeros(3))

    def test_directional_derivatives(self):
        # Central differences of energies after rebuilding the neighbor graph.
        for field, direction in [
            ("forces", np.asarray(self.base["forces"])),
            ("strain_gradient", np.asarray(self.base["strain_gradient"])),
        ]:
            direction = direction / np.linalg.norm(direction)
            delta = direction if field == "forces" else self.atoms.positions @ direction
            h = 1e-3
            energies = []
            for sign in (-1, 1):
                atoms = self.atoms.copy()
                atoms.positions += sign * h * delta
                energies.append(
                    float(self.evaluate(self.params, graph(atoms, self.model.cutoff))["energy"])
                )
            derivative = (energies[1] - energies[0]) / (2 * h)
            expected = np.sum(direction * self.base[field]) * (-1 if field == "forces" else 1)
            np.testing.assert_allclose(derivative, expected, atol=4e-4, rtol=3e-3, err_msg=field)


class Refinement(unittest.TestCase):
    def test_vector_covariance(self):
        # Degree one transforms as a vector. Test both sides of TAS in isolation.
        rng = np.random.default_rng(42)
        x = jnp.asarray(rng.normal(size=(3, 8)), jnp.float32)
        v = jnp.asarray(rng.normal(size=(3, 3, 4)), jnp.float32)
        gtc = SimpleEquivariantBilinearTensorProduct(
            degrees=(1,), width=4, channel_mix_before_gate=True
        )
        gsa = SelfInteractionBlock(
            separate_mlps=False,
            degrees=(1,),
            degree_dimensions_out=(4,),
            iv_low_rank_dimension=2,
            iv_low_rank_dimension_out=2,
            eq_low_rank_dimensions=(2,),
            eq_low_rank_dimensions_out=(2,),
            interaction_dimension=8,
            tp_hidden_channels=None,
            tp_channel_mix_before_gate=True,
            post_tp_hidden_channels=None,
            post_tp_channel_mix_before_gate=True,
            iv_dynamic_interaction_mode="block_diagonal",
            eq_dynamic_interaction_mode="low_rank",
        )
        for block in (gtc, gsa):
            with self.subTest(block=type(block).__name__):
                params = block.init(jax.random.key(5), x, [v])
                *scalars, angular = block.apply(params, x, [v])
                *rotated, transformed = block.apply(params, x, [ROTATION @ v])
                for a, b in zip(scalars, rotated, strict=True):
                    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)
                np.testing.assert_allclose(
                    ROTATION @ angular[0], transformed[0], rtol=2e-5, atol=2e-5
                )
