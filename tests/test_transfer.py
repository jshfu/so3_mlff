"""Small CPU checks of graph weighting and missing molecular labels."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from so3_mlff.training.train import transfer_loss


class TransferLoss(unittest.TestCase):
    def test_graph_means_and_masks(self):
        # Two molecules of different sizes and one padding atom. Only molecule
        # one has a dipole; only molecule two has Hirshfeld labels.
        batch = {
            "graph_mask": jnp.array([True, True, False]),
            "node_mask": jnp.array([True, True, True, False]),
            "num_nodes": jnp.array([2, 1, 1]),
            "batch_segments": jnp.array([0, 0, 1, 2]),
            "forces": jnp.zeros((4, 3)),
            "a0_ratios": jnp.array([np.nan, np.nan, 1.0, 9.0]),
            "dipole_vec": jnp.array([[2.0, 2.0, 2.0], [np.nan] * 3, [9.0] * 3]),
        }
        outputs = {"dipole_vec": jnp.zeros((3, 3)), "a0_ratios": jnp.array([5.0, 5.0, 3.0, 5.0])}
        forces = jnp.repeat(jnp.array([1.0, 1.0, 3.0, 9.0])[:, None], 3, axis=1)
        recipe = {"force_weight": 10.0, "dipole_weight": 1.0, "hirshfeld_weight": 1.0}
        loss, grad = jax.value_and_grad(transfer_loss)(outputs, forces, batch, recipe)
        self.assertAlmostEqual(float(loss), 10 * (1 + 9) / 2 + 1 + 4)
        np.testing.assert_array_equal(grad["a0_ratios"], [0.0, 0.0, 4.0, 0.0])
        np.testing.assert_array_equal(grad["dipole_vec"][1:], 0.0)
