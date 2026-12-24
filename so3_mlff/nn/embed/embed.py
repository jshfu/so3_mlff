"""Atomic species and geometric embeddings for SO3Former."""

from collections.abc import Sequence
from functools import partial

import flax.linen as nn
import jax.numpy as jnp
from jax.ops import segment_sum

from so3_mlff.utils import cutoff_fn, radial_basis_fn, spherical_basis_fn
from so3_mlff.utils.mask import safe_mask, safe_norm


class ChargeSpinEmbed(nn.Module):
    """Distribute a signed molecular quantity over atoms using SpookyNet attention."""

    num_features: int

    @nn.compact
    def __call__(self, inputs, value):
        segments = inputs["batch_segments"]
        mask = inputs["graph_mask"]
        query = nn.Embed(119, self.num_features)(inputs["atomic_numbers"])
        sign = jnp.where(value < 0, -1, 0)
        key = nn.Embed(2, self.num_features)(sign)[segments]
        vector = nn.Embed(2, self.num_features)(sign)[segments]
        score = nn.softplus((query * key).sum(-1) / jnp.sqrt(self.num_features))
        total = segment_sum(score, segments, num_segments=len(mask))
        weight = value[segments] * score / jnp.where(mask, total, 1.0)[segments]
        return Residual()(vector * weight[:, None])


class Residual(nn.Module):
    @nn.compact
    def __call__(self, x):
        hidden = x
        for i in range(2):
            hidden = nn.Dense(x.shape[-1], use_bias=False, name=f"layers_{i}")(nn.silu(hidden))
        return x + hidden


class ElectronicEmbed(nn.Module):
    num_features: int
    field: str

    @nn.compact
    def __call__(self, inputs):
        return ChargeSpinEmbed(self.num_features)(inputs, inputs[self.field])


class GeometryEmbed(nn.Module):
    degrees: Sequence[int]
    radial_basis_fn: str
    num_radial_basis_fn: int
    cutoff_fn: str
    cutoff: float

    def setup(self):
        self.ylm_fns = [spherical_basis_fn.init_sph_fn(y) for y in self.degrees]
        self.rbf_fn = getattr(radial_basis_fn, self.radial_basis_fn)(
            n_rbf=self.num_radial_basis_fn, r_cut=self.cutoff
        )
        self.cut_fn = partial(getattr(cutoff_fn, self.cutoff_fn), r_cut=self.cutoff)

    def __call__(self, inputs: dict):
        """
        Embed geometric information from the atomic positions and its neighboring atoms.
        """
        r_ij = inputs["displacements"]
        d_ij = safe_norm(r_ij, axis=-1)
        rbf_ij = self.rbf_fn(jnp.expand_dims(d_ij, axis=-1))
        cut = self.cut_fn(d_ij)
        unit_r_ij = safe_mask(
            mask=jnp.expand_dims(d_ij, axis=-1) > 0,
            operand=r_ij,
            fn=lambda y: y / jnp.expand_dims(d_ij, axis=-1),
            placeholder=0,
        )
        ylm_ij = [ylm_fn(unit_r_ij) for ylm_fn in self.ylm_fns]
        ev = None
        geometric_data = {
            "r_ij": r_ij,
            "d_ij": d_ij,
            "rbf_ij": rbf_ij,
            "cut": cut,
            "ylm_ij": ylm_ij,
            "ev": ev,
        }
        return geometric_data


class AtomTypeEmbed(nn.Module):
    num_features: int
    zmax: int = 118

    @nn.compact
    def __call__(self, inputs: dict, *args, **kwargs) -> jnp.ndarray:
        """
        Create atomic embeddings based on the atomic types.

        Args:
            inputs (Dict):
                atomic_numbers (Array): atomic types, shape: (num_nodes)
            *args (Tuple):
            **kwargs (Dict):

        Returns: Atomic embeddings, shape: (num_nodes,num_features)

        """
        atomic_numbers = inputs["atomic_numbers"]
        return nn.Embed(num_embeddings=self.zmax + 1, features=self.num_features)(atomic_numbers)
