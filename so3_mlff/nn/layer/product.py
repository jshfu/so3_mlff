"""Symmetric SO(3) tensor product in the real, m-ordered basis."""

from functools import cache

import e3x
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


# Exchanging the inputs adds no independent channel. Antisymmetric
# contractions of a degree with itself vanish identically.
@cache
def paths(degrees, natural=False):
    return tuple(
        (a, b, c)
        for a in degrees
        for b in degrees
        for c in degrees
        if a <= b
        and b - a <= c <= a + b
        and (a != b or c % 2 == 0)
        and (not natural or (a + b + c) % 2 == 0)
    )


@cache
def coupling(a, b, c):
    with jax.ensure_compile_time_eval():
        return np.asarray(
            e3x.so3.clebsch_gordan_for_degrees(a, b, c, cartesian_order=False)
        )


@cache
def polynomial(degrees, width, natural):
    """Pack the same paths for the CUDA kernel, sharing both feature operands."""
    import cuequivariance as cue

    tp = cue.SegmentedTensorProduct.from_subscripts("zu,iu,ju,ku+zijk")
    for degree in degrees:
        for operand in (1, 2, 3):
            tp.add_segment(operand, (2 * degree + 1, width))
    for a, b, c in paths(degrees, natural):
        tp.add_path(
            tp.add_segment(0, (1, width)),
            degrees.index(a),
            degrees.index(b),
            degrees.index(c),
            c=coupling(a, b, c)[None],
        )
    tp = tp.flatten_modes("zijk")
    return cue.SegmentedPolynomial(
        tp.operands[:2], tp.operands[-1:], [((0, 1, 1, 2), tp)]
    )


def product(degrees, blocks, weights, natural=False):
    if jax.default_backend() == "gpu":
        import cuequivariance_jax as cuex

        n, _, width = blocks[0].shape
        features = jnp.concatenate(blocks, axis=1).reshape(n, -1)
        (result,) = cuex.segmented_polynomial(
            polynomial(degrees, width, natural),
            [weights.reshape(1, -1), features],
            [jax.ShapeDtypeStruct(features.shape, features.dtype)],
            method="uniform_1d",
            options={"math_dtype": "float32"},
        )
        ends = np.cumsum([2 * degree + 1 for degree in degrees])
        return jnp.split(result.reshape(n, -1, width), ends[:-1], axis=1)

    inputs = dict(zip(degrees, blocks, strict=True))
    outputs = {k: jnp.zeros_like(b) for k, b in inputs.items()}
    for weight, (a, b, c) in zip(weights, paths(degrees, natural), strict=True):
        outputs[c] += weight * jnp.einsum(
            "nik,njk,ijm->nmk", inputs[a], inputs[b], coupling(a, b, c)
        )
    return list(outputs.values())


class SimpleEquivariantBilinearTensorProduct(nn.Module):
    """Project to a common width, couple, mix and gate, then add a residual."""

    degrees: tuple
    width: int
    channel_mix_before_gate: bool
    stages: int = 1
    residual: bool = True
    natural: bool = False

    @nn.compact
    def __call__(self, x, angular, scalar_only=False):
        for index in range(self.stages):
            prefix = "" if index == 0 else f"stage_{index}_"
            x, angular = self.stage(
                x, angular, scalar_only and index == self.stages - 1, prefix
            )
        return x, angular

    def stage(self, x, angular, scalar_only, prefix):
        blocks = [x[:, None], *angular]
        degrees = (0, *self.degrees)
        contractions = paths(degrees, self.natural)
        hidden = [
            nn.Dense(self.width, use_bias=False, name=f"{prefix}input_projection_l{k}")(
                b
            )
            for k, b in zip(degrees, blocks, strict=True)
        ]

        def initialize(key, shape):
            counts = np.bincount([c for _, _, c in contractions])
            scales = jnp.array(
                [counts[c] ** -0.5 for _, _, c in contractions], dtype=jnp.float32
            )
            return jax.random.normal(key, shape, dtype=jnp.float32) * scales[:, None]

        weights = self.param(
            prefix + "path_weights", initialize, (len(contractions), self.width)
        )
        gate = nn.sigmoid(
            nn.Dense(
                self.width,
                use_bias=False,
                kernel_init=nn.initializers.normal(),
                name=prefix + "scalar_gate",
            )(hidden[0])
        )
        outputs = []
        for k, block, value in zip(
            degrees,
            blocks,
            product(degrees, hidden, weights, self.natural),
            strict=True,
        ):
            if self.channel_mix_before_gate:
                value = nn.Dense(
                    self.width, use_bias=False, name=f"{prefix}product_channel_mix_l{k}"
                )(value)
            value *= gate
            if k == 0:
                value += hidden[0] * nn.silu(hidden[0])
            elif scalar_only:
                continue
            update = nn.Dense(
                block.shape[-1],
                use_bias=False,
                kernel_init=nn.initializers.xavier_uniform(),
                name=f"{prefix}output_projection_l{k}",
            )(value)
            outputs.append(block + update if self.residual else update)
        return outputs[0][:, 0], None if scalar_only else outputs[1:]


class TensorProductRefinement(nn.Module):
    """Gated tensor couplings without an intervening self-interaction."""

    degrees: tuple
    width: int
    mix: bool
    stages: int

    @nn.compact
    def __call__(self, x, ev, scalar_only):
        return SimpleEquivariantBilinearTensorProduct(
            self.degrees,
            self.width,
            self.mix,
            stages=self.stages,
            residual=False,
            name="simple",
        )(x, ev, scalar_only)
