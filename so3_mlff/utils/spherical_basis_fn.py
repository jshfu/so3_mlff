"""Real spherical harmonics in SO3Former component order."""

import jax.numpy as jnp


def init_sph_fn(degree: int):
    if degree not in (1, 2, 3, 4):
        raise ValueError("Expected degree 1 through 4")

    def evaluate(vectors):
        x, y, z = jnp.split(vectors, 3, axis=-1)
        if degree == 4:
            return jnp.concatenate(
                (
                    0.75 * jnp.sqrt(35 / jnp.pi) * x * y * (x**2 - y**2),
                    0.75 * jnp.sqrt(35 / (2 * jnp.pi)) * y * (3 * x**2 - y**2) * z,
                    0.75 * jnp.sqrt(5 / jnp.pi) * x * y * (7 * z**2 - 1),
                    0.75 * jnp.sqrt(5 / (2 * jnp.pi)) * y * (7 * z**3 - 3 * z),
                    3 / 16 * jnp.sqrt(1 / jnp.pi) * (35 * z**4 - 30 * z**2 + 3),
                    0.75 * jnp.sqrt(5 / (2 * jnp.pi)) * x * (7 * z**3 - 3 * z),
                    3 / 8 * jnp.sqrt(5 / jnp.pi) * (x**2 - y**2) * (7 * z**2 - 1),
                    0.75 * jnp.sqrt(35 / (2 * jnp.pi)) * x * (x**2 - 3 * y**2) * z,
                    3
                    / 16
                    * jnp.sqrt(35 / jnp.pi)
                    * (x**2 * (x**2 - 3 * y**2) - y**2 * (3 * x**2 - y**2)),
                ),
                axis=-1,
            )
        if degree == 1:
            scale = jnp.sqrt(3 / (4 * jnp.pi))
            return jnp.concatenate((scale * y, scale * z, scale * x), axis=-1)
        if degree == 2:
            return jnp.concatenate(
                (
                    0.5 * jnp.sqrt(15 / jnp.pi) * x * y,
                    0.5 * jnp.sqrt(15 / jnp.pi) * y * z,
                    0.25 * jnp.sqrt(5 / jnp.pi) * (3 * z**2 - 1),
                    0.5 * jnp.sqrt(15 / jnp.pi) * x * z,
                    0.25 * jnp.sqrt(15 / jnp.pi) * (x**2 - y**2),
                ),
                axis=-1,
            )
        return jnp.concatenate(
            (
                0.25 * jnp.sqrt(35 / (2 * jnp.pi)) * y * (3 * x**2 - y**2),
                0.5 * jnp.sqrt(105 / jnp.pi) * x * y * z,
                0.25 * jnp.sqrt(21 / (2 * jnp.pi)) * y * (5 * z**2 - 1),
                0.25 * jnp.sqrt(7 / jnp.pi) * (5 * z**3 - 3 * z),
                0.25 * jnp.sqrt(21 / (2 * jnp.pi)) * x * (5 * z**2 - 1),
                0.25 * jnp.sqrt(105 / jnp.pi) * (x**2 - y**2) * z,
                0.25 * jnp.sqrt(35 / (2 * jnp.pi)) * x * (x**2 - 3 * y**2),
            ),
            axis=-1,
        )

    return evaluate
