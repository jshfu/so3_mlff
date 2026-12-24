import flax.struct
import jax
import jax.numpy as jnp


@flax.struct.dataclass
class SplineSettings:
    domain_start: float
    domain_end: float
    num_intervals: int
    interval_width: float


def compute_hermite_splines(domain_start, domain_end, f, num_intervals, eval_dtype=jnp.float32):
    """
    Computes the coefficients for a piecewise Hermite spline for a vector-valued function f.
    The splines are computed for all features (the output dimension of f) at once.
    f: R -> R^F
    """

    xs = jnp.linspace(domain_start, domain_end, num_intervals)

    spacing = (domain_end - domain_start) / (num_intervals - 1)

    # Vectorized evaluation of f and its derivatives for all features
    f_vals = jax.vmap(f)(xs)  # (num_points, F)

    # For f: R -> R^F, jacfwd(f)(x) is a (F, 1) matrix. Squeeze to get (F,).
    df_vals = jax.vmap(
        lambda x: jnp.squeeze(
            jax.jacfwd(f)(
                x.reshape(
                    1,
                )
            ),
            axis=-1,
        )
    )(xs)  # (num_points, F,1)

    if df_vals.shape[-2] == 1:
        df_vals = df_vals[..., 0, :]

    # Interval endpoints
    x0s = xs[:-1]
    x1s = xs[1:]

    # All y*s have shape (num_intervals, F)
    y0s = f_vals[:-1]
    y1s = f_vals[1:]
    dy0s = df_vals[:-1]
    dy1s = df_vals[1:]

    # dx needs to be reshaped for broadcasting with feature dimension
    dx = (x1s - x0s)[:, None]  # (num_intervals, 1)

    num_features = y0s.shape[1]
    x0s_b = jnp.broadcast_to(x0s[:, None], (x0s.shape[0], num_features))

    # Hermite cubic coefficients for each interval for each feature
    c0s = y0s
    c1s = dy0s
    c2s = (3 * (y1s - y0s) / dx**2) - (2 * dy0s + dy1s) / dx
    c3s = (2 * (y0s - y1s) / dx**3) + (dy0s + dy1s) / dx**2

    # Stack coefficients, result shape (num_intervals, F, 5)
    coeffs = jnp.stack([x0s_b, c0s, c1s, c2s, c3s], axis=-1)

    # Transpose to have feature dimension first: (F, num_intervals, 5 or 7)
    coeffs = jnp.transpose(coeffs, (0, 2, 1))

    settings = SplineSettings(
        domain_start=domain_start,
        domain_end=domain_end,
        num_intervals=num_intervals,
        interval_width=float(spacing),
    )
    coeffs = coeffs.astype(eval_dtype)
    return settings, coeffs


def eval_splines(settings: SplineSettings, spline_params, x_query):
    domain_start = settings.domain_start
    d = settings.interval_width

    # Simple Horners scheme evaluation
    def eval_point(x):
        if domain_start is None:
            rel_pos = x / d
        else:
            rel_pos = (x - domain_start) / d

        i = rel_pos.astype(int)

        # Interval start
        x0 = spline_params[i, 0]

        # Interval coefficients
        cs = spline_params[i, 1:]

        x = x[..., None]
        t = x - x0

        val = cs[-1]
        for k in range(cs.shape[0] - 2, -1, -1):
            val = val * t + cs[k]

        return val

    return jax.vmap(eval_point)(x_query)
