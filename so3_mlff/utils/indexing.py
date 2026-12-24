from jax import lax


def gather_nbrs(x, idx, use_standard_indexing=True, indices_are_sorted=False):
    """
    Fast indexing function for JAX arrays.
    Args:
        x: JAX array to index.
        idx: Indices to select.
        use_standard_indexing: If True, use standard indexing. If False, use lax.gather for potentially better performance.
        indices_are_sorted: If using lax.gather, indicates if indices are sorted.

    Returns:
        Indexed JAX array.

    """
    if use_standard_indexing:
        return x[idx]

    offset_dims = tuple(range(1, x.ndim))
    collapsed_slice_dims = (0,)
    start_index_map = (0,)

    slice_sizes = (1,) + x.shape[1:]

    idx = idx.reshape(-1, 1)

    res = lax.gather(
        x,
        idx,
        dimension_numbers=lax.GatherDimensionNumbers(
            offset_dims=offset_dims,
            collapsed_slice_dims=collapsed_slice_dims,
            start_index_map=start_index_map,
        ),
        slice_sizes=slice_sizes,
        mode="promise_in_bounds",
        indices_are_sorted=indices_are_sorted,
    )
    return res
