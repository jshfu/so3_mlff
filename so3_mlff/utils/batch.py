"""Nonperiodic MLFF graphs and SO3LR's long-range Jraph batcher."""

# Batching adapted from SO3LR, Copyright (c) 2024 Thorben Frank, Adil Kabylda (MIT).

import jraph
import numpy as np


def compute_edges_np(positions, cutoff: float):
    num_atoms = positions.shape[0]
    if np.isinf(cutoff):
        # Explicit all-pairs path used by finite-system LES.  It avoids both
        # a quadratic distance calculation and neighbour-list backends that
        # reject an infinite cutoff.
        senders, receivers = np.where(~np.eye(num_atoms, dtype=np.bool_))
        return {
            "idx_i": receivers.astype(np.int32),
            "idx_j": senders.astype(np.int32),
        }
    displacements = positions[None, :, :] - positions[:, None, :]
    distances = np.linalg.norm(displacements, axis=-1)
    mask = ~np.eye(num_atoms, dtype=np.bool_)  # get rid of self interactions
    keep_edges = np.where((distances < cutoff) & mask)
    senders = keep_edges[0].astype(np.int32)
    receivers = keep_edges[1].astype(np.int32)
    return {"idx_i": receivers, "idx_j": senders}


def atoms_to_jraph(mol, cutoff, cutoff_lr=None, *, electronic=False, matscipy=False):
    """Build the directed MLFF graph for a single isolated ASE structure."""
    if mol.pbc.any():
        raise ValueError("This dataset reader requires isolated molecules")
    positions = mol.get_positions()
    if matscipy:
        from matscipy.neighbours import neighbour_list

        try:
            i, j = neighbour_list("ij", positions=positions, cutoff=cutoff)
            edges = {"idx_i": i, "idx_j": j}
        except np.linalg.LinAlgError:
            edges = compute_edges_np(positions, cutoff)
    else:
        edges = compute_edges_np(positions, cutoff)
    labels = {"energy": np.asarray(mol.get_potential_energy()).reshape(-1)}
    if electronic:
        labels["total_charge"] = np.asarray(mol.info.get("charge", 0), np.int16).reshape(1)
        spin = mol.info.get("multiplicity", mol.info.get("spin", 1))
        labels["num_unpaired_electrons"] = np.asarray(spin, np.int16).reshape(1) - 1
    graph = jraph.GraphsTuple(
        nodes={
            "atomic_numbers": mol.get_atomic_numbers(),
            "positions": positions,
            "forces": mol.get_forces(),
        },
        edges={},
        senders=edges["idx_j"],
        receivers=edges["idx_i"],
        n_node=np.array([len(mol)]),
        n_edge=np.array([len(edges["idx_i"])]),
        globals=labels,
    )
    lr_data = None
    if cutoff_lr is not None:
        pairs = compute_edges_np(positions, cutoff_lr)
        lr_data = {
            "idx_i_lr": pairs["idx_i"],
            "idx_j_lr": pairs["idx_j"],
            "n_pairs": np.asarray([len(pairs["idx_i"])], dtype=np.int32),
        }
    return graph, lr_data


def graph_to_batch_fn(graph):
    """MLFF host preprocessing for padded molecular graphs."""
    n_node = np.asarray(graph.n_node)
    n_edge = np.asarray(graph.n_edge)
    first_padding = len(n_node) - int(np.argmin(n_node[::-1] == 0)) - 1
    batch = {
        "positions": graph.nodes["positions"].astype(np.float32),
        "atomic_numbers": graph.nodes["atomic_numbers"].astype(np.int32),
        "forces": graph.nodes["forces"].astype(np.float32),
        "energy": graph.globals["energy"].astype(np.float32),
        "idx_i": graph.receivers,
        "idx_j": graph.senders,
        "num_nodes": n_node.astype(np.int32),
        "num_edges": n_edge.astype(np.int32),
        "graph_mask": np.arange(len(n_node)) < first_padding,
        "node_mask": np.arange(n_node.sum()) < n_node[:first_padding].sum(),
        "edge_mask": np.arange(n_edge.sum()) < n_edge[:first_padding].sum(),
        "batch_segments": np.repeat(np.arange(len(n_node), dtype=np.int32), n_node),
    }
    for key in ("total_charge", "num_unpaired_electrons", "dipole_vec", "dataset_id"):
        if key in graph.globals:
            batch[key] = graph.globals[key]
    if "a0_ratios" in graph.nodes:
        batch["a0_ratios"] = graph.nodes["a0_ratios"]
    lr = graph.globals["lr_data"]
    if len(lr["idx_i_lr"]):
        batch.update(
            idx_i_lr=lr["idx_i_lr"],
            idx_j_lr=lr["idx_j_lr"],
            edge_mask_lr=lr["idx_i_lr"] != lr["idx_j_lr"],
        )
    return batch


def dynamically_batch_with_lr(
    data_iterator,
    n_node: int,
    n_edge: int,
    n_graph: int,
    n_pairs: int,
):
    """Batch graphs + long-range data respecting both budgets.

    Args:
        data_iterator: Iterator yielding (graph, lr_data) tuples,
            where graph is a jraph.GraphsTuple and lr_data is a dict
            with keys 'idx_i_lr', 'idx_j_lr', 'n_pairs'.
        n_node: Maximum number of nodes in a batch (including padding graph).
        n_edge: Maximum number of edges in a batch.
        n_graph: Maximum number of graphs in a batch (including padding graph).
        n_pairs: Maximum number of long-range pairs in a batch.

    Yields:
        (padded_graph, lr_batch_dict) tuples with fixed sizes.
    """
    # Fast path: no LR budget — use native jraph batching.
    if n_pairs == 0:
        empty_lr = {
            "idx_i_lr": np.array([], dtype=np.int32),
            "idx_j_lr": np.array([], dtype=np.int32),
        }
        graphs_only = [g for g, _ in data_iterator]
        for batched in jraph.dynamically_batch(
            iter(graphs_only), n_node=n_node, n_edge=n_edge, n_graph=n_graph
        ):
            yield batched, empty_lr
        return

    accumulated = []
    acc_nodes = 0
    acc_edges = 0
    acc_graphs = 0
    acc_pairs = 0

    for graph, lr_data in data_iterator:
        elem_nodes = int(np.sum(graph.n_node))
        elem_edges = int(np.sum(graph.n_edge))
        elem_pairs = int(lr_data["n_pairs"][0])
        elem_graphs = len(graph.n_node)

        if not accumulated:
            accumulated = [(graph, lr_data)]
            acc_nodes = elem_nodes
            acc_edges = elem_edges
            acc_graphs = elem_graphs
            acc_pairs = elem_pairs
            continue

        # Check if adding this element would exceed any budget.
        if (
            acc_graphs + elem_graphs > n_graph - 1
            or acc_nodes + elem_nodes > n_node - 1
            or acc_edges + elem_edges > n_edge
            or acc_pairs + elem_pairs > n_pairs
        ):
            yield _finalize_batch(accumulated, n_node, n_edge, n_graph, n_pairs)
            accumulated = [(graph, lr_data)]
            acc_nodes = elem_nodes
            acc_edges = elem_edges
            acc_graphs = elem_graphs
            acc_pairs = elem_pairs
        else:
            accumulated.append((graph, lr_data))
            acc_nodes += elem_nodes
            acc_edges += elem_edges
            acc_graphs += elem_graphs
            acc_pairs += elem_pairs

    if accumulated:
        yield _finalize_batch(accumulated, n_node, n_edge, n_graph, n_pairs)


def _finalize_batch(items, n_node, n_edge, n_graph, n_pairs):
    """Batch main graph and manually concatenate/offset/pad LR indices."""
    graphs = [g for g, _ in items]
    lr_datas = [lr for _, lr in items]

    # Use jraph's dynamic batcher instead of jraph.batch + pad_with_graphs.
    # The latter performs many small JAX concatenations and can spend seconds
    # compiling when called from the Python dataloader.
    batched_graph = next(
        jraph.dynamically_batch(
            iter(graphs),
            n_node=n_node,
            n_edge=n_edge,
            n_graph=n_graph,
        )
    )

    # Manually concatenate + offset LR indices
    node_cumsum = np.cumsum([0] + [int(np.sum(g.n_node)) for g in graphs[:-1]])
    lr_i_parts = [lr["idx_i_lr"] + offset for lr, offset in zip(lr_datas, node_cumsum)]
    lr_j_parts = [lr["idx_j_lr"] + offset for lr, offset in zip(lr_datas, node_cumsum)]

    all_lr_i = np.concatenate(lr_i_parts) if lr_i_parts else np.array([], dtype=np.int32)
    all_lr_j = np.concatenate(lr_j_parts) if lr_j_parts else np.array([], dtype=np.int32)

    if len(all_lr_i) > n_pairs:
        raise RuntimeError(
            f"Batch has {len(all_lr_i)} LR pairs but n_pairs budget is {n_pairs}. "
            f"Increase batch_max_num_pairs."
        )

    # Pad to fixed n_pairs length, pointing to the padding node (n_node - 1)
    # so that padded pairs have zero contribution (same as jraph.pad_with_graphs)
    pad_len = n_pairs - len(all_lr_i)
    pad_idx = n_node - 1
    padded_lr_i = np.pad(all_lr_i, (0, pad_len), constant_values=pad_idx).astype(np.int32)
    padded_lr_j = np.pad(all_lr_j, (0, pad_len), constant_values=pad_idx).astype(np.int32)

    return batched_graph, {"idx_i_lr": padded_lr_i, "idx_j_lr": padded_lr_j}


def accumulate_batch(data_iterator, graph_limits):
    data_items = list(data_iterator)
    has_long_range_data = any(lr_data is not None for _, lr_data in data_items)

    batch_iterator = dynamically_batch_with_lr(
        data_items,
        n_node=graph_limits["n_node"],
        n_edge=graph_limits["n_edge"],
        # Use short-range batching when no graph has long-range pairs.
        n_pairs=graph_limits["n_pairs"] if has_long_range_data else 0,
        n_graph=graph_limits["n_graph"],
    )

    # Get one batch
    next_batch, next_batch_lr = next(batch_iterator)

    next_batch.globals["lr_data"] = next_batch_lr
    num_padded = np.argmin(next_batch.n_node[::-1] == 0) + 1

    num_samples = next_batch.n_node.shape[0] - num_padded

    return next_batch, num_samples
