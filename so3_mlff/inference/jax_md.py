"""SO3Former dynamics with JAX-MD and restartable trajectories."""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import ase
import jax
import jax.numpy as jnp
import jax_md
import jaxpme
import numpy as np
from ase.units import kB

from so3_mlff.inference.md_traj import MDTrajectory


def periodic_system(
    model, params, atoms, *, precision="highest", short_capacity=1.05, cell_multiplier=1.25
):
    """Build the directed short list and, for LES, a unique-pair long list."""
    box = jnp.asarray(atoms.cell.array)
    displacement, shift = jax_md.space.periodic_general(box, fractional_coordinates=True)

    def neighbors(cutoff, fmt):
        return jax_md.partition.neighbor_list(
            displacement,
            box,
            cutoff,
            dr_threshold=0.0,
            capacity_multiplier=short_capacity if fmt == jax_md.partition.Sparse else 1.05,
            minimum_cell_size_multiplier=cell_multiplier,
            format=fmt,
            fractional_coordinates=True,
        )

    lists = neighbors(model.cutoff, jax_md.partition.Sparse)
    mesh = None
    if model.model.use_les:
        cutoff = model.model.observables[-1].cutoff_lr
        lists = (lists, neighbors(cutoff, jax_md.partition.OrderedSparse))
        mesh = jaxpme.kspace.get_kgrid_mesh(box, mesh_spacing=jnp.asarray([1.55]))
    energy = create_energy_fn(
        model,
        params,
        atoms.numbers,
        displacement,
        fractional_coordinates=True,
        mesh=mesh,
        precision=precision,
    )
    return energy, shift, lists


def create_energy_fn(
    model,
    params,
    atomic_numbers,
    displacement_fn,
    *,
    fractional_coordinates=False,
    total_charge=0.0,
    mesh=None,
    precision="default",
):
    """Adapt the molecular energy to JAX-MD's neighbor interface."""
    atomic_numbers = jnp.asarray(atomic_numbers)
    num_atoms = atomic_numbers.shape[0]

    def energy_fn(positions, neighbor, **kwargs):
        idx_i, idx_j = neighbor if mesh is None else neighbor[0]
        displacement = jax.vmap(lambda left, right: displacement_fn(left, right, **kwargs))
        vectors = displacement(positions[idx_i], positions[idx_j])
        box = kwargs.get("box")
        perturbation = kwargs.get("perturbation")
        cell = box if perturbation is None else box * perturbation
        cartesian = (
            jax_md.space.transform(cell, positions)
            if fractional_coordinates and cell is not None
            else positions
        )
        inputs = {
            "atomic_numbers": atomic_numbers,
            "positions": cartesian,
            "displacements": vectors,
            "idx_i": idx_i,
            "idx_j": idx_j,
            "edge_mask": idx_i != idx_j,
            "node_mask": jnp.ones((num_atoms,), dtype=bool),
            "graph_mask": jnp.ones((1,), dtype=bool),
            "batch_segments": jnp.zeros((num_atoms,), dtype=jnp.int32),
            "total_charge": jnp.asarray([total_charge]),
            "num_unpaired_electrons": jnp.zeros((1,)),
        }
        if cell is not None:
            inputs["cell"] = cell
        if mesh is not None:
            i, j = neighbor[1]
            inputs.update(
                idx_i_lr=i,
                idx_j_lr=j,
                edge_mask_lr=(i < num_atoms) & (j < num_atoms) & (i != j),
                displacements_lr=displacement(positions[i], positions[j]),
                lr_pair_weight=1.0,
                k_grid=mesh,
                k_smearing=jnp.asarray([2.0]),
            )
        with jax.default_matmul_precision(precision):
            return jnp.sum(model.apply(params, inputs)["energy"])

    return energy_fn


def neighbor_indices(nbrs):
    return tuple(n.idx for n in nbrs) if isinstance(nbrs, tuple) else nbrs.idx


def _update_neighbor(nbrs, position, box):
    if isinstance(nbrs, tuple):
        return tuple(_update_neighbor(n, position, box) for n in nbrs)
    arguments = {"neighbor": nbrs.idx}
    if box.ndim == 2:
        arguments["box"] = box
    updated = nbrs.update(position, **arguments)
    return replace(updated, cell_size=nbrs.cell_size)


def _allocate_neighbor(neighbor_fn, position, box, capacity):
    if isinstance(neighbor_fn, tuple):
        return tuple(_allocate_neighbor(fn, position, box, capacity) for fn in neighbor_fn)
    arguments = {"extra_capacity": capacity}
    if box.ndim == 2:
        arguments["box"] = box
    neighbors = neighbor_fn.allocate(position, **arguments)
    return replace(neighbors, cell_size=float(neighbors.cell_size))


def create_nvt_fn(
    energy_fn,
    shift,
    dt,
    kT,
    tau=None,
    chain_length=5,
    *,
    gamma=None,
    external_force=None,
):
    """Use a Langevin thermostat when a friction coefficient is supplied."""
    energy_or_force = energy_fn
    if external_force is not None:
        # AQP1's nonconservative drive acts in addition to the model and restraints.
        conservative = jax_md.quantity.canonicalize_force(energy_fn)
        drive = jax_md.quantity.canonicalize_force(external_force)

        def energy_or_force(x, **kwargs):
            return conservative(x, **kwargs) + drive(x, **kwargs)

    if gamma is None:
        init, apply = jax_md.simulate.nvt_nose_hoover(
            energy_or_force,
            shift,
            dt=dt,
            kT=kT,
            tau=tau,
            chain_length=chain_length,
        )
    else:
        init, apply = jax_md.simulate.nvt_langevin(
            energy_or_force,
            shift,
            dt=dt,
            kT=kT,
            gamma=gamma,
        )

    def step(_, packed):
        state, neighbors, box = packed
        state = apply(state, neighbor=neighbor_indices(neighbors), kT=kT, box=box)
        return state, _update_neighbor(neighbors, state.position, box), box

    return init, step


def create_npt_fn(
    energy_fn,
    shift,
    dt,
    kT,
    p,
    barostat_kwargs=None,
    thermostat_kwargs=None,
):
    init, apply = jax_md.simulate.npt_nose_hoover(
        energy_fn,
        shift,
        dt=dt,
        kT=kT,
        pressure=p,
        barostat_kwargs=barostat_kwargs,
        thermostat_kwargs=thermostat_kwargs,
    )

    def step(_, packed):
        state, neighbors, _box = packed
        state = apply(state, neighbor=neighbor_indices(neighbors), kT=kT, pressure=p)
        box = jax_md.simulate.npt_box(state)
        return state, _update_neighbor(neighbors, state.position, box), box

    return init, step


def _restart_configuration(atoms, fractional_coordinates, settings):
    return {
        **(settings or {}),
        "atom_count": len(atoms),
        "atomic_numbers_sha256": hashlib.sha256(
            np.asarray(atoms.numbers, dtype=np.int32).tobytes()
        ).hexdigest(),
        "fractional_coordinates": bool(fractional_coordinates),
    }


def _save_restart(path, state, box, completed_steps, configuration):
    leaves, _ = jax.tree.flatten(jax.device_get((state, box)))
    metadata = {
        "version": 1,
        "completed_steps": int(completed_steps),
        "configuration": configuration,
        "leaf_count": len(leaves),
    }
    payload = {"metadata": np.asarray(json.dumps(metadata, sort_keys=True))}
    payload.update({f"leaf_{i:04d}": np.asarray(value) for i, value in enumerate(leaves)})
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **payload)
    temporary.replace(path)


def _load_restart(path, template, configuration):
    template_leaves, treedef = jax.tree.flatten(template)
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata"]))
        if metadata["configuration"] != configuration:
            raise ValueError(f"MD restart configuration differs: {path}")
        if metadata["leaf_count"] != len(template_leaves):
            raise ValueError("MD integrator state structure differs")
        leaves = []
        for i, original in enumerate(template_leaves):
            value = payload[f"leaf_{i:04d}"]
            if value.shape != np.shape(original):
                raise ValueError(f"MD state shape differs at leaf {i}")
            leaves.append(jnp.asarray(value, dtype=original.dtype))
    return int(metadata["completed_steps"]), jax.tree.unflatten(treedef, leaves)


def _atoms_from_state(template_atoms, state, box, fractional_coordinates):
    atoms = template_atoms.copy()
    positions = (
        jax_md.space.transform(box, state.position) if fractional_coordinates else state.position
    )
    atoms.set_positions(np.asarray(jax.device_get(positions)))
    if hasattr(state, "velocity"):
        atoms.set_velocities(np.asarray(jax.device_get(state.velocity)))
    atoms.set_cell(np.asarray(jax.device_get(box)), scale_atoms=False)
    return atoms


def _reconcile_trajectory(trajectory, atoms, completed_steps):
    steps = np.asarray(trajectory.frames["step"][:], dtype=np.int64)
    if len(steps) > 1 and np.any(np.diff(steps) <= 0):
        raise ValueError("Trajectory steps are not strictly increasing")
    keep = int(np.searchsorted(steps, completed_steps, side="right"))
    for dataset in trajectory.frames.values():
        if dataset.shape[0] > keep:
            dataset.resize(keep, axis=0)
    if keep == 0 or steps[keep - 1] < completed_steps:
        trajectory.append_atoms(atoms, step=np.asarray(completed_steps, dtype=np.int64))
    trajectory.flush()


def run_md(
    num_steps: int,
    atoms: ase.Atoms,
    init_fn: Callable,
    step_md_fn: Callable,
    neighbor_fn: Callable,
    *,
    output_path=None,
    fractional_coordinates=True,
    step_stride: int = 100,
    rng_seed: int = 0,
    T_K: float = 300.0,
    save_every: int = 1,
    report_every: int | None = None,
    state_save_interval: int | None = None,
    resume=True,
    restart_configuration=None,
    neighbor_extra_capacity=5,
    temperature_check=True,
    max_temperature_K=1e5,
    min_temperature_K=1e-2,
):
    if num_steps < 0 or step_stride < 1 or save_every < 1:
        raise ValueError("num_steps must be nonnegative and strides positive")
    state_save_interval = state_save_interval or step_stride
    if state_save_interval < 1:
        raise ValueError("state_save_interval must be positive")
    output_path = None if output_path is None else Path(output_path)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    restart_path = None if output_path is None else output_path.with_suffix(".restart.npz")
    configuration = _restart_configuration(atoms, fractional_coordinates, restart_configuration)
    atoms = atoms.copy()
    box = jnp.asarray(atoms.cell.array)
    positions = jnp.asarray(atoms.positions)
    if fractional_coordinates:
        positions = positions @ jnp.linalg.inv(box)
        positions = positions - jnp.floor(positions)
    masses = jnp.asarray(atoms.get_masses())
    velocities = jnp.asarray(atoms.get_velocities())
    neighbors = _allocate_neighbor(neighbor_fn, positions, box, neighbor_extra_capacity)
    state = jax.jit(init_fn)(
        key=jax.random.PRNGKey(rng_seed),
        R=positions,
        box=box,
        neighbor=neighbor_indices(neighbors),
        kT=T_K * kB,
        mass=masses,
        momenta=velocities * masses[:, None],
    )
    completed_steps = 0
    if resume and restart_path is not None and restart_path.exists():
        completed_steps, (state, box) = _load_restart(
            restart_path,
            (state, box),
            configuration,
        )
        neighbors = _allocate_neighbor(neighbor_fn, state.position, box, neighbor_extra_capacity)
        print(f"Resuming MD at step {completed_steps}: {restart_path}", flush=True)
    elif output_path is not None and output_path.exists():
        raise ValueError(f"Trajectory exists without a matching restart: {output_path}")
    if completed_steps > num_steps:
        raise ValueError("MD restart exceeds the requested number of steps")
    atoms = _atoms_from_state(atoms, state, box, fractional_coordinates)
    trajectory = None
    if output_path is not None:
        if completed_steps and not output_path.exists():
            raise FileNotFoundError(f"Restart requires the matching trajectory: {output_path}")
        trajectory = MDTrajectory(output_path, atoms.numbers)
        _reconcile_trajectory(trajectory, atoms, completed_steps)
        if not completed_steps:
            _save_restart(restart_path, state, box, completed_steps, configuration)
    if completed_steps == num_steps:
        if trajectory is not None:
            trajectory.close()
        return atoms

    runners = {}
    extra_capacity = neighbor_extra_capacity
    try:
        while completed_steps < num_steps:
            block_steps = min(
                step_stride,
                state_save_interval - completed_steps % state_save_interval,
                num_steps - completed_steps,
            )
            if block_steps not in runners:

                def make_block(steps):
                    @jax.jit
                    def block(packed):
                        return jax.lax.fori_loop(0, steps, step_md_fn, packed)

                    return block

                runners[block_steps] = make_block(block_steps)
            start = time.perf_counter()
            new_state, new_neighbors, new_box = jax.block_until_ready(
                runners[block_steps]((state, neighbors, box))
            )
            lists = new_neighbors if isinstance(new_neighbors, tuple) else (new_neighbors,)
            if any(bool(jnp.any(n.did_buffer_overflow)) for n in lists):
                extra_capacity += 10
                neighbors = _allocate_neighbor(neighbor_fn, state.position, box, extra_capacity)
                print(
                    f"Reallocated neighbor list at step {completed_steps}: capacity {extra_capacity}",
                    flush=True,
                )
                continue
            state, neighbors, box = new_state, new_neighbors, new_box
            completed_steps += block_steps
            atoms = _atoms_from_state(atoms, state, box, fractional_coordinates)
            temperature = atoms.get_temperature()
            if temperature_check and (
                not np.isfinite(temperature)
                or temperature < min_temperature_K
                or temperature > max_temperature_K
            ):
                raise ValueError(
                    f"Unphysical MD temperature at step {completed_steps}: {temperature}"
                )
            if report_every != 0 and (report_every is None or completed_steps % report_every == 0):
                elapsed = (time.perf_counter() - start) / block_steps
                print(
                    f"MD step {completed_steps}/{num_steps}: {elapsed * 1000:.2f} ms/step, T={temperature:.1f} K",
                    flush=True,
                )
            if trajectory is not None and (
                completed_steps % (step_stride * save_every) == 0 or completed_steps == num_steps
            ):
                trajectory.append_atoms(atoms, step=np.asarray(completed_steps, dtype=np.int64))
            if restart_path is not None and (
                completed_steps % state_save_interval == 0 or completed_steps == num_steps
            ):
                trajectory.flush()
                _save_restart(restart_path, state, box, completed_steps, configuration)
                print(f"Saved MD state at step {completed_steps}: {restart_path}", flush=True)
    finally:
        if trajectory is not None:
            trajectory.close()
    return atoms
