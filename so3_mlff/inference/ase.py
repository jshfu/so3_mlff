"""ASE energies and conservative forces for MLFF checkpoints."""


import jax
import jax.numpy as jnp
import jaxpme
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from matscipy.neighbours import neighbour_list

from so3_mlff.model import load_model


def _neighbors(atoms, radius):
    if radius is None:
        # Isolated LES and SO3LR use all directed pairs, even beyond the cutoff.
        i, j = np.where(~np.eye(len(atoms), dtype=bool))
        return i, j, np.zeros((len(i), 3), dtype=np.int32)
    if atoms.pbc.all():
        return neighbour_list("ijS", atoms, radius)
    # matscipy requires an invertible cell even for planar, isolated molecules.
    cell = atoms.cell.complete()
    origin = np.zeros(3)
    if not atoms.pbc.any():
        origin = atoms.positions.min(axis=0) - radius
        cell = np.diag(np.ptp(atoms.positions, axis=0) + 2 * radius)
    return neighbour_list(
        "ijS",
        positions=atoms.positions,
        cell=cell,
        cell_origin=origin,
        pbc=atoms.pbc,
        cutoff=radius,
    )


class MLFFCalculator(Calculator):
    """Attach a loaded model to ASE, or use ``from_checkpoint(directory)``.

    The skin (Å) controls neighbor-list reuse. ``capacity_multiplier`` reserves
    extra edge slots for subsequent rebuilds. Charge and spin are taken from
    ``atoms.info['charge']`` and ``atoms.info['multiplicity']`` (defaults 0, 1).
    """

    implemented_properties = ("energy", "forces")

    def __init__(self, model, params, *, skin=0.4, capacity_multiplier=1.2):
        super().__init__()
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and nonnegative")
        if not np.isfinite(capacity_multiplier) or capacity_multiplier < 1:
            raise ValueError("capacity_multiplier must be finite and at least one")
        self.skin = skin
        self.capacity_multiplier = capacity_multiplier
        self.model = model
        self.params = params
        self.cutoff = model.cutoff
        backbone = getattr(model, "model", model)
        self._canonical_edges = getattr(backbone, "canonical_edge_order", False)
        self.les = getattr(backbone, "use_les", False)
        self.so3lr = getattr(backbone, "so3lr", False)
        self.lr_cutoff = backbone.observables[-1].cutoff_lr if self.les else 12.0
        self._padding_index = getattr(model, "padding_index", 0 if self.les else None)
        self._anchor = None
        self._capacities = {}
        self._grid = None
        self._evaluate = jax.jit(self._predict)

    @classmethod
    def from_checkpoint(cls, directory, **kwargs):
        """Load a native Orbax checkpoint."""
        return cls(*load_model(directory), **kwargs)

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self.atoms is not None:
            for key in ("charge", "multiplicity", "spin"):
                if self.atoms.info.get(key) != atoms.info.get(key):
                    changes.append(key)
        return changes

    def _edges(self, atoms, cutoff, suffix):
        radius = None if cutoff is None else cutoff + self.skin
        i, j, shifts = _neighbors(atoms, radius)
        if not suffix and self._canonical_edges:
            # Keep eSEN's frame assignments independent of matscipy's bin order
            # and skin-only neighbors. Sort only on a neighbor-list rebuild.
            dx = atoms.positions[j] - atoms.positions[i]
            if atoms.pbc.any():
                dx += shifts @ atoms.cell.array
            skin_only = np.sum(dx**2, axis=1) >= cutoff**2
            order = np.lexsort((*shifts.T[::-1], j, i, skin_only))
            i, j, shifts = i[order], j[order], shifts[order]
        n = len(i)
        capacity = self._capacities.get(suffix, 0)
        if n > capacity or not capacity:
            capacity = max(1, int(np.ceil(n * self.capacity_multiplier)))
            self._capacities[suffix] = capacity
        # A separate validity mask preserves physical periodic self-images.
        return jax.device_put(
            (
                np.pad(i.astype("i"), (0, capacity - n)),
                np.pad(j.astype("i"), (0, capacity - n)),
                np.pad(shifts.astype("f"), ((0, capacity - n), (0, 0))),
                np.arange(capacity) < n,
            )
        )

    def _rebuild(self, atoms, periodic):
        self._lists = {"": self._edges(atoms, self.cutoff, "")}
        if self.les or self.so3lr:
            self._lists["_lr"] = self._edges(atoms, self.lr_cutoff if periodic else None, "_lr")
        self._anchor = atoms.positions.copy()

    def _predict(self, params, positions, numbers, cell, charge, spin, lists, grid):
        # Keep padded messages off the physical nodes, including in external
        # message-passing modules that do not consume the MLFF edge mask.
        n = len(numbers)
        pad = self._padding_index is None
        if pad:
            numbers = jnp.pad(numbers, (0, 1))
            positions = jnp.pad(positions, ((0, 1), (0, 0)))
        batch = {
            "atomic_numbers": numbers,
            "node_mask": jnp.arange(len(numbers)) < n,
            "batch_segments": (jnp.arange(len(numbers)) == n).astype(jnp.int32),
            "graph_mask": jnp.arange(1 + int(pad)) == 0,
            "total_charge": jnp.pad(charge, (0, int(pad))),
            "num_unpaired_electrons": jnp.pad(spin, (0, int(pad))),
        }
        if cell is not None:
            batch["cell"] = cell
        if grid is not None:
            batch.update(k_grid=grid, k_smearing=jnp.array([2.0], dtype=positions.dtype))

        def energy(x):
            inputs = dict(batch, positions=x)
            sentinel = n if pad else self._padding_index
            for suffix, (i, j, offsets, valid) in lists.items():
                dx = x[j] - x[i]
                if cell is not None:
                    dx += offsets @ cell
                if not suffix or cell is not None:
                    cutoff = self.lr_cutoff if suffix else self.cutoff
                    valid &= jnp.sum(dx**2, axis=-1) < cutoff**2
                inputs["idx_i" + suffix] = jnp.where(valid, i, sentinel)
                inputs["idx_j" + suffix] = jnp.where(valid, j, sentinel)
                inputs["edge_mask" + suffix] = valid
                inputs["displacements" + suffix] = jnp.where(valid[:, None], dx, 0)
                if cell is not None:
                    inputs["cell_offset" + suffix] = jnp.where(valid[:, None], offsets, 0)
            return self.model.apply(params, inputs)["energy"][0]

        value, gradient = jax.value_and_grad(energy)(positions)
        return value, -gradient[:n]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        atoms = self.atoms
        periodic = atoms.pbc.any()
        if self.les and periodic and not atoms.pbc.all():
            raise ValueError("LES requires either full periodicity or an isolated system")
        cell = atoms.cell.array.astype("f") if periodic else None
        changed = self._anchor is None or bool({"cell", "pbc", "numbers"} & set(system_changes))
        if changed:
            self._grid = None
            if self.les and periodic:
                self._grid = jaxpme.kspace.get_kgrid_mesh(
                    jnp.asarray(cell), mesh_spacing=jnp.asarray([1.55])
                )
        if changed or np.any(
            np.sum((atoms.positions - self._anchor) ** 2, axis=1) > (self.skin / 2) ** 2
        ):
            self._rebuild(atoms, periodic)
        charge = atoms.info.get("charge", 0)
        multiplicity = atoms.info.get("multiplicity", atoms.info.get("spin", 1))
        energy, forces = self._evaluate(
            self.params,
            atoms.positions.astype("f"),
            atoms.numbers.astype("i"),
            cell,
            np.array([charge], "i"),
            np.array([multiplicity - 1], "i"),
            self._lists,
            self._grid,
        )
        self.results = {"energy": float(energy), "forces": np.asarray(forces)}
