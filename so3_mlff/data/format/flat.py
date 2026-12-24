"""Flat HDF5 molecular structures with dipole and Hirshfeld labels."""

import h5py
import jraph
import numpy as np

from so3_mlff.data.dataset import Dataset
from so3_mlff.utils.batch import compute_edges_np


class FlatMolecules(Dataset):
    def __init__(self, path, cutoff):
        self.path = path
        self.cutoff = cutoff
        self.file = h5py.File(path, "r", locking=False)
        self.arrays = {
            k: self.file[k]
            for k in (
                "structure_ptr",
                "atomic_numbers",
                "positions",
                "forces",
                "charge",
                "multiplicity",
                "energy",
                "dipole",
                "hirshfeld_ratios",
                "pbc",
            )
        }

    def __getstate__(self):
        return self.path, self.cutoff

    def __setstate__(self, state):
        self.__init__(*state)

    def __len__(self):
        return len(self.arrays["structure_ptr"]) - 1

    def close(self):
        self.file.close()

    def get_graph(self, idx):
        f = self.arrays
        if f["pbc"][idx].any():
            raise ValueError("Expected an isolated molecule")
        start, stop = f["structure_ptr"][idx : idx + 2]
        atoms = slice(start, stop)
        xyz = f["positions"][atoms].astype(np.float32)
        edges = compute_edges_np(xyz, self.cutoff)
        pairs = compute_edges_np(xyz, np.inf)
        charge = f["charge"][idx]
        graph = jraph.GraphsTuple(
            nodes={
                "atomic_numbers": f["atomic_numbers"][atoms].astype(np.int64),
                "positions": xyz,
                "forces": f["forces"][atoms].astype(np.float32),
                "a0_ratios": f["hirshfeld_ratios"][atoms].astype(np.float32),
            },
            globals={
                "energy": np.array([f["energy"][idx]], float),
                "dipole_vec": f["dipole"][idx].astype(np.float32)[None, :],
                "total_charge": np.array([charge if np.isfinite(charge) else 0], np.float32),
                "num_unpaired_electrons": np.array(
                    [max(int(f["multiplicity"][idx]) - 1, 0)], np.int16
                ),
            },
            edges={},
            senders=edges["idx_j"],
            receivers=edges["idx_i"],
            n_node=np.array([len(xyz)]),
            n_edge=np.array([len(edges["idx_i"])]),
        )
        return graph, {
            "idx_i_lr": pairs["idx_i"],
            "idx_j_lr": pairs["idx_j"],
            "n_pairs": np.array([len(pairs["idx_i"])], np.int32),
        }
