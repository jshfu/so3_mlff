"""ASE XYZ reader for the independent test subsets."""

import ase.io

from so3_mlff.data.dataset import Dataset
from so3_mlff.utils.batch import atoms_to_jraph


class AseXYZDataset(Dataset):
    def __init__(self, file_path, cutoff, cutoff_lr=None):
        self.structures = ase.io.read(file_path, index=":")
        self.cutoff = cutoff
        self.cutoff_lr = cutoff_lr

    def __len__(self):
        return len(self.structures)

    def get_atoms(self, idx):
        return self.structures[idx]

    def get_graph(self, idx):
        return atoms_to_jraph(self.get_atoms(idx), self.cutoff, self.cutoff_lr)
