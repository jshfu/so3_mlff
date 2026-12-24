"""ASE LMDB datasets, reopened independently by loader workers."""

from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

import ase.db

from so3_mlff.data.dataset import Dataset
from so3_mlff.utils.batch import atoms_to_jraph


class AseDBDataset(Dataset):
    def __init__(self, file_path, cutoff, cutoff_lr=None):
        self.file_path = Path(file_path)
        if not self.file_path.is_file():
            raise FileNotFoundError(self.file_path)
        self.cutoff = cutoff
        self.cutoff_lr = cutoff_lr
        self._open_db()

    def _open_db(self):
        self.db = ase.db.connect(
            self.file_path, readonly=True, use_lock_file=False, readahead=False
        )
        if all(row_id == offset for offset, row_id in enumerate(self.db.ids, 1)):
            self.db.ids = range(1, len(self.db.ids) + 1)

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["db"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open_db()

    def __len__(self):
        return len(self.db.ids)

    def get_atoms(self, idx):
        row = self.db.get(id=int(self.db.ids[idx]))
        atoms = row.toatoms()
        atoms.info.update(row.key_value_pairs)
        atoms.info.update(row.data)
        return atoms

    def get_graph(self, idx):
        return atoms_to_jraph(self.get_atoms(idx), self.cutoff, self.cutoff_lr)

    def close(self):
        self.db.close()


class ShardedASE(Dataset):
    """Concatenate ASE databases in lexicographic path order."""

    def __init__(self, directory, cutoff, *, matscipy=False):
        paths = sorted(Path(directory).rglob("*.aselmdb"))
        if not paths:
            raise FileNotFoundError(f"No ASE LMDB shards in {directory}")
        self.shards = [AseDBDataset(path, cutoff) for path in paths]
        self.offsets = list(accumulate(map(len, self.shards), initial=0))
        self.cutoff = cutoff
        self.matscipy = matscipy

    def __len__(self):
        return self.offsets[-1]

    def get_atoms(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        i = bisect_right(self.offsets, idx) - 1
        return self.shards[i].get_atoms(idx - self.offsets[i])

    def get_graph(self, idx):
        return atoms_to_jraph(
            self.get_atoms(idx), self.cutoff, electronic=True, matscipy=self.matscipy
        )

    def close(self):
        for shard in self.shards:
            shard.close()
