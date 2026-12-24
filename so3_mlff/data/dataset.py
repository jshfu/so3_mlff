from abc import ABC, abstractmethod

import jraph
import numpy as np

type GraphSample = tuple[jraph.GraphsTuple, dict[str, np.ndarray] | None]


class Dataset(ABC):
    """Abstract base class for graph datasets.

    Concrete datasets must implement ``__len__`` and ``get_graph``.
    ``__getitem__`` is provided for convenience and simply forwards to
    :meth:`get_graph`.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return the total number of graphs in the dataset."""

    @abstractmethod
    def get_graph(self, idx: int) -> GraphSample:
        """Return the graph and optional long-range pairs at a given index."""

    def __getitem__(self, idx: int) -> GraphSample:
        return self.get_graph(idx)

    def close(self):
        """Close any open resources associated with the dataset, if necessary."""


class ResidualEnergyDataset(Dataset):
    """Subtract fixed references on the host before device/FP32 conversion.

    Wrap a dataset with absolute, float64 energy labels. Graphs are copied so
    cached source graphs remain absolute across repeated reads.
    """

    def __init__(self, dataset, energy_shifts):
        self.dataset = dataset
        self.energy_shifts = {int(z): float(e) for z, e in energy_shifts.items()}

    def __len__(self):
        return len(self.dataset)

    def get_graph(self, idx):
        graph, lr_data = self.dataset.get_graph(idx)
        energy = np.asarray(graph.globals["energy"])
        if energy.dtype != np.float64:
            raise ValueError("Residual energy labels require original float64 energies")
        species, counts = np.unique(graph.nodes["atomic_numbers"], return_counts=True)
        reference = np.sum(
            np.array([self.energy_shifts[int(z)] for z in species], dtype=np.float64) * counts
        )
        globals_dict = dict(graph.globals, energy=energy - reference)
        return graph._replace(globals=globals_dict), lr_data

    def get_atoms(self, idx):
        return self.dataset.get_atoms(idx)

    def close(self):
        self.dataset.close()
