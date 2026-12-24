"""Append periodic ASE frames to the paper's HDF5 trajectory layout."""

import h5py
import numpy as np


class MDTrajectory:
    def __init__(self, path, numbers):
        self.file = h5py.File(path, "a")
        self.frames = self.file.require_group("traj/frames")
        static = self.file.require_group("traj/static")
        if "atomic_numbers" not in static:
            static["atomic_numbers"] = numbers
            for name in ("positions", "velocities"):
                self.create_field(name, (len(numbers), 3), np.float32)
            self.create_field("cell", (3, 3), np.float32)
            self.create_field("step", (), np.int64)
        elif not np.array_equal(numbers, static["atomic_numbers"][:]):
            self.close()
            raise ValueError("Atomic numbers differ from the saved trajectory")

    def create_field(self, name, shape, dtype):
        self.frames.create_dataset(
            name, shape=(0, *shape), maxshape=(None, *shape), chunks=(1, *shape), dtype=dtype
        )

    def append_atoms(self, atoms, step):
        index = len(self.frames["step"])
        for key, value in (
            ("positions", atoms.positions),
            ("velocities", atoms.get_velocities()),
            ("cell", atoms.cell.array),
            ("step", step),
        ):
            self.frames[key].resize(index + 1, axis=0)
            self.frames[key][index] = value

    def flush(self):
        self.file.flush()

    def close(self):
        self.file.close()
