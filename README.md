# SO3-MLFF

This repository contains our JAX implementations of [SO3krates](so3_mlff/model/so3krates.py)
and [SO3Former](so3_mlff/model/so3former.py). We use the same [training code](so3_mlff/training/train.py)
for both force fields. For molecular dynamics, we provide an [ASE calculator](so3_mlff/inference/ase.py)
and [JAX-MD routines](so3_mlff/inference/jax_md.py) for periodic NVT and NPT simulations.

## Installation

We use Python 3.12 and [uv](https://docs.astral.sh/uv/). For NVIDIA GPUs:

```bash
git clone https://github.com/jshfu/so3_mlff.git
cd so3_mlff
uv sync --extra cuda
source .venv/bin/activate
```

With pip, use `python -m pip install -e ".[cuda]"` in a Python 3.12 environment.
For CPU only, use `uv sync` or `python -m pip install -e .`.

## Examples

### Training on H₂

For a small training set with known energies and forces, we use a Morse
potential for H₂. [dataset.py](examples/dataset.py) samples 256 bond lengths
between 0.58 and 1.15 Å and writes `outputs/h2.extxyz`.

```bash
python -m examples.dataset
python -m examples.train --model so3former
python -m examples.train --model so3krates
```

[train.py](examples/train.py) fits each model to the same 224 structures and
reports the force MAE on the remaining 32 after each epoch. The checkpoints
are in `outputs/so3former/` and `outputs/so3krates/`. Repeating a training
command resumes from the last checkpoint.

For your own data, the extended XYZ file should contain isolated molecules
with positions in Å, total energies in eV and forces in eV/Å.

```bash
python -m examples.train --xyz molecules.extxyz --epochs 100 --output outputs/my-fit
```

The random split in `train.py` is specific to this example. For MD data,
we recommend keeping frames from the same trajectory in the same split.

### Energies and forces

[predict.py](examples/predict.py) prints the predicted and analytic energies
and forces side by side. Since the two atoms stay within the cutoff, we can
reuse the same neighbor list for the entire bond scan.

```bash
python -m examples.predict outputs/so3former
```

In ASE, the same calculation at a bond length of 0.80 Å looks like this:

```python
from ase import Atoms
from so3_mlff.inference.ase import MLFFCalculator

atoms = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])
atoms.calc = MLFFCalculator.from_checkpoint("outputs/so3former")
print(atoms.get_potential_energy())  # eV
print(atoms.get_forces())            # eV/Å, shape (2, 3)
```

By default, the calculator uses the exponential moving average of the weights
from the latest checkpoint.

### Molecular dynamics

[md.py](examples/md.py) starts from the same stretched geometry with both
atoms at rest. It uses velocity Verlet with a time step of 0.1 fs and writes
the 10 fs trajectory to `outputs/h2.traj`.

```bash
python -m examples.md outputs/so3krates
```

The bond length oscillates around 0.74 Å. The script prints the total energy
alongside the bond length so you can check energy conservation.

## Data loading

The dataset builds one graph per molecule. [DataLoader](so3_mlff/data/loader.py)
packs several graphs into a batch and pads it to a fixed shape for JAX.
For the H₂ data:

```python
from so3_mlff.data.format.ase_xyz import AseXYZDataset
from so3_mlff.data.loader import DataLoader
from so3_mlff.utils.batch import graph_to_batch_fn

dataset = AseXYZDataset("outputs/h2.extxyz", cutoff=5.0)
loader = DataLoader(
    dataset, batch_size=32, num_workers=0,
    reserve_padding_graph=True, graph_to_batch_fn=graph_to_batch_fn,
)
batch = next(iter(loader.start_epoch(seed=0)))
print(batch["positions"].shape, batch["graph_mask"].sum())
```

The extra graph holds the padding atoms. `graph_mask` selects the real
molecules, and `node_mask` selects their atoms. Use the same cutoff as the model.

All four readers expect nonperiodic structures:

- [AseXYZDataset](so3_mlff/data/format/ase_xyz.py) keeps the entire XYZ file in memory.
- [AseDBDataset](so3_mlff/data/format/ase_db.py) reads structures on demand from
  an ASE LMDB file. With `num_workers > 0`, each worker opens its own handle.
- [ShardedASE](so3_mlff/data/format/ase_db.py) treats a directory of `*.aselmdb`
  files as one dataset, ordered by path. We use it for molecules with charge
  and spin labels.
- [FlatMolecules](so3_mlff/data/format/flat.py) reads a flat HDF5 file with
  `structure_ptr` offsets. It expects dipoles and Hirshfeld ratios in addition
  to energies, forces, charges, multiplicities and PBC flags.

For large absolute energies, [ResidualEnergyDataset](so3_mlff/data/dataset.py)
subtracts atomic reference energies in float64 before the batch is cast to float32.

## Tests

```bash
JAX_PLATFORMS=cpu python -m unittest discover -s tests -v
```

## Citation

For SO3Former and the tensor-attention stack (TAS), please cite
[Futterer et al. (2026)](https://arxiv.org/abs/2612.37931).

```bibtex
@misc{futterer2026atomwise,
  title={Atom-Wise Capacity Scaling Shifts the Accuracy--Cost Frontier for Machine Learning Force Fields},
  author={Futterer, Joshua and Maeß, Johannes and Frank, J. Thorben and Müller, Klaus-Robert and Wenzel, Wolfgang and Chmiela, Stefan},
  year={2026},
  eprint={2612.37931},
  archivePrefix={arXiv},
  primaryClass={physics.chem-ph}
}
```

For SO3krates, please cite [Frank et al. (2024)](https://doi.org/10.1038/s41467-024-50620-6).

```bibtex
@article{frank2024euclidean,
  title={A Euclidean transformer for fast and stable machine learned force fields},
  author={Frank, Thorben and Unke, Oliver and M{\"u}ller, Klaus-Robert and Chmiela, Stefan},
  journal={Nature Communications},
  volume={15},
  number={1},
  pages={6539},
  year={2024}
}
```

## License

[MIT](LICENSE). The masking utilities adapt [MLFF](https://github.com/thorben-frank/mlff)
by J. Thorben Frank. The long-range batcher adapts
[SO3LR](https://github.com/general-molecular-simulations/so3lr)
under its [MIT license](licenses/SO3LR-MIT).
