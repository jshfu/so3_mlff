"""Fit SO3Former or SO3krates to an extended XYZ file with energies and forces."""

import argparse
import hashlib
from copy import copy
from pathlib import Path

import numpy as np

from examples import configure_libraries
from so3_mlff.data.format.ase_xyz import AseXYZDataset
from so3_mlff.data.loader import DataLoader, compute_dataset_scales
from so3_mlff.model import init_so3former, init_so3krates
from so3_mlff.training.train import train_model
from so3_mlff.utils.batch import graph_to_batch_fn


def split(dataset):
    """Keep the validation structures out of the training normalization."""
    order = np.random.default_rng(0).permutation(len(dataset))
    valid, train = np.split(order, [max(1, len(dataset) // 8)])
    subsets = {}
    for key, indices in (("train", train), ("valid", valid)):
        subsets[key] = copy(dataset)
        subsets[key].structures = [dataset.get_atoms(i) for i in indices]
    return subsets


def build_model(name):
    if name == "so3krates":
        return init_so3krates(
            num_layers=2,
            num_features=36,
            num_features_head=9,
            energy_regression_dim=36,
            degrees=[1, 2, 3],
        )
    return init_so3former(
        num_layers=2,
        num_features=32,
        degrees=[1, 2, 3],
        degree_dimensions=[8, 8, 4],
        geom_shift_dimensions_ev=[1, 1, 1],
        geom_shift_dimensions_ylm=[1, 1, 1],
        interaction_dimension=64,
        iv_low_rank_dimension=4,
        iv_dynamic_block_count=4,
        tp_hidden_channels=16,
        tp_symmetric=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["so3former", "so3krates"], default="so3former"
    )
    parser.add_argument("--xyz", type=Path, default=Path("outputs/h2.extxyz"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if not args.xyz.is_file() or args.epochs < 1:
        parser.error(
            "Run python -m examples.dataset or supply --xyz FILE; epochs must be positive"
        )
    configure_libraries()
    output = args.output or Path("outputs") / args.model
    model, config = build_model(args.model)
    recipe = {
        "seed": 0,
        "epochs": args.epochs,
        "batch_size": 32,
        "learning_rate": 0.001,
        "min_lr_factor": 0.05,
        "weight_decay": 0.001,
        "clip_norm": 1.0,
        "energy_weight": 0.2,
        "force_weight": 0.8,
        "stage_two": None,
        "ema_decay": 0.9,
    }
    dataset = AseXYZDataset(args.xyz, model.cutoff)
    if len(dataset) < 3:
        raise ValueError("Provide at least three labeled structures")
    subsets = split(dataset)
    loaders = {
        key: DataLoader(
            subset,
            batch_size=recipe["batch_size"],
            reserve_padding_graph=True,
            num_workers=0,
            graph_to_batch_fn=graph_to_batch_fn,
        )
        for key, subset in subsets.items()
    }
    scales = compute_dataset_scales(subsets["train"])
    if min(scales.energy_per_atom, scales.force_scale) <= 0:
        raise ValueError(
            "Training energies per atom and forces must have nonzero variance"
        )
    train_model(
        model,
        config,
        loaders,
        output,
        recipe,
        scales=scales,
        dataset_metadata={"sha256": hashlib.sha256(args.xyz.read_bytes()).hexdigest()},
    )
    print(f"Saved model: {output}")


if __name__ == "__main__":
    main()
