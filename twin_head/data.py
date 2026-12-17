"""CSV/NPZ loading, limited-data splits and deterministic test sampling."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Record:
    number: int
    path: Path
    conditions: tuple  # L [m], fck [MN/m²], q [MN/m²], eta [0, 1]


def read_records(root: Path, domain: str):
    name, prefix = {"source": ("beams_50k", "beams"), "target": ("bridges", "bridge")}[domain]
    records = {}
    with (root / f"{name}.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            number = int(float(row["Nummer"]))
            span = float(row["Stuetzweite_[m]"]) * float(row["Felder_Anzahl_[-]"])
            conditions = (
                span,
                float(row["Betonguete_[MN/m2]"]),
                float(row["Verkehrslast_[MN/m2]"]),
                float(row["Auslastungsgrad_[v.h]"]) / 100,
            )
            path = root / name / f"{prefix}_{number}.npz"
            if number in records or not np.isfinite(conditions).all():
                raise ValueError(f"Duplicate ID or invalid conditions for {path}")
            records[number] = Record(number, path, conditions)
    return records


OOD = {
    "short": lambda length: length <= 5,
    "middle": lambda length: 5 < length < 10,
    "long": lambda length: length > 20,
}


def split_ids(records, seed, fraction=0.8, ood=None, source_size=None):
    """Return nested training subsets, keeping validation and test IDs fixed."""
    rng = np.random.RandomState(seed)
    ids = sorted(records)
    withheld = []
    if ood:
        withheld = [i for i in ids if OOD[ood](records[i].conditions[0])]
        ids = sorted(set(ids).difference(withheld))
        if not withheld:
            raise ValueError(f"No target examples in the {ood} OOD range")
    if source_size is not None and source_size != len(ids):
        if source_size > len(ids):
            raise ValueError(f"Requested {source_size} source records, found {len(ids)}")
        ids = rng.permutation(ids)[:source_size]
    order = rng.permutation(ids).tolist()
    tenth = len(order) // 10
    if not tenth or not 0 < fraction <= 0.8 or len(order) * fraction < 1:
        raise ValueError(
            "Need at least 10 records, a fraction in (0, 0.8] and a training sample"
        )
    n_train = int(len(order) * fraction)
    return {
        "train": order[2 * tenth : 2 * tenth + n_train],
        "validation": order[tenth : 2 * tenth],
        "test": withheld or order[:tenth],
    }


class PointClouds(Dataset):
    def __init__(self, records, ids, points, *, fixed_seed=None):
        self.samples = [records[i] for i in ids]
        self.points = points
        self.fixed_seed = fixed_seed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record = self.samples[index]
        with np.load(record.path, allow_pickle=False) as archive:
            cloud = archive["points"]
        if cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < self.points:
            raise ValueError(f"Expected at least {self.points} XYZ points in {record.path}")
        # Training draws change on every visit, including oversampled bridges.
        seed = self.fixed_seed
        if seed is None:
            seed = np.random.randint(2**32, dtype=np.uint32)
        rng = np.random.default_rng([seed, record.number])
        indices = rng.choice(len(cloud), self.points, replace=False)
        points = torch.as_tensor(cloud[indices], dtype=torch.float32)
        return points, torch.tensor(record.conditions, dtype=torch.float32)
