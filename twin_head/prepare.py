"""Rebuild the original point arrays from the two ordered parameter tables."""

import csv
from itertools import islice
from pathlib import Path

import numpy as np


def _box(rng, low, high, count, *, pillar=False):
    """Draw two coordinates per face, in the dataset's original draw order."""
    axes = (2, 2, 0, 0, 1, 1) if pillar else (2, 2, 1, 1, 0, 0)
    points = np.empty((6, count, 3))
    for face, fixed in enumerate(axes):
        # Top, bottom, then each pair of opposite vertical faces.
        upper = face in (0, 3, 5)
        for axis in range(3):
            if axis == fixed:
                points[face, :, axis] = high[axis] if upper else low[axis]
            else:
                points[face, :, axis] = rng.uniform(low[axis], high[axis], count)
    return points.reshape(-1, 3)


def point_cloud(row, rng):
    """Sample a concrete slab, with supporting pillars for bridge records."""
    width = float(row["Querschnittbreite_[m]"])
    height = float(row["Querschnitthoehe_[m]"])
    span = float(row["Stuetzweite_[m]"])
    spans = int(float(row["Felder_Anzahl_[-]"]))
    length = span * spans
    elevation = float(row["Pfeilerhoehe_[m]"])
    parts = []

    if "Pfeilerquerschnittbreite_[m]" in row:
        total = 100_000
        breadth = float(row["Pfeilerquerschnittbreite_[m]"])
        thickness = float(row["Pfeilerquerschnitthoehe_[m]"])
        deck_volume = length * width * height
        pillar_volume = breadth * thickness * elevation * (spans + 1)
        # Preserve the volume rounding and float32 offsets of the reference arrays.
        ratio = round(round(deck_volume / (deck_volume + pillar_volume), 7), 2)
        deck_count = int(total * ratio / 6)
        pillar_count = 1 + (total - 6 * deck_count) // (6 * (spans + 1))
        thickness = float(np.float32(thickness))
        for i in range(spans + 1):
            x = min(max(i * span - thickness / 2, 0), length - thickness)
            low = (x, (width - breadth) / 2, 0)
            high = (x + thickness, (width + breadth) / 2, elevation)
            parts.append(_box(rng, low, high, pillar_count, pillar=True))
    else:
        total = 10_000
        deck_count = total // 6

    parts.append(_box(rng, (0, 0, elevation), (length, width, elevation + height), deck_count))
    points = np.vstack(parts)
    if len(points) < total:
        # The six beam faces leave four slots, filled by sampling with replacement.
        points = np.vstack((points, points[rng.choice(len(points), total - len(points))]))
    return np.round(points[:total], 2)


def prepare(parameters: Path, output: Path, limit=None):
    """Write a new dataset without modifying any existing point clouds."""
    domains = (("beams_50k", "beams"), ("bridges", "bridge"))
    for name, _ in domains:
        if not (parameters / f"{name}.csv").is_file():
            raise FileNotFoundError(f"Missing {parameters / name}.csv, check --parameters")
    output.mkdir(parents=True, exist_ok=False)
    for name, prefix in domains:
        directory = output / name
        directory.mkdir()
        # A separate, continuous MT19937 stream for each CSV, in row order.
        rng = np.random.RandomState(42)
        with (parameters / f"{name}.csv").open(newline="") as src, (
            output / f"{name}.csv"
        ).open("w", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for index, row in enumerate(islice(reader, limit), 1):
                number = int(float(row["Nummer"]))
                path = directory / f"{prefix}_{number}.npz"
                np.savez_compressed(path, points=point_cloud(row, rng))
                writer.writerow(row)
                if index % 1000 == 0:
                    print(f"{name}  {index:,} clouds", flush=True)
        print(f"Prepared {directory}")
