# Beam and bridge datasets

The two CSV tables in [parameters](parameters/) contain the original geometry and performance parameters. Each table is sufficient to recreate its point arrays with [the sampler](../twin_head/prepare.py). Preparation uses the existing labels and does not run a structural simulation.

| Domain | Table | Objects | XYZ points per object | Total span |
|---|---|---:|---:|---:|
| Source | [beams_50k.csv](parameters/beams_50k.csv) | 50,000 | 10,000 | 4–58.5 m |
| Target | [bridges.csv](parameters/bridges.csv) | 10,000 | 100,000 | 5–30 m |

## Prepare or reuse the data

Run `twin-head prepare` from the repository root. Preparation creates the following layout under `data/full/`. Use `--limit 20 --output data/demo` to build a small prefix of each table. A new destination protects existing datasets from partial overwrites.

```text
data/full/
├── beams_50k.csv
├── beams_50k/
│   ├── beams_1.npz
│   └── …
├── bridges.csv
└── bridges/
    ├── bridge_1.npz
    └── …
```

Each NPZ contains a `points` array with three columns in metres. The loader matches the numeric suffix to the CSV column `Nummer`. Any existing root with this layout works with `--data`. For example, use `--data ../data` in a checkout alongside the original datasets.

## Conditions

| Model input | CLI flag | CSV expression | Unit |
|---|---|---|---|
| Total span L | `--span` | `Stuetzweite_[m]` × `Felder_Anzahl_[-]` | m |
| Concrete strength fck | `--strength` | `Betonguete_[MN/m2]` | MN/m² |
| Traffic load q | `--load` | `Verkehrslast_[MN/m2]` | MN/m² |
| Utilization η | `--utilization` | `Auslastungsgrad_[v.h]` ÷ 100 | ratio |

The model uses the order **[L, fck, q, η]**. Coordinates retain their absolute scale, position and orientation. Training samples 2,048 points without replacement on every visit. Validation and testing fix the subsample by seed and object ID.

The tables retain the recorded values, including differences from the ranges in Table I of the paper. For example, some single spans reach 20 m and bridge widths range from 2 to 7 m. The loader never clips the data to the printed ranges.

## Reproducibility

The sampler uses a separate NumPy MT19937 stream seeded with 42 for each table. Keep the CSV row order intact. Each slab and pillar is sampled on its six faces. Volume fractions determine the allocation between slab and pillars, and the final coordinates are rounded to centimetres.

The reconstructed arrays were compared point for point with all 60,000 reference NPZ files. The hashes below cover the concatenated arrays in numeric ID order, using C-contiguous little-endian float64 bytes. ZIP headers and compression settings do not affect these hashes.

| Domain | SHA-256 |
|---|---|
| Beams | `b26cbad3b91f9f859d16b2e6572b31685613f39fdfd94f981ac4be8052934b4f` |
| Bridges | `f77b9d474a89458717a1ac4edd565b85b63e5a0aa39b8405bebf5239caafef5f` |
