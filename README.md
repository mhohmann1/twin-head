# Twin-Head-CVAE

**[Performance-Based 3D Object Generation for Engineering under Limited Data](https://doi.org/10.1109/CAI68641.2026.11536440)**<br>
Michael Hohmann, Abdou Diasso, Alexander Windmann, Wolfgang Weber and Oliver Niggemann<br>
IEEE Conference on Artificial Intelligence (CAI), 2026

Generate 3D point clouds of concrete bridges from a requested span, concrete strength, traffic load and utilization ratio. A shared PointNet encoder learns from 50,000 beams and a limited set of bridges. Separate decoders reconstruct the two types of structure. A jointly trained surrogate estimates performance from the reconstructed geometry.

![Four generated bridge point clouds at requested spans of 5, 10, 20 and 30 metres](docs/bridges.png)

*Examples from an archived 80% training run, shown at a common scale. The labels give the requested span. See the [experiment notes](docs/experiments.md#archived-models) for the architecture of this run.*

## Get started

Run the commands from the repository root in a Python environment with Python 3.9 or newer. The core dependencies are PyTorch, NumPy and SciPy. CUDA is optional. For a GPU environment, install a compatible PyTorch build first.

```bash
python -m pip install -e .
twin-head --help
```

You can also use `python -m twin_head` in place of `twin-head`. The following CPU example builds 20 objects of each type, runs one training epoch, evaluates the checkpoint and generates four clouds. It checks the workflow. Learning realistic bridges requires a longer run.

```bash
twin-head prepare --limit 20 --output data/demo
twin-head train --device cpu --data data/demo --output runs/demo \
  --epochs 1 --points 128 --batch-size 4 --target-fraction 0.1
twin-head evaluate runs/demo/best.pt --device cpu --data data/demo --emd
twin-head generate runs/demo/best.pt --device cpu --span 5 10 20 30 \
  --output runs/demo/bridges.npz
```

Choose a fresh output directory or filename for each run. Each training directory contains the best validation checkpoint, `config.json`, `splits.json` and per-epoch metrics in `history.csv`.

## Train with the full datasets

The [parameter tables and deterministic sampler](data/README.md) reproduce all 60,000 original point clouds locally. Allow about 7 GiB for the compressed files. If you already have the CSV and NPZ datasets, skip preparation and pass their root with `--data PATH` to training and evaluation.

```bash
twin-head prepare
twin-head train --target-fraction 0.01 --output runs/twin-1 --workers 4
twin-head evaluate runs/twin-1/best.pt --output runs/twin-1/reconstruction.npz
```

This trains on 40,000 beams and 100 bridges with 2,048 raw XYZ points per cloud. Change `--target-fraction` to `0.1` or `0.8` for 1,000 or 8,000 bridges. The validation and test sets stay fixed.

## Generate bridges

```bash
twin-head generate runs/twin-1/best.pt --span 5 10 20 30 --count 4 \
  --strength 40 --load 0.05 --utilization 0.5 --output runs/twin-1/bridges.npz
```

The file contains 16 samples in this example. The `points` array has shape `(16, 2048, 3)` in metres. Each row of `conditions` contains `[L, fck, q, eta]` in the same order as the paper. Add `--refine-steps 50` to optimize each latent vector against the joint surrogate.

To plot the first sample for each requested span, install the plotting extra.

```bash
python -m pip install -e '.[plot]'
python examples/plot.py runs/twin-1/bridges.npz runs/twin-1/bridges.png
```

Generated geometry and predicted performance are research outputs. The model does not verify structural safety.

## Reproduce the experiments

- [Data, units, sampling and reference checksums](data/README.md)
- [Training protocol, CVAE and transfer baselines, OOD splits and ablations](docs/experiments.md)
- [Reconstruction metrics and independent evaluation of generated spans](docs/experiments.md#evaluate-generation)

Run `python -m unittest discover -s tests -v` for the CPU tests. They cover the data generator, split membership, loss gradients, model variants, checkpoint loading and inference.

## Citation and license

Please cite the [conference paper](https://doi.org/10.1109/CAI68641.2026.11536440) when using the code or datasets. Machine-readable citation details are in [CITATION.cff](CITATION.cff). The code is distributed under the [MIT license](LICENSE).
