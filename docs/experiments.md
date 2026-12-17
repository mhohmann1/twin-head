# Experiment guide

The commands assume the [full dataset](../data/README.md) in `data/full`. All runs default to seed 42. A GPU is recommended for the full experiments. Start with the short [CPU example](../README.md#get-started) to check your installation.

## Training protocol

| Component | Default |
|---|---|
| Encoder | Shared PointNet with 128 pooled features, concatenated with four conditions |
| Posterior | Diagonal Gaussian, 32 latent dimensions |
| Decoders | Independent MLPs, 36 → 256 → 512 → 6,144, hidden ReLU activations |
| Joint surrogate | PointNet on reconstructed XYZ, supplied with fck and q, predicting L and η |
| Optimizer | Adam, batch size 32 per domain, 250 epochs |
| Learning rate | 0.001, multiplied by 0.9 on a validation plateau with patience 30 |
| Loss weights | αS = αT = 0.5, β = 1 / (3 × points), γ = 1 |

One training step accumulates gradients from both domains before updating the shared parameters. The smaller training set is sampled with replacement to match the larger one. Validation uses each domain once, with the posterior mean and fixed point subsamples. The lowest combined validation loss selects `best.pt`.

The loss follows Equations 4 and 5. The KL term sums over latent dimensions. The joint MSE averages over predicted variables and the two domains. You can change `--alpha-source`, `--alpha-target`, `--beta` and `--gamma`. The paper leaves some implementation details open. In particular, the default joint surrogate uses both geometry-dependent conditions. Use `--surrogate span` for the span-only variant from the archived training code.

## Limited data and baselines

Run the loops below from a Bash shell. Each fraction is relative to the whole bridge table. The first 100 and 1,000 training IDs are subsets of the same 8,000 training IDs. The 1,000 validation IDs and 1,000 test IDs are disjoint and fixed. Each run records them in `splits.json`.

```bash
twin-head train --model pretrain --output runs/source
for f in 0.8 0.1 0.01; do
  twin-head train --model cvae --target-fraction "$f" --output "runs/cvae-$f"
  twin-head train --model cvae --init runs/source/best.pt \
    --target-fraction "$f" --output "runs/tl-$f"
  twin-head train --model twin --target-fraction "$f" --output "runs/twin-$f"
done
```

The CVAE baseline uses the target data alone. Transfer learning starts from the best source CVAE and fine-tunes all layers with a fresh Adam optimizer at 0.0001. Match the encoder and decoder dimensions of the source checkpoint if you changed the defaults.

## Evaluate reconstruction

```bash
twin-head evaluate runs/twin-0.01/best.pt --emd --output runs/twin-0.01/test.npz
```

- `cd` sums both directional **mean** squared nearest-neighbor distances, as in the training code. `cd_sum` gives the unnormalized sum from Equation 3. Both use the original coordinates.
- `--emd` solves the exact one-to-one assignment with SciPy and reports mean Euclidean transport distance. This CPU operation is expensive at 2,048 points. Use `--limit 10` for a quick check.
- By default, reconstruction samples the posterior with a fixed seed. Use `--posterior-mean` for deterministic decoding at the mean.
- The optional NPZ contains `points`, `reference`, `conditions`, `ids`, and per-object metrics. The evaluation uses the test IDs stored in the checkpoint.

## Evaluate generation

Train the independent span estimator once on all 8,000 **real** training bridges. Use the same estimator across all generators and training fractions.

```bash
twin-head train --model surrogate --output runs/span
twin-head generate runs/twin-0.01/best.pt --evaluator runs/span/best.pt \
  --span 5 10 20 30 --strength 40 --load 0.05 --utilization 0.5 \
  --count 1000 --output runs/twin-0.01/generated.npz
```

Each span receives 1,000 independent draws from the standard normal prior. For each requested span, the report gives per-sample MAE and MSE averaged over draws, plus signed mean error (`bias`). The output also includes `predicted_span`. The archived script took the absolute value and square of the *mean error*. Those quantities can be recovered from `bias` for comparison.

Optional latent refinement uses `--refine-steps N`. It minimizes the joint surrogate error through the target decoder with Adam at 0.01. Only the latent samples change. This requires a checkpoint with a joint surrogate.

## Out-of-distribution reconstruction

| Flag | Excluded target span | Test objects |
|---|---|---:|
| `--ood short` | L ≤ 5 m | 870 |
| `--ood middle` | 5 m < L < 10 m | 2,796 |
| `--ood long` | L > 20 m | 672 |

Withheld bridges are removed before any training or validation split. The training fraction and 10% validation split refer to the remaining target pool. All excluded bridges form the OOD test set. Beam data stay unchanged.

```bash
for region in short middle long; do
  twin-head train --ood "$region" --target-fraction 0.01 --output "runs/ood-$region"
  twin-head evaluate "runs/ood-$region/best.pt" --emd
done
```

Repeat with `--model cvae`, or with `--model cvae --init runs/source/best.pt` for transfer learning. Use distinct output directories.

## Ablations

```bash
twin-head train --target-fraction 0.01 --single-decoder --output runs/shared
twin-head train --target-fraction 0.01 --surrogate off --output runs/no-surrogate
for size in 10000 25000 50000; do
  twin-head train --target-fraction 0.01 --source-size "$size" --output "runs/source-$size"
done
```

The single decoder sees both domains. Source size counts beams before the 80/10/10 split. For example, 25,000 beams yield 20,000 source training samples.

## Archived models

If you have a four-condition `trainTWIN.py` checkpoint with a shared PointNet encoder, twin MLP decoders and an optional span surrogate, import it for generation.

```bash
python -m twin_head.convert path/to/model.tar runs/imported.pt
twin-head generate runs/imported.pt --span 5 10 20 30 --output runs/imported.npz
python examples/plot.py runs/imported.npz runs/imported.png
```

The importer swaps the traffic load and strength input weights to preserve the mapping from the previous order `[L, q, fck, eta]`. It infers the MLP widths from the checkpoint. The examples on the front page use an archived model with widths `256 256 512 1024` and a span-only surrogate. The default configuration here uses the two hidden layers in Section IV-C.

The archived runs used filesystem-dependent record ordering. Their checkpoints lack test IDs, so the importer only enables generation. New runs sort by numeric ID before the seeded split. These implementation details and metric conventions can lead to different numbers from the published tables. The repository does not include trained weights.
