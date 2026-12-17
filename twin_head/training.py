"""Fit the twin model, the CVAE baselines or an independent span estimator."""

import csv
import json
import math
from itertools import zip_longest

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from .data import PointClouds, read_records, split_ids
from .metrics import chamfer, kl_divergence
from .model import Surrogate, TwinHeadCVAE


def build_model(task, architecture):
    if task == "surrogate":
        return Surrogate("span")
    return TwinHeadCVAE(**architecture)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["task"], checkpoint["architecture"])
    model.load_state_dict(checkpoint.pop("state_dict"))
    return model.to(device).eval(), checkpoint


def make_loaders(args):
    domains = {
        "twin": ("source", "target"),
        "cvae": ("target",),
        "pretrain": ("source",),
        "surrogate": ("target",),
    }[args.model]
    splits, training, validation = {}, {}, {}
    for domain in domains:
        records = read_records(args.data, domain)
        if domain == "source":
            split = split_ids(records, args.seed, source_size=args.source_size)
        else:
            split = split_ids(records, args.seed, args.target_fraction, args.ood)
        splits[domain] = split
        training[domain] = PointClouds(records, split["train"], args.points)
        validation[domain] = PointClouds(
            records, split["validation"], args.points, fixed_seed=args.seed
        )
        print(domain, {name: len(ids) for name, ids in split.items()}, flush=True)

    # Oversample only during training. Do not cache or recycle minibatches.
    size = max(map(len, training.values()))
    options = dict(
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
    )
    for domain, dataset in training.items():
        sampler = RandomSampler(dataset, replacement=len(dataset) < size, num_samples=size)
        training[domain] = DataLoader(dataset, sampler=sampler, **options)
        validation[domain] = DataLoader(validation[domain], **options)
    return training, validation, splits


def head_loss(model, points, conditions, domain, alpha, beta, gamma):
    """One summand of Eq. 5, with gamma already divided by the domain count."""
    zero = points.new_zeros(())
    if isinstance(model, Surrogate):
        cd = kl = zero
        mse = (model(points, conditions) - model.targets(conditions)).square().mean()
    else:
        reconstruction, mean, log_var = model(points, conditions, domain, sample=model.training)
        cd = chamfer(reconstruction, points).mean()
        kl = kl_divergence(mean, log_var).mean()
        mse = zero
        if model.surrogate is not None:
            prediction = model.surrogate(reconstruction, conditions)
            mse = (prediction - model.surrogate.targets(conditions)).square().mean()
    loss = alpha * (cd + beta * kl) + gamma * mse
    return loss, torch.stack((loss.detach(), cd.detach(), kl.detach(), mse.detach()))


def run_epoch(model, loaders, args, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {domain: torch.zeros(4, device=args.device) for domain in loaders}
    sizes = {domain: 0 for domain in loaders}
    if len(loaders) == 2:
        weights = {"source": args.alpha_source, "target": args.alpha_target}
        gamma = args.gamma / 2
    else:
        weights = {domain: 1.0 for domain in loaders}
        gamma = 1.0
    with torch.set_grad_enabled(training):
        for batches in zip_longest(*loaders.values()):
            if training:
                optimizer.zero_grad(set_to_none=True)
            for domain, batch in zip(loaders, batches):
                if batch is None:  # different validation sizes
                    continue
                points, conditions = (x.to(args.device, non_blocking=True) for x in batch)
                loss, parts = head_loss(
                    model,
                    points,
                    conditions,
                    domain,
                    weights[domain],
                    args.beta,
                    gamma,
                )
                if training:
                    # Accumulate both domains' gradients before the single Adam step.
                    loss.backward()
                totals[domain] += parts * len(points)
                sizes[domain] += len(points)
            if training:
                optimizer.step()

    metrics = {"loss": 0.0}
    for domain, total in totals.items():
        loss, cd, kl, mse = (total / sizes[domain]).tolist()
        metrics["loss"] += loss
        metrics.update({f"{domain}_cd": cd, f"{domain}_kl": kl, f"{domain}_mse": mse})
    if not math.isfinite(metrics["loss"]):
        raise FloatingPointError("Non-finite objective, check the data and learning rate")
    return metrics


def train(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.model == "surrogate" and (args.ood or args.target_fraction != 0.8):
        raise ValueError("The evaluation surrogate uses the full 80% bridge training split")
    if args.init and args.model != "cvae":
        raise ValueError("Use --model cvae --init PATH to fine-tune a pretrained CVAE")
    if args.model != "twin" and args.single_decoder:
        raise ValueError("--single-decoder is a twin-model ablation")
    if args.model in ("cvae", "surrogate") and args.source_size is not None:
        raise ValueError("Only twin and pretrain use source data")
    if args.model == "pretrain" and (args.ood or args.target_fraction != 0.8):
        raise ValueError("Apply the target subset when fine-tuning, after pretraining")
    if args.lr == 0:
        raise ValueError("--lr must be positive")

    args.lr = args.lr if args.lr is not None else (1e-4 if args.init else 1e-3)
    args.beta = args.beta if args.beta is not None else 1 / (3 * args.points)
    architecture = dict(
        points=args.points,
        latent_dim=args.latent_dim,
        hidden=args.hidden,
        twin=args.model == "twin" and not args.single_decoder,
        surrogate=args.surrogate if args.model == "twin" and args.gamma else "off",
    )
    if args.init:
        model, previous = load_model(args.init, args.device)
        if previous["task"] != "pretrain" or previous["architecture"] != architecture:
            raise ValueError("Expected a source CVAE checkpoint with matching architecture")
    else:
        model = build_model(args.model, architecture).to(args.device)

    training, validation, splits = make_loaders(args)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: v for k, v in vars(args).items() if k != "func"}
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    (args.output / "splits.json").write_text(json.dumps(splits) + "\n")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.9, patience=30)
    best = math.inf
    with (args.output / "history.csv").open("w", newline="") as stream:
        for epoch in range(1, args.epochs + 1):
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"]}
            train_metrics = run_epoch(model, training, args, optimizer)
            val_metrics = run_epoch(model, validation, args)
            for phase, metrics in (("train", train_metrics), ("val", val_metrics)):
                row.update({f"{phase}_{key}": value for key, value in metrics.items()})
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            scheduler.step(val_metrics["loss"])
            if val_metrics["loss"] < best:
                best = val_metrics["loss"]
                checkpoint = {
                    "task": args.model,
                    "architecture": architecture,
                    "state_dict": model.state_dict(),
                    "seed": args.seed,
                    "epoch": epoch,
                    "validation_loss": best,
                    "test_ids": splits.get("target", {}).get("test", []),
                }
                temporary = args.output / "best.tmp"
                torch.save(checkpoint, temporary)
                temporary.replace(args.output / "best.pt")
            print(
                f"Epoch {epoch}/{args.epochs}  train {row['train_loss']:.6f}  "
                f"validation {row['val_loss']:.6f}  best {best:.6f}",
                flush=True,
            )
