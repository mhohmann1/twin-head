"""Command line entry points for the paper experiments."""

import argparse
import math
from pathlib import Path

import torch

from .data import OOD
from .evaluation import evaluate, generate
from .prepare import prepare
from .training import train


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative value")
    return number


def parser():
    root = argparse.ArgumentParser(
        prog="twin-head", description="Performance-conditioned bridge generation"
    )
    commands = root.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build point clouds from the parameter tables")
    prep.add_argument("--parameters", type=Path, default=Path("data/parameters"))
    prep.add_argument("--output", type=Path, default=Path("data/full"))
    prep.add_argument(
        "--limit", type=positive, help="Build only the first N objects in each domain"
    )
    prep.set_defaults(func=lambda a: prepare(a.parameters, a.output, a.limit))

    fit = commands.add_parser(
        "train", help="Train the twin model, a baseline or a span estimator"
    )
    fit.set_defaults(func=train)
    test = commands.add_parser(
        "evaluate", help="Measure reconstruction on the stored target test IDs"
    )
    test.set_defaults(func=evaluate)
    sample = commands.add_parser("generate", help="Sample bridges from the target decoder")
    sample.set_defaults(func=generate)

    for cmd in (fit, test, sample):
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        cmd.add_argument("--batch-size", type=positive, default=32)
        cmd.add_argument("--seed", type=int, default=42)
    for cmd in (fit, test):
        cmd.add_argument(
            "--data", type=Path, default=Path("data/full"), help="Prepared dataset root"
        )
        cmd.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    for cmd in (test, sample):
        cmd.add_argument("checkpoint", type=Path, help="Path to best.pt")

    fit.add_argument("--output", required=True, type=Path, help="New run directory")
    fit.add_argument(
        "--model", choices=("twin", "cvae", "pretrain", "surrogate"), default="twin"
    )
    fit.add_argument(
        "--init", type=Path, help="Initialize a CVAE from a source pretraining run"
    )
    fit.add_argument("--epochs", type=positive, default=250)
    fit.add_argument(
        "--lr", type=nonnegative, help="Adam learning rate (1e-3, fine-tuning 1e-4)"
    )
    fit.add_argument("--points", type=positive, default=2048)
    fit.add_argument("--latent-dim", type=positive, default=32)
    fit.add_argument(
        "--hidden", type=positive, nargs="+", default=[256, 512], help="Decoder widths"
    )
    fit.add_argument(
        "--target-fraction", type=float, default=0.8, help="Fraction of all eligible bridges"
    )
    fit.add_argument(
        "--source-size", type=positive, help="Number of beams before the 80/10/10 split"
    )
    fit.add_argument("--ood", choices=OOD, help="Reserve this span range for testing")
    fit.add_argument("--beta", type=nonnegative, help="KL weight (default 1 / (3 × points))")
    fit.add_argument("--gamma", type=nonnegative, default=1.0, help="Joint surrogate weight")
    fit.add_argument("--alpha-source", type=nonnegative, default=0.5)
    fit.add_argument("--alpha-target", type=nonnegative, default=0.5)
    fit.add_argument(
        "--single-decoder", action="store_true", help="Share decoder weights across domains"
    )
    fit.add_argument(
        "--surrogate",
        choices=("both", "span", "off"),
        default="both",
        help="Joint prediction targets (span and utilization, span, or disabled)",
    )

    test.add_argument("--emd", action="store_true", help="Also solve exact assignments on CPU")
    test.add_argument("--limit", type=positive, help="Use only the first N test IDs")
    test.add_argument("--posterior-mean", action="store_true", help="Reconstruct using z = mu")
    test.add_argument(
        "--output", type=Path, help="Optional NPZ with reconstructions and references"
    )

    sample.add_argument("--output", required=True, type=Path, help="New NPZ file")
    sample.add_argument(
        "--span", type=nonnegative, nargs="+", default=[10.0], help="Total spans in m"
    )
    sample.add_argument(
        "--strength", type=nonnegative, default=40.0, help="Concrete strength in MN/m²"
    )
    sample.add_argument("--load", type=nonnegative, default=0.05, help="Traffic load in MN/m²")
    sample.add_argument(
        "--utilization", type=nonnegative, default=0.5, help="Utilization ratio"
    )
    sample.add_argument("--count", type=positive, default=1, help="Number of samples per span")
    sample.add_argument(
        "--refine-steps", type=int, default=0, help="Adam steps on z at inference"
    )
    sample.add_argument(
        "--evaluator", type=Path, help="Independent span estimator for MAE and MSE"
    )
    return root


def main(argv=None):
    root = parser()
    args = root.parse_args(argv)
    if getattr(args, "workers", 0) < 0 or getattr(args, "refine_steps", 0) < 0:
        root.error("Workers and refinement steps must be nonnegative")
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        root.error(str(error))
