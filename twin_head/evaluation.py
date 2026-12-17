"""Reconstruction on held-out bridges and generation at specified conditions."""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PointClouds, read_records
from .metrics import chamfer, earth_mover
from .training import load_model


def _generator(args):
    model, metadata = load_model(args.checkpoint, args.device)
    if metadata["task"] not in ("twin", "cvae"):
        raise ValueError("Supply a model trained or fine-tuned on bridges")
    return model, metadata


def _save(path, **arrays):
    if path.suffix != ".npz":
        raise ValueError("Use a .npz output filename")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


@torch.no_grad()
def evaluate(args):
    model, metadata = _generator(args)
    records = read_records(args.data, "target")
    test_ids = metadata["test_ids"][: args.limit]
    if not test_ids:
        raise ValueError("This checkpoint contains no test split")
    data = PointClouds(
        records, test_ids, metadata["architecture"]["points"], fixed_seed=metadata["seed"]
    )
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers)
    torch.manual_seed(args.seed)
    cd, emd = [], []
    originals, reconstructions, labels = [], [], []
    for points, conditions in loader:
        x = points.to(args.device)
        prediction, _, _ = model(x, conditions.to(args.device), sample=not args.posterior_mean)
        cd.extend(chamfer(prediction, x).tolist())
        if args.emd:
            emd.extend(earth_mover(prediction, x))
        if args.output:
            originals.append(points)
            reconstructions.append(prediction.cpu())
            labels.append(conditions)

    metrics = {
        "count": len(cd),
        "cd": float(np.mean(cd)),
        "cd_sum": float(np.mean(cd) * data.points),
    }
    if args.emd:
        metrics["emd"] = float(np.mean(emd))
    if args.output:
        _save(
            args.output,
            ids=test_ids,
            conditions=torch.cat(labels).numpy(),
            points=torch.cat(reconstructions).numpy(),
            reference=torch.cat(originals).numpy(),
            cd=cd,
            **({"emd": emd} if args.emd else {}),
        )
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return metrics


def generate(args):
    model, _ = _generator(args)
    evaluator = None
    if args.evaluator:
        evaluator, metadata = load_model(args.evaluator, args.device)
        if metadata["task"] != "surrogate":
            raise ValueError("--evaluator requires a separate --model surrogate checkpoint")

    torch.manual_seed(args.seed)
    clouds, labels, estimates = [], [], []
    report = []
    for span in args.span:
        condition = torch.tensor(
            [span, args.strength, args.load, args.utilization],
            dtype=torch.float32,
            device=args.device,
        )
        for start in range(0, args.count, args.batch_size):
            batch = condition.expand(min(args.batch_size, args.count - start), -1)
            points = model.generate(batch, args.refine_steps)
            clouds.append(points.cpu())
            labels.append(batch.cpu())
            if evaluator is not None:
                with torch.no_grad():
                    estimates.extend(evaluator(points, batch).flatten().tolist())
        result = {"span": span, "count": args.count}
        if evaluator is not None:
            error = np.asarray(estimates[-args.count :]) - span
            result.update(
                mae=float(np.abs(error).mean()),
                mse=float(np.square(error).mean()),
                bias=float(error.mean()),
            )
        report.append(result)
    _save(
        args.output,
        points=torch.cat(clouds).numpy(),
        conditions=torch.cat(labels).numpy(),
        **({"predicted_span": estimates} if estimates else {}),
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    return report
