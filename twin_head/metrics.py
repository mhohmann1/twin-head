"""Per-cloud reconstruction costs in the original coordinate system."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


@torch.no_grad()
def _nearest_indices(x, y, chunk_size):
    # Keep one distance block at a time. Backpropagate through the matched
    # coordinates below, without keeping the pairwise matrices in the graph.
    best = x.new_full(y.shape[:2], torch.inf)
    reverse = torch.zeros_like(best, dtype=torch.long)
    forward = []
    for start in range(0, x.size(1), chunk_size):
        distances = torch.cdist(x[:, start : start + chunk_size], y)
        forward.append(distances.argmin(dim=2))
        values, indices = distances.min(dim=1)
        reverse = torch.where(values < best, indices + start, reverse)
        best = torch.minimum(best, values)
    return torch.cat(forward, dim=1), reverse


def chamfer(x, y, chunk_size=256):
    """Sum of the two directional mean squared nearest-neighbor distances."""
    xy, yx = _nearest_indices(x, y, chunk_size)
    nearest_y = y.gather(1, xy.unsqueeze(-1).expand_as(x))
    nearest_x = x.gather(1, yx.unsqueeze(-1).expand_as(y))
    return (x - nearest_y).square().sum(2).mean(1) + (y - nearest_x).square().sum(2).mean(1)


def kl_divergence(mean, log_var):
    return 0.5 * (mean.square() + log_var.exp() - 1 - log_var).sum(dim=1)


def earth_mover(x, y):
    """Exact mean Euclidean cost of an equal-mass, one-to-one assignment."""
    if x.shape != y.shape:
        raise ValueError("EMD requires point clouds of equal size")
    values = []
    for a, b in zip(x.detach().cpu().numpy(), y.detach().cpu().numpy()):
        costs = cdist(a, b)
        rows, columns = linear_sum_assignment(costs)
        values.append(costs[rows, columns].mean())
    return np.asarray(values)
