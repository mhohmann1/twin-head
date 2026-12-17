"""Plot one generated cloud per requested span, at a common scale."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


def project(points):
    """Orthographic view with depth for back-to-front drawing."""
    yaw, pitch = np.deg2rad([26, 19])
    x, y, z = points.T
    u = np.cos(yaw) * x + np.sin(yaw) * y
    away = np.cos(yaw) * y - np.sin(yaw) * x
    v = np.cos(pitch) * z + np.sin(pitch) * away
    depth = np.cos(pitch) * away - np.sin(pitch) * z
    order = depth.argsort()[::-1]
    return u[order], v[order], depth[order]


def plot(archive, output):
    with np.load(archive) as data:
        spans, indices = np.unique(data["conditions"][:, 0], return_index=True)
        clouds = data["points"][indices]
    views = [project(cloud) for cloud in clouds]
    colors = LinearSegmentedColormap.from_list("depth", ["#11315d", "#036d88", "#19b6ac"])
    height = max(np.ptp(v) for _, v, _ in views)
    padding = 0.18 * height
    width = sum(np.ptp(u) + 2 * padding for u, _, _ in views)
    fig, axis = plt.subplots(figsize=(12, 12 * (height + 3 * padding) / width))
    left = 0
    for span, (u, v, depth) in zip(spans, views):
        x = left + padding + u - u.min()
        y = v - v.min()
        axis.scatter(x, y, s=2.8, c=depth, cmap=colors, linewidths=0, alpha=0.88)
        center = left + padding + np.ptp(u) / 2
        axis.text(
            center,
            -padding,
            f"{span:g} m",
            ha="center",
            va="center",
            fontsize=13,
            weight="medium",
            color="#163552",
        )
        left += np.ptp(u) + 2 * padding
    axis.set(xlim=(0, width), ylim=(-2 * padding, height + padding), aspect="equal")
    axis.axis("off")
    fig.subplots_adjust(left=0, bottom=0, top=1, right=1)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.archive, args.output)
