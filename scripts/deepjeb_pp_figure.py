"""Plot the held-out published DeepJEB++ surface field alongside registered errors."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import numpy as np


def plot(data, out):
    report = json.loads((out / "results.json").read_text())
    case = report["test"]
    loads = report["cases"][case]["loads"]
    with np.load(data / "3_fea_fields" / f"{case}.npz") as src:
        points, faces, stress = src["surface_points"], src["surface_faces"], src["ver_vm"]
    basis = np.array([[.84, -.54, 0.], [.24, .37, .90]])
    basis /= np.linalg.norm(basis, axis=1)[:, None]
    direction = np.cross(*basis)
    projected = (points - points.mean(axis=0)) @ basis.T
    polygons = projected[faces]
    depth = points[faces].mean(axis=1) @ direction
    order = np.argsort(depth)
    norm = Normalize(0, np.percentile(stress, 99), clip=True)
    cmap = plt.get_cmap("inferno")
    fig = plt.figure(figsize=(9.6, 4.1), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    ax, bars = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    facet = PolyCollection(polygons[order], facecolors=cmap(norm(stress[faces].mean(axis=1)[order])),
                           edgecolors="face", linewidths=.15, antialiased=False)
    ax.add_collection(facet)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title("Published surface stress under vertical load", loc="left", fontsize=11)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                        orientation="horizontal", shrink=.77, pad=.01, aspect=34, extend="max")
    cbar.set_label("von Mises stress (MPa), clipped at the 99th percentile", fontsize=8)
    cbar.ax.tick_params(labelsize=8)
    names = ("amr", "transfer_selected")
    colors = ("#566e89", "#bf5839")
    for i, (m, label, color) in enumerate(zip(names, ["Adaptive refinement", "Transferred teacher"], colors)):
        y = [100 * loads[load][m]["stress"]["peak_error"] for load in ("ver","hor")]
        rect = bars.bar(np.arange(2) + (i-.5)*.32, y, .30, label=label, color=color)
        bars.bar_label(rect, fmt="%.2f", fontsize=9, padding=3)
    bars.set_xticks([0, 1], ["Vertical", "Horizontal"])
    bars.set_ylabel("Peak-stress error (%)")
    bars.set_title("Same tetrahedron budget", loc="left", fontsize=11)
    bars.grid(axis="y", color=".90")
    bars.set_axisbelow(True)
    bars.spines[["right","top"]].set_visible(False)
    bars.set_ylim(0,16)
    bars.legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("DeepJEB++  |  Held-out bracket 039-069 (IS00)", x=.02, ha="left", fontsize=14)
    fig.savefig(out / "heldout.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    plot(args.data, args.out)
