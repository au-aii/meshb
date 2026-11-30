"""Plot the archived reference and model peak coordinates in two orthogonal views."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def outline(ax, holes, view):
    height = 1 if view == "plan" else 0.4
    ax.add_patch(Rectangle((0, 0), 2, height, facecolor="#edf2f1", edgecolor="#65747a"))
    for hole in holes:
        if view == "plan":
            ax.add_patch(Circle((hole["cx"], hole["cy"]), hole["r"],
                                facecolor="white", edgecolor="#65747a"))
        else:
            for wall in [hole["cx"] - hole["r"], hole["cx"] + hole["r"]]:
                ax.plot([wall, wall], [0, height], ":", color="#889797", lw=0.8)
    if view == "side":
        ax.plot([0, 2], [height / 2, height / 2], "--", color="#889797", lw=0.8)
    ax.set(xlim=(-0.04, 2.04), ylim=(-0.04, height + 0.04), aspect="equal",
           xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


MODEL_SYMBOLS = [
    dict(marker="x", color="#ac3619", ms=7, mew=1.5),
    dict(marker="+", color="#ac3619", ms=7, mew=1.5),
    dict(marker=".", color="#ac3619", ms=5),
]
REFERENCE_SYMBOL = dict(marker="o", mec="#123e6b", mfc="none", mew=1.6, ms=13)


def plot(folder, dest):
    spec = read(folder / "development.json")
    fig = plt.figure(figsize=(8.5, 7.15), layout="constrained")
    panels = fig.add_gridspec(4, 2, height_ratios=[1, 0.48, 1, 0.48])
    for row_index, seed in enumerate(spec["tests"]):
        for load, settings_index in enumerate(spec["indices"]):
            case = folder / f"{seed}_{load}"
            ref = read(case / "reference.json")
            fine = read(case / f"p2_{ref['levels'][-1]}.json")
            reference = fine["result"]["nodal"]["xyz"]
            candidate = [read(case / f"improved_{s}.json")["result"]["nodal"]["xyz"]
                         for s in range(3)]
            holes = fine["problem"]["layout"]["holes"]
            angle, tilt = spec["angles_degrees"][settings_index]
            if not np.isclose(np.deg2rad(tilt), fine["problem"]["tilt"]):
                raise ValueError("Reference load and development selection differ")
            for offset, (view, dim) in enumerate([("plan", 1), ("side", 2)]):
                ax = fig.add_subplot(panels[2 * row_index + offset, load])
                outline(ax, holes, view)
                for point, symbol in zip(candidate, MODEL_SYMBOLS, strict=True):
                    ax.plot(point[0], point[dim], ls="none", **symbol)
                ax.plot(reference[0], reference[dim], ls="none", **REFERENCE_SYMBOL)
                if offset == 0:
                    flag = "" if ref["certified"] else " (reference unresolved)"
                    title = f"Plate {seed}   |   tilt {tilt}°{flag}"
                    if angle:
                        title += f", in-plane {angle}°"
                    ax.set_title(title, loc="left", fontsize=11, weight="bold")
                if load == 0:
                    ax.set_ylabel("Plan  (x, y)" if offset == 0 else "Side  (x, z)",
                                  fontsize=9, labelpad=3)
    handles = [Line2D([], [], ls="", **REFERENCE_SYMBOL, label="Finer reference")]
    handles.extend(Line2D([], [], ls="", **s, label=f"Model seed {i}")
                   for i, s in enumerate(MODEL_SYMBOLS))
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(dest, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path,
                   default=Path(__file__).resolve().parents[1] / "runs" / "revision_location")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    plot(args.folder, args.out or args.folder / "peak_positions.png")
