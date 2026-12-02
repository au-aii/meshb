"""Compare the registered ROD1 60°/12k surface triangulations in one camera frame.

Run in the ROD1 environment after timed experiments. Only the adaptive sizing
probe is solved. The saved final cases are read for mesh sizes and verification.
"""

import json
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
import numpy as np
from skfem import MeshTet

from rod_adapt import build_size_rule
from rod_mesh import mesh
from rod_solver import _bore_wall, solve
from rod_study import CAD, ROOT


RUNS = ROOT / "runs" / "rod1_final"
OUTPUT = ROOT / "docs" / "rod-study" / "mesh-comparison.png"
INK = "#193442"
WEB_INK = "#286c55"
BORE_INK = "#225f9a"
FULL = (-24, 148, -40, 40)
# Both zoom windows use the same dimensions in the orthographic image plane (mm).
WEB = (42, 72, -10, 9)
BORE = (101, 131, -5, 14)


def case_mesh(method):
    record = json.loads((RUNS / f"60_12000_{method}.json").read_text(encoding="utf-8"))
    mode = method
    if method == "adaptive":
        probe_h = record["probe"]["mesh_trials"][0]["h"]
        p0, t0 = mesh(CAD, probe_h, "uniform")
        np.random.seed(0)  # PyAMG uses a random start vector for its spectral estimate.
        _, u = solve(p0, t0, record["angle"], return_u=True)
        mode = build_size_rule(p0, t0, u)
    trial = next(r for r in record["mesh_trials"] if r.get("elements") == record["elements"])
    p, t = mesh(CAD, trial["h"], mode)
    if (len(p), len(t)) != (record["nodes"], record["elements"]):
        raise ValueError(f"{method}: regenerated {len(p)} nodes / {len(t)} tetrahedra; "
                         f'archive has {record["nodes"]} / {record["elements"]}')
    return p, t, record


def surface(p, t, record):
    tet = MeshTet(p.T.copy(), t.T.copy(), sort_t=False)
    ext = tet.boundary_facets()
    faces = tet.facets[:, ext].T
    centers = p[t].mean(axis=1)
    web = (centers[:, 0] >= 30) & (centers[:, 0] <= 105)
    metrics = record["metrics"]
    for key, x, r in [("small", 0, 14), ("big", 145, 27)]:
        wall, areas = _bore_wall(p, faces, x, r)
        if len(wall) != metrics[f"{key}_bore_facets"]:
            raise ValueError(f"{key} bore wall face count differs from the archived mesh")
        np.testing.assert_allclose(areas.sum(), metrics[f"{key}_bore_area_mm2"], rtol=1e-7)
    volumes = np.abs(np.linalg.det(p[t[:, 1:]] - p[t[:, :1]])) / 6
    np.testing.assert_allclose([volumes.sum(), volumes[web].sum()],
                               [metrics["volume_mm3"], metrics["web_volume_mm3"]], rtol=1e-7)

    xyz = p[faces]
    mid = xyz.mean(axis=1)
    n = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    inward = np.einsum("ij,ij->i", n, centers[tet.f2t[0, ext]] - mid) > 0
    n[inward] *= -1
    n /= np.linalg.norm(n, axis=1, keepdims=True)

    view = np.array([0.47, -0.48, 0.74])
    view /= np.linalg.norm(view)
    right = np.array([1.0, 0, 0]) - view[0] * view
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    visible = np.flatnonzero(n @ view > 0)
    order = visible[np.argsort(mid[visible] @ view)]
    light = np.array([-0.15, -0.37, 1.0])
    light /= np.linalg.norm(light)
    shade = 0.76 + 0.24 * np.maximum(0, n[order] @ light)
    fill = shade[:, None] * np.array(to_rgb("#dce6e9"))
    return xyz[order] @ np.column_stack([right, up]), fill, web.sum()


def mesh_panel(fig, frame, polygons, fill, limits, line_width):
    ax = fig.add_axes(frame, aspect="equal")
    x0, x1, y0, y1 = limits
    # Keep intersecting triangles intact so insets are true crops of the full view.
    selected = ((polygons[:, :, 0].max(axis=1) >= x0) & (polygons[:, :, 0].min(axis=1) <= x1)
                & (polygons[:, :, 1].max(axis=1) >= y0) & (polygons[:, :, 1].min(axis=1) <= y1))
    visible_fill = fill[selected]
    ax.add_collection(PolyCollection(polygons[selected], facecolors=visible_fill,
                                     edgecolors=0.57 * visible_fill, linewidths=line_width))
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[])
    return ax


def render():
    fig = plt.figure(figsize=(14, 6.65), facecolor="white")
    fig.text(0.5, 0.984, "60° load   ·   12,000-tetrahedron budget", ha="center",
             va="top", color=INK, fontsize=15)
    for left, method in [(0.025, "uniform"), (0.515, "adaptive")]:
        p, t, case = case_mesh(method)
        triangles, fill, web_count = surface(p, t, case)
        width = 0.46
        fig.text(left, 0.891, method.title(), color=INK, fontsize=21, weight="bold")
        fig.text(left + width, 0.893, f"{len(t):,} tetrahedra", ha="right", color=INK, fontsize=16)
        main = mesh_panel(fig, [left, 0.425, width, 0.44], triangles, fill, FULL, 0.26)
        main.set_axis_off()
        for zoom, title, color, offset, count in [
            (WEB, "Web", WEB_INK, 0, f"{web_count:,} tets in full ROI"),
            (BORE, "Large bore", BORE_INK, 0.24, f'{case["metrics"]["big_bore_facets"]} wall facets'),
        ]:
            x0, x1, y0, y1 = zoom
            main.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                                     edgecolor="white", linewidth=2.6))
            main.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none",
                                     edgecolor=color, linewidth=1.25))
            x = left + offset
            fig.text(x, 0.368, title, fontsize=16, weight="bold", color=color)
            fig.text(x, 0.322, count, fontsize=12.5, color=INK)
            inset = mesh_panel(fig, [x, 0.017, 0.22, 0.28], triangles, fill, zoom, 0.56)
            for spine in inset.spines.values():
                spine.set_color(color)
                spine.set_linewidth(1.25)
        print(f"{method}: {len(t):,} tetrahedra, {len(p):,} nodes, {web_count:,} web tetrahedra")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
