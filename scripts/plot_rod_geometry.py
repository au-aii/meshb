"""Render the ROD1 uniform 12k-budget mesh with the solver's bore and web masks."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
import numpy as np
from skfem import MeshTet

from rod_solver import FORCE_N, _bore_wall
from rod_study import budget_mesh


OUTPUT = Path(__file__).resolve().parents[1] / "docs/rod-study/boundary.png"
INK = "#203440"
MUTED = "#425563"
BODY, LOADED, WEB, FIXED = "#c8d4dc", "#f29a38", "#60b990", "#5997dd"
LOAD_INK, WEB_INK, FIX_INK = "#984907", "#1d6b4a", "#225d9c"


def unit(vector):
    return vector / np.linalg.norm(vector)


def render():
    p, t, _ = budget_mesh("uniform", 12_000)
    mesh = MeshTet(p.T.copy(), t.T.copy(), sort_t=False)
    exterior = mesh.boundary_facets()
    faces = mesh.facets[:, exterior].T
    parents = mesh.f2t[0, exterior]
    tet_centers = p[t].mean(axis=1)
    web = (tet_centers[:, 0] >= 30) & (tet_centers[:, 0] <= 105)

    groups = np.where(web[parents], 2, 0)
    face_index = {tuple(face): i for i, face in enumerate(faces)}
    for group, center_x, radius in [(1, 0.0, 14.0), (3, 145.0, 27.0)]:
        selected, _ = _bore_wall(p, faces, center_x, radius)
        groups[[face_index[tuple(face)] for face in selected]] = group

    vertices = p[faces]
    centers = vertices.mean(axis=1)
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    inward = np.einsum("ij,ij->i", normals, tet_centers[parents] - centers) > 0
    normals[inward] *= -1
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    view = unit(np.array([0.47, -0.48, 0.74]))
    x_axis = np.array([1.0, 0.0, 0.0])
    right = unit(x_axis - (x_axis @ view) * view)
    up = np.cross(view, right)
    projection = np.column_stack((right, up))
    visible = np.flatnonzero(normals @ view > 0)
    order = visible[np.argsort(centers[visible] @ view)]
    palette = np.array([to_rgb(c) for c in (BODY, LOADED, WEB, FIXED)])
    light = unit(np.array([-0.15, -0.37, 1.0]))
    shade = 0.76 + 0.24 * np.maximum(0, normals[order] @ light)
    fill = palette[groups[order]] * shade[:, None]
    fig = plt.figure(figsize=(12, 6), facecolor="white")
    ax = fig.add_axes([0.025, 0.02, 0.95, 0.96], aspect="equal")
    ax.add_collection(PolyCollection(vertices[order] @ projection, facecolors=fill,
                                     edgecolors=0.72 * fill, linewidths=0.31))
    ax.set(xlim=(-28, 159), ylim=(-47, 47))
    ax.set_axis_off()

    def callout(group, near, label, detail, label_xy, leader_xy, color):
        candidates = visible[groups[visible] == group]
        face = candidates[np.argmin(np.linalg.norm(centers[candidates] - near, axis=1))]
        point = centers[face] @ projection
        ax.plot([leader_xy[0], leader_xy[0], point[0]], [leader_xy[1], leader_xy[1] - 2, point[1]],
                color=color, linewidth=1.15, solid_capstyle="round")
        ax.scatter(*point, s=25, color=color, edgecolor="white", linewidth=0.8, zorder=4)
        x, y = label_xy
        ax.text(x, y, label, color=color, fontsize=17, weight="bold", va="top")
        ax.text(x, y - 5.3, detail, color=INK, fontsize=11.5, va="top", linespacing=1.25)

    callout(1, [-6, 12, 4], "Loaded bore",
            f"R14 mm  ·  {FORCE_N:,.0f} N distributed\nIn-plane at 0°, 30° or 60° to +x",
            (-25, 46), (-13, 31), LOAD_INK)
    callout(2, [68, 0, 3.6], "Web stress ROI",
            "Tetrahedron centroids\nin 30 ≤ x ≤ 105 mm",
            (44, 46), (57, 31), WEB_INK)
    callout(3, [121, 12, 6], "Fixed bore",
            r"R27 mm  ·  $u_x = u_y = u_z = 0$",
            (97, 46), (100, 35), FIX_INK)

    # The projected x axis is horizontal, so extension lines align with the bore axes.
    x_small = 0
    x_big = (145 * x_axis @ projection)[0]
    y_dim = -41
    ax.vlines([x_small, x_big], y_dim - 1.7, [-25, -36], color=MUTED, linewidth=0.8)
    ax.annotate("", (x_big, y_dim), (x_small, y_dim),
                arrowprops=dict(arrowstyle="<->", shrinkA=0, shrinkB=0, color=MUTED, lw=0.9))
    ax.text((x_small + x_big) / 2, y_dim, "145 mm between bore axes", ha="center", va="center",
            fontsize=12, color=MUTED, bbox=dict(facecolor="white", edgecolor="none", pad=3))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"{len(t):,} tetrahedra; {sum(groups == 1)} loaded facets; "
          f"{sum(groups == 3)} fixed facets; {web.sum():,} web tetrahedra")


if __name__ == "__main__":
    render()
