"""Gmsh wrapper: build the plate geometry and mesh it with a size function h(x, y)."""
from __future__ import annotations

from typing import Callable

import gmsh
import numpy as np

from .geometry import H, W, Problem

_initialized = False


def _init() -> None:
    global _initialized
    if not _initialized:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        _initialized = True


def build_plate(prob: Problem) -> None:
    _init()
    gmsh.clear()
    gmsh.model.add("plate")
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, W, H)
    tools = [(2, occ.addDisk(c.cx, c.cy, 0, c.r, c.r)) for c in prob.cuts]
    if tools:
        occ.cut([(2, rect)], tools)
    occ.synchronize()


def mesh_problem(prob: Problem, size_fn: Callable[[float, float], float]) -> tuple[np.ndarray, np.ndarray]:
    """Return node coordinates p (n, 2) and linear triangles t (m, 3)."""
    build_plate(prob)
    return mesh_surface(size_fn)


def mesh_surface(size_fn: Callable[[float, float], float]) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the already synchronized planar surface."""
    for name in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(name, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay: good element quality
    gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: float(size_fn(x, y)))
    gmsh.model.mesh.generate(2)
    return current_triangles()


def current_triangles() -> tuple[np.ndarray, np.ndarray]:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    etypes, _, enodes = gmsh.model.mesh.getElements(2)
    tri = np.asarray(enodes[list(etypes).index(2)], dtype=np.int64).reshape(-1, 3)
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    used = np.unique(tri)
    index[used] = np.arange(used.size)
    pos = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    pos[tags.astype(np.int64)] = np.arange(tags.size)
    p = coords.reshape(-1, 3)[pos[used], :2]
    t = index[tri]
    return p, t


def min_angle_deg(p: np.ndarray, t: np.ndarray) -> float:
    a = p[t[:, 1]] - p[t[:, 0]]
    b = p[t[:, 2]] - p[t[:, 1]]
    c = p[t[:, 0]] - p[t[:, 2]]

    def ang(u, v):
        cos = np.einsum("ij,ij->i", -u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    return float(np.min(np.minimum.reduce([ang(a, b), ang(b, c), ang(c, a)])))
