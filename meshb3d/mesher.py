"""Gmsh wrapper for 3D: box minus through-cylinders, meshed with a size function h(x, y, z)."""
from __future__ import annotations

from typing import Callable

import gmsh
import numpy as np

from .geometry import H, T, W, Problem3D

_initialized = False


def _init() -> None:
    global _initialized
    if not _initialized:
        gmsh.initialize()
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        _initialized = True


def mesh_problem3d(prob: Problem3D, size_fn: Callable[[float, float, float], float]) -> tuple[np.ndarray, np.ndarray]:
    """Return node coordinates p (n, 3) and linear tetrahedra t (m, 4)."""
    _init()
    gmsh.clear()
    gmsh.model.add("block")
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, 0, W, H, T)
    tools = [(3, occ.addCylinder(c.cx, c.cy, -0.1, 0, 0, T + 0.2, c.r)) for c in prob.cuts]
    if tools:
        occ.cut([(3, box)], tools)
    occ.synchronize()

    for name in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(name, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 10)  # HXT: fast, parallel-safe Delaunay
    gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: float(size_fn(x, y, z)))
    gmsh.model.mesh.generate(3)

    tags, coords, _ = gmsh.model.mesh.getNodes()
    etypes, _, enodes = gmsh.model.mesh.getElements(3)
    tet = np.asarray(enodes[list(etypes).index(4)], dtype=np.int64).reshape(-1, 4)
    index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    used = np.unique(tet)
    index[used] = np.arange(used.size)
    pos = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    pos[tags.astype(np.int64)] = np.arange(tags.size)
    p = coords.reshape(-1, 3)[pos[used]]
    t = index[tet]
    return p, t
