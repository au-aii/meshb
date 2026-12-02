"""Linear tetrahedral meshes of the connecting rod stored in the FreeCAD assembly.

All coordinates and lengths are in mm. The target edge length is h*m(x,y,z).
The four hand-designed multipliers are constant through the thickness:

* uniform: m = 1.
* bore: m = 1.15 - 0.50 exp(-(d/10)^2), where d is the smaller radial
  distance to the two bore walls (axes at x=0 and 145, radii 14 and 27).
* web: m = 1.15 - 0.50 w, with
  w = (tanh((x-20)/8) - tanh((x-110)/8))/2. This refines the recessed
  span and tapers continuously into the two ends.
* blend: the arithmetic mean of bore and web at each point.

A callable supplies m(x,y,z) directly, including any dependence on z.
"""

from __future__ import annotations

from collections.abc import Callable
from math import exp, hypot, isfinite, tanh
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

import gmsh
import numpy as np


def _bore(x: float, y: float, z: float) -> float:
    d = min(abs(hypot(x, y) - 14), abs(hypot(x - 145, y) - 27))
    return 1.15 - 0.50 * exp(-((d / 10) ** 2))


def _web(x: float, y: float, z: float) -> float:
    return 1.15 - 0.25 * (tanh((x - 20) / 8) - tanh((x - 110) / 8))


_MODES = {
    "uniform": lambda x, y, z: 1.0,
    "bore": _bore,
    "web": _web,
    "blend": lambda x, y, z: 0.5 * (_bore(x, y, z) + _web(x, y, z)),
}

_OPTIONS = {
    "General.Terminal": 0,
    "General.NumThreads": 1,
    "Mesh.MaxNumThreads1D": 1,
    "Mesh.MaxNumThreads2D": 1,
    "Mesh.MaxNumThreads3D": 1,
    "Mesh.RandomSeed": 1,
    "Mesh.MeshSizeFromCurvature": 0,
    "Mesh.MeshSizeFromPoints": 0,
    "Mesh.MeshSizeExtendFromBoundary": 0,
    "Mesh.MeshSizeFactor": 1,
    "Mesh.MeshSizeMin": 0,
    "Mesh.MeshSizeMax": 1e22,
    "Mesh.MinimumCircleNodes": 12,
    "Mesh.Algorithm": 6,
    "Mesh.Algorithm3D": 1,
    "Mesh.ElementOrder": 1,
    "Mesh.Optimize": 1,
}


def _tetrahedra(volume: int) -> tuple[np.ndarray, np.ndarray]:
    elements, node_tags = gmsh.model.mesh.getElementsByType(4, volume)
    if not len(node_tags):
        raise ValueError("Rod mesh contains no linear tetrahedra")
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    used, indices = np.unique(node_tags, return_inverse=True)
    p = xyz.reshape(-1, 3)[order[np.searchsorted(tags[order], used)]]
    t = indices.reshape(-1, 4)
    qualities = gmsh.model.mesh.getElementQualities(elements, "minSICN")
    if not np.all(qualities > 1e-12):
        raise ValueError("Rod mesh contains an inverted or degenerate tetrahedron")
    return p, t


def mesh(
    cad: Path, h: float, mode: str | Callable[[float, float, float], float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return points (N, 3) and zero-based, positively oriented tetrahedra (T, 4)."""
    h = float(h)
    if not isfinite(h) or h <= 0:
        raise ValueError("h must be finite and positive")
    if callable(mode):
        multiplier = mode
    elif mode in _MODES:
        multiplier = _MODES[mode]
    else:
        raise ValueError(f"Unknown rod sizing mode: {mode!r}")

    # Exceptions cannot cross Gmsh's C callback boundary. Surface the first
    # error to the caller once control returns to Python.
    failure = None

    def size(dim, tag, x, y, z, lc):
        nonlocal failure
        if failure is None:
            try:
                target = h * float(multiplier(x, y, z))
                if not isfinite(target) or target <= 0:
                    raise ValueError("Rod mesh target length must be finite and positive")
                return target
            except Exception as exc:
                failure = exc
        return h

    with TemporaryDirectory() as tmp:
        brep = Path(tmp) / "Rod.brep"
        with ZipFile(cad) as archive:
            brep.write_bytes(archive.read("Rod.Shape.brp"))
        owned = not gmsh.isInitialized()
        if owned:
            gmsh.initialize([], readConfigFiles=False)
        previous = gmsh.model.getCurrent()
        saved = {} if owned else {k: gmsh.option.getNumber(k) for k in _OPTIONS}
        gmsh.model.add(f"rod-{uuid4().hex}")
        try:
            for key, value in _OPTIONS.items():
                gmsh.option.setNumber(key, value)
            gmsh.model.occ.importShapes(str(brep), format="brep")
            gmsh.model.occ.synchronize()
            volumes = gmsh.model.getEntities(3)
            if len(volumes) != 1:
                raise ValueError(f"Expected one Rod solid, found {len(volumes)}")
            gmsh.model.mesh.setSizeCallback(size)
            gmsh.model.mesh.generate(3)
            if failure is not None:
                raise failure
            return _tetrahedra(volumes[0][1])
        finally:
            gmsh.model.mesh.removeSizeCallback()
            if owned:
                gmsh.finalize()
            else:
                gmsh.model.remove()
                gmsh.model.setCurrent(previous)
                for key, value in saved.items():
                    gmsh.option.setNumber(key, value)
