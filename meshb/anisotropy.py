"""Learned 2D metric. The short axis follows the dominant recovered stress gradient."""
import math

import gmsh
import numpy as np
from scipy.interpolate import NearestNDInterpolator
from scipy.ndimage import gaussian_filter

from . import evaluator, mesher, sizing
from .geometry import H, W


MAX_RATIO = 3.


def teacher(problem):
    log_size, coarse = evaluator.amr(problem, 1000, iters=2)
    xy = coarse.p[coarse.t]
    stress = coarse.sigma_nodal[coarse.t]
    grad = np.linalg.solve(xy[:, 1:] - xy[:, :1], stress[:, 1:] - stress[:, :1])
    # Symmetric stress has two equal off-diagonal components in its Frobenius norm.
    grad[:, :, 2] *= math.sqrt(2)
    structure = grad @ grad.swapaxes(1, 2)
    smoothed = gaussian_filter(
        NearestNDInterpolator(xy.mean(axis=1), structure.reshape(-1, 4))(sizing.GX, sizing.GY),
        sigma=(1, 1, 0),
    ).reshape(sizing.NY, sizing.NX, 2, 2)
    values, vectors = np.linalg.eigh(smoothed)
    floor = max(float(np.median(values[:, :, 1][sizing.domain_mask(problem)])), 1e-12)
    strength = np.clip(.25 * np.log((values[..., 1] + floor) /
                                    (np.maximum(values[..., 0], 0) + floor)), 0, math.log(MAX_RATIO))
    nx, ny = vectors[..., 0, 1], vectors[..., 1, 1]
    return np.stack([log_size, strength * (nx**2 - ny**2), strength * 2 * nx * ny])


def metric_components(fields, scale):
    log_size, cos2, sin2 = fields
    strength = np.hypot(cos2, sin2)
    clipped = np.minimum(strength, math.log(MAX_RATIO))
    direction_scale = np.sinh(clipped) / np.maximum(strength, 1e-15)
    avg = np.cosh(clipped)
    inverse_area = np.exp(-2 * log_size) / scale**2
    return (inverse_area * (avg + direction_scale * cos2),
            inverse_area * direction_scale * sin2,
            inverse_area * (avg - direction_scale * cos2))


def tensor_view(fields, scale):
    xx, xy, yy = metric_components(fields, scale)
    # Pad to the exact domain edges. Sampling every second pixel keeps the
    # list-based background mesh compact for repeated budget calibration.
    cols = np.r_[0, np.arange(0, sizing.NX, 2), sizing.NX - 1]
    rows = np.r_[0, np.arange(0, sizing.NY, 2), sizing.NY - 1]
    x, y = np.meshgrid(np.r_[0, sizing.XS[::2], W], np.r_[0, sizing.YS[::2], H])
    grid = np.arange(x.size).reshape(x.shape)
    ll, lr, ul, ur = (a.ravel() for a in
                      (grid[:-1,:-1], grid[:-1,1:], grid[1:,:-1], grid[1:,1:]))
    indices = np.vstack([np.column_stack([ll, lr, ur]), np.column_stack([ll, ur, ul])])
    coords = np.stack([x, y, np.zeros_like(x)]).reshape(3, -1)
    tensor = np.zeros((x.size, 9))
    for component, values in [(0, xx), (1, xy), (3, xy), (4, yy)]:
        tensor[:, component] = values[np.ix_(rows, cols)].ravel()
    tensor[:, 8] = 1
    data = np.column_stack([coords[k][indices] for k in range(3)] +
                           [tensor[indices].reshape(len(indices), -1)])
    tag = gmsh.view.add("metric")
    gmsh.view.addListData(tag, "TT", len(indices), data.ravel())
    return tag


def triangulate(problem, fields, scale):
    mesher.build_plate(problem)
    gmsh.model.mesh.removeSizeCallback()
    options = {"Mesh.Algorithm": 7, "Mesh.AnisoMax": 10, "Mesh.SmoothRatio": 2,
               "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.MeshSizeFromCurvature": 0,
               "Mesh.MeshSizeFromPoints": 0}
    saved = {key: gmsh.option.getNumber(key) for key in options}
    tag = tensor_view(fields, scale)
    try:
        for key, val in options.items():
            gmsh.option.setNumber(key, val)
        field = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(field, "ViewTag", tag)
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        gmsh.model.mesh.generate(2)
        return mesher.current_triangles()
    finally:
        gmsh.view.remove(tag)
        for key, val in saved.items():
            gmsh.option.setNumber(key, val)


def at_budget(problem, fields, budget):
    fields = np.array(fields, dtype=float, copy=True)
    mask = sizing.domain_mask(problem)
    fields[0] = np.clip(sizing.normalize(fields[0], mask), -1.75, 1.75)
    scale = math.sqrt(sizing.estimated_count(fields[0], mask) / budget)
    trials = []
    for _ in range(12):
        p, t = triangulate(problem, fields, scale)
        trials.append({"scale": scale, "triangles": len(t)})
        if abs(len(t) - budget) <= .05 * budget:
            return p, t, trials
        scale *= math.sqrt(len(t) / budget)
    raise ValueError(f"Metric missed {budget} element budget: {trials}")


def triangle_shapes(p, t):
    points = p[t]
    centered = points - points.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(centered.swapaxes(1, 2) @ centered)
    aspect = np.sqrt(values[:, 1] / values[:, 0])
    return aspect, vectors[:, :, 1]
