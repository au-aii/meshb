"""Solution-informed sizing for a coarse P1 tetrahedral displacement field."""

from collections.abc import Callable

import numpy as np
from scipy.spatial import cKDTree


def _grid_rule(points, values, typical_edge):
    lower = points.min(axis=0)
    span = points.max(axis=0) - lower
    pitch = max(0.5 * typical_edge, span.max() / 96)
    cells = np.maximum(1, np.ceil(span / pitch).astype(int))
    axes = [np.linspace(lo, lo + extent, n + 1) for lo, extent, n in zip(lower, span, cells)]
    grid = np.empty(cells + 1)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), axis=-1)
    queries = np.empty((*yz.shape[:2], 3))
    queries[:, :, 1:] = yz
    tree = cKDTree(points)
    for i, x in enumerate(axes[0]):
        queries[:, :, 0] = x
        dist, ids = tree.query(queries, k=4)
        # Inverse-square averaging extends the field to CAD boundary queries.
        dist = np.maximum(dist, pitch * 1e-12)
        weights = (dist[..., :1] / dist) ** 2
        grid[i] = np.sum(values[ids] * weights, axis=-1) / weights.sum(axis=-1)

    x0, y0, z0 = map(float, lower)
    sx, sy, sz = map(float, cells / span)
    nx, ny, nz = map(int, cells)

    def size(x, y, z):
        gx = min(nx, max(0.0, (x - x0) * sx))
        gy = min(ny, max(0.0, (y - y0) * sy))
        gz = min(nz, max(0.0, (z - z0) * sz))
        i, j, k = min(int(gx), nx - 1), min(int(gy), ny - 1), min(int(gz), nz - 1)
        a, b, c = gx - i, gy - j, gz - k
        left = (1 - b) * ((1 - c) * grid[i, j, k] + c * grid[i, j, k+1])
        left += b * ((1 - c) * grid[i, j+1, k] + c * grid[i, j+1, k+1])
        right = (1 - b) * ((1 - c) * grid[i+1, j, k] + c * grid[i+1, j, k+1])
        right += b * ((1 - c) * grid[i+1, j+1, k] + c * grid[i+1, j+1, k+1])
        return float((1 - a) * left + a * right)

    return size


def build_size_rule(p, t, displ) -> Callable[[float, float, float], float]:
    """Build a dimensionless [0.6, 1.3] edge-length multiplier queried in mm.

    p and displ are (N, 3) coordinates and displacements in mm. t is (M, 4)
    zero-based connectivity. At each node, recover the volume-weighted mean
    strain of its tetrahedra and take their weighted RMS deviation from it.
    Map zero to 1.3 and the 90th percentile of nonzero deviations to 0.6,
    clipping above it. An affine displacement gives a neutral multiplier of 1.
    """
    p = np.asarray(p, dtype=float)
    t = np.asarray(t)
    displ = np.asarray(displ, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or displ.shape != p.shape:
        raise ValueError("p and displ must both have shape (N, 3)")
    if not np.isfinite(p).all() or not np.isfinite(displ).all():
        raise ValueError("Coordinates and displacements must be finite")
    if t.ndim != 2 or t.shape[1] != 4 or not len(t) or t.dtype.kind not in "iu":
        raise ValueError("t must be a nonempty integer array of shape (M, 4)")
    if t.min() < 0 or t.max() >= len(p):
        raise ValueError("Tetrahedron indices must be zero-based indices into p")

    xyz = p[t]
    u = displ[t]
    edges = xyz[:, 1:] - xyz[:, :1]
    volume = np.abs(np.linalg.det(edges)) / 6
    if np.any(volume == 0):
        raise ValueError("Zero-volume tetrahedron in coarse mesh")
    gradient = np.linalg.solve(edges, u[:, 1:] - u[:, :1])
    strain = 0.5 * (gradient + gradient.transpose(0, 2, 1))

    weight = np.zeros(len(p))
    recovered = np.zeros((len(p), 3, 3))
    weighted_strain = volume[:, None, None] * strain
    for nodes in t.T:
        np.add.at(weight, nodes, volume)
        np.add.at(recovered, nodes, weighted_strain)
    used = weight > 0
    recovered[used] /= weight[used, None, None]
    variance = np.zeros(len(p))
    for nodes in t.T:
        delta = strain - recovered[nodes]
        np.add.at(variance, nodes, volume * np.einsum("mij,mij->m", delta, delta))
    indicator = np.sqrt(variance[used] / weight[used])

    typical_edge = np.cbrt(6 * np.median(volume))
    # Percentile normalization would otherwise amplify affine-field roundoff.
    noise = 128 * np.finfo(float).eps * max(abs(gradient).max(), abs(u).max() / typical_edge)
    indicator[indicator <= noise] = 0
    positive = indicator[indicator > 0]
    if not len(positive):
        return lambda x, y, z: 1.0
    scale = np.percentile(positive, 90)
    values = 1.3 - 0.7 * np.minimum(indicator / scale, 1.0)
    return _grid_rule(p[used], values, typical_edge)
