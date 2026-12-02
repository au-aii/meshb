"""Conforming bisection of complete edge stars on an affine tetrahedral solid."""

from collections import defaultdict

import numpy as np


LOCAL_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
LOCAL_FACES = np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])


def cell_volumes(points, tets):
    corners = points[tets]
    return np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6


def refine_budget(points, tets, indicators, target_elements):
    """Return points, tets, original cell indices, and midpoint endpoint indices.

    Each split bisects every cell sharing the chosen edge, preserving a conforming
    fixed polyhedral domain. The cell indicator determines marking order. Equal
    indicators prefer larger cells. A child's mark is reduced with its volume.
    The target may be missed by a few cells because stars must be split whole.
    """
    points = np.asarray(points, dtype=float)
    tets = np.asarray(tets)
    marks = np.asarray(indicators, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite N x 3 coordinates.")
    if tets.ndim != 2 or tets.shape[1] != 4 or not len(tets):
        raise ValueError("Expected a nonempty M x 4 tetrahedron array.")
    if tets.dtype.kind not in "iu" or tets.min() < 0 or tets.max() >= len(points):
        raise ValueError("Tetrahedron connectivity contains invalid node indices.")
    if marks.shape != (len(tets),) or not np.isfinite(marks).all() or marks.min() < 0:
        raise ValueError("Expected one finite nonnegative indicator per cell.")
    if int(target_elements) != target_elements or target_elements < len(tets):
        raise ValueError("Target count must be an integer at least the starting count.")
    tets = tets.astype(np.int64, copy=False)
    original_vol = cell_volumes(points, tets)
    if original_vol.min() <= 0:
        raise ValueError("Degenerate original tetrahedron.")
    parents = np.arange(len(tets))
    split_edges = []
    while len(tets) < target_elements:
        volumes = cell_volumes(points, tets)
        priority = marks[parents] * (volumes / original_vol[parents])
        cell_edges = np.sort(tets[:, LOCAL_EDGES], axis=2)
        edge_keys = cell_edges[:, :, 0] * len(points) + cell_edges[:, :, 1]
        delta = points[cell_edges[:, :, 0]] - points[cell_edges[:, :, 1]]
        length2 = np.einsum("ijk,ijk->ij", delta, delta)
        longest = np.argmax(length2, axis=1)
        keys = edge_keys[np.arange(len(tets)), longest]
        order = np.lexsort((keys, -volumes, -priority))
        sorted_slots = np.argsort(edge_keys.ravel(), kind="stable")
        sorted_keys = edge_keys.ravel()[sorted_slots]
        lo = np.searchsorted(sorted_keys, keys, side="left")
        hi = np.searchsorted(sorted_keys, keys, side="right")
        occupied = np.zeros(len(tets), dtype=bool)
        chosen = []
        used_cells = []
        new_edges = []
        need = int(target_elements) - len(tets)
        for cell in order:
            if occupied[cell]:
                continue
            star = sorted_slots[lo[cell]:hi[cell]] // len(LOCAL_EDGES)
            if occupied[star].any() or len(star) > 2 * need:
                continue
            midpoint = len(points) + len(new_edges)
            endpoints = cell_edges[cell, longest[cell]]
            new_edges.append(endpoints)
            used_cells.append(star)
            chosen.append(np.tile([endpoints[0], endpoints[1], midpoint], (len(star), 1)))
            occupied[star] = True
            need -= len(star)
            if need <= 0:
                break
        if not new_edges:
            break
        edge_array = np.asarray(new_edges)
        split_edges.append(edge_array)
        points = np.vstack([points, points[edge_array].mean(axis=1)])
        used = np.concatenate(used_cells)
        replacements = np.concatenate(chosen)
        children0 = tets[used].copy()
        children1 = tets[used].copy()
        row0, col0 = np.where(children0 == replacements[:, :1])
        row1, col1 = np.where(children1 == replacements[:, 1:2])
        children0[row0, col0] = replacements[row0, 2]
        children1[row1, col1] = replacements[row1, 2]
        tets = np.vstack([tets[~occupied], children0, children1])
        parents = np.concatenate([parents[~occupied], parents[used], parents[used]])
    edges = np.vstack(split_edges) if split_edges else np.empty((0, 2), dtype=int)
    if abs(len(tets) - target_elements) > 0.05 * target_elements:
        raise ValueError(f"Unable to match target {target_elements}: {len(tets)} cells.")
    return points, tets, parents, edges


def split_surface(triangles, first_new_node, edge_parents):
    """Replay the midpoint splits on tagged triangles; return faces and ancestry."""
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    faces = {i: tuple(row) for i, row in enumerate(triangles)}
    ancestor = {i: i for i in faces}
    incidence = defaultdict(set)

    def triangle_edges(face):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            yield tuple(sorted((face[i], face[j])))

    for i, face in faces.items():
        for edge in triangle_edges(face):
            incidence[edge].add(i)
    next_id = len(faces)
    for i, endpoints in enumerate(edge_parents):
        a, b = sorted(endpoints)
        mid = first_new_node + i
        for index in sorted(incidence.get((a, b), ())):
            old = faces.pop(index)
            parent = ancestor.pop(index)
            for edge in triangle_edges(old):
                incidence[edge].discard(index)
            for end in (a, b):
                child = tuple(mid if node == end else node for node in old)
                faces[next_id] = child
                ancestor[next_id] = parent
                for edge in triangle_edges(child):
                    incidence[edge].add(next_id)
                next_id += 1
    return (np.asarray(list(faces.values()), dtype=np.int64).reshape(-1, 3),
            np.asarray(list(ancestor.values()), dtype=np.int64))


def boundary_faces(tets):
    """Return exterior triangles; reject interior facets with >2 incident tets."""
    faces = np.sort(np.asarray(tets)[:, LOCAL_FACES].reshape(-1, 3), axis=1)
    faces, counts = np.unique(faces, return_counts=True, axis=0)
    if np.any(counts > 2):
        raise ValueError("Non-manifold tetrahedral facet.")
    return faces[counts == 1]


def validate_refinement(points, tets, new_points, new_tets, parent_cells, edge_parents):
    """Verify domain volume per parent and exact replay of every exterior facet."""
    coarse_vol = cell_volumes(points, tets)
    fine_vol = cell_volumes(new_points, new_tets)
    summed = np.bincount(parent_cells, weights=fine_vol, minlength=len(tets))
    if fine_vol.min() <= 0 or not np.allclose(summed / coarse_vol, 1, rtol=1e-9, atol=0):
        raise ValueError("The refined tetrahedra do not preserve every parent volume.")
    old_faces = boundary_faces(tets)
    expected, _ = split_surface(old_faces, len(points), edge_parents)
    actual = boundary_faces(new_tets)
    expected = np.unique(np.sort(expected, axis=1), axis=0)
    if not np.array_equal(expected, actual):
        raise ValueError("Boundary replay differs from actual mesh; possible hanging faces.")
    return dict(volume=float(fine_vol.sum()), minimum_tet_volume=float(fine_vol.min()),
                max_relative_parent_volume_error=float(np.max(np.abs(summed / coarse_vol - 1))),
                original_boundary_faces=len(old_faces), refined_boundary_faces=len(actual))
