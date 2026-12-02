"""Static P1 tetrahedral elasticity for the connecting-rod body (N, mm, MPa)."""

from time import perf_counter

import numpy as np
from scipy.sparse.linalg import cg, spsolve
from skfem import Basis, ElementTetP1, ElementVector, MeshTet
from skfem.models.elasticity import lame_parameters, linear_elasticity


E_MPA, NU, FORCE_N = 210000.0, 0.3, 1000.0
LAM, MU = lame_parameters(E_MPA, NU)


def _element_geometry(p, t):
    xyz = p[t]
    e1, e2, e3 = (xyz[:, i] - xyz[:, 0] for i in (1, 2, 3))
    cofactors = np.stack([np.cross(e2, e3), np.cross(e3, e1), np.cross(e1, e2)], axis=1)
    det = np.einsum("ij,ij->i", e1, cofactors[:, 0])
    vol = np.abs(det) / 6.0
    edge_sq = sum(np.einsum("ij,ij->i", edge, edge)
                  for edge in (e1, e2, e3, e1 - e2, e2 - e3, e3 - e1))
    if (vol <= 0).any() or not np.isfinite(vol).all():
        raise ValueError("Mesh contains zero or non-finite tetrahedron volumes (mm^3)")
    quality = 12.0 * (3.0 * vol) ** (2.0 / 3.0) / edge_sq
    if not np.isfinite(quality).all() or quality.min() < 1e-10:
        raise ValueError("Numerically degenerate tetrahedron (mean-ratio quality)")
    g123 = cofactors / det[:, None, None]
    grads = np.concatenate([-g123.sum(axis=1, keepdims=True), g123], axis=1)
    return grads, vol, quality


def _bore_wall(p, boundary, center_x, radius):
    radial = np.hypot(p[:, 0] - center_x, p[:, 1])
    on_circle = np.isclose(radial, radius, rtol=0, atol=1e-4)
    faces = boundary[on_circle[boundary].all(axis=1)]
    xyz = p[faces]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    radial_xy = xyz[:, :, :2].mean(axis=1) - [center_x, 0.0]
    center_r = np.linalg.norm(radial_xy, axis=1)
    # A wall facet spans neighbouring points on the circle. Rim-only end faces
    # have axial normals; the cylindrical facet normals are primarily radial.
    radial_component = np.abs(np.einsum("ij,ij->i", normal[:, :2], radial_xy))
    wall = (center_r >= 0.5 * radius) & (radial_component > 0.5 * double_area * center_r)
    if not wall.any():
        raise ValueError(f"No cylindrical wall at x={center_x:g} mm, radius={radius:g} mm")
    return faces[wall], 0.5 * double_area[wall]


def _solve_free(matrix, rhs, xyz):
    try:
        import pyamg
    except ImportError:
        pyamg = None
    if pyamg is None or len(rhs) < 4000:
        return spsolve(matrix, rhs), 0

    matrix = matrix.tobsr(blocksize=(3, 3))
    positions = xyz - xyz.mean(axis=0)
    modes = np.zeros((len(xyz), 3, 6))
    modes[:, :, :3] = np.eye(3)
    for axis in range(3):
        modes[:, :, 3 + axis] = np.cross(np.eye(3)[axis], positions)
    modes = modes.reshape(-1, 6)
    modes /= np.linalg.norm(modes, axis=0)
    amg = pyamg.smoothed_aggregation_solver(matrix, B=modes, symmetry="symmetric")
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    u, info = cg(matrix, rhs, M=amg.aspreconditioner(), atol=0.0, rtol=1e-9,
                 maxiter=1000, callback=count)
    if info != 0:
        raise RuntimeError(f"Elasticity CG failed to converge (info={info})")
    return u, iterations


def solve(p, t, angle, return_u=False):
    """Apply 1000 N at angle (degrees from +x towards +y), with the big bore fixed.

    p is (nodes, 3) in mm; t is (elements, 4) with zero-based node indices.
    Web membership uses tet centroids; p95 is the inverse volume-weighted CDF.
    peak_mpa is the maximum raw element stress over the whole body. If return_u
    is true, also return nodal displacements in mm in the original node order.
    """
    started = perf_counter()
    p = np.asarray(p, dtype=float)
    t = np.asarray(t)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite (n, 3) node coordinates in mm")
    if (t.ndim != 2 or t.shape[1] != 4 or not t.size or t.dtype.kind not in "iu"
            or t.min() < 0 or t.max() >= len(p)):
        raise ValueError("Expected (nTet, 4) zero-based integer node indices")
    if len(np.unique(t)) != len(p):
        raise ValueError("Expected only nodes used by the rod body tetrahedra")
    if not np.isfinite(angle):
        raise ValueError("Load angle must be finite (degrees)")
    grads, vol, quality = _element_geometry(p, t)
    web_x = p[:, 0][t].mean(axis=1)
    web = (web_x >= 30.0) & (web_x <= 105.0)
    if not web.any():
        raise ValueError("Web contains no element centroids in 30 <= x <= 105 mm")

    mesh = MeshTet(p.T.copy(), t.T.copy(), sort_t=False)
    boundary = mesh.facets[:, mesh.boundary_facets()].T
    small, areas = _bore_wall(p, boundary, 0.0, 14.0)
    big, clamp_areas = _bore_wall(p, boundary, 145.0, 27.0)
    clamp = np.unique(big)
    free_nodes = np.ones(len(p), dtype=bool)
    free_nodes[clamp] = False
    free = np.flatnonzero(np.repeat(free_nodes, 3))
    theta = np.deg2rad(float(angle) % 360.0)
    target = FORCE_N * np.array([np.cos(theta), np.sin(theta), 0.0])
    weights = np.bincount(small.ravel(), weights=np.repeat(areas / 3.0, 3), minlength=len(p))
    load = (weights / areas.sum())[:, None] * target

    # Constant P1 strains make a single centroid integration point exact.
    quad = (np.full((3, 1), 0.25), np.array([1.0 / 6.0]))
    basis = Basis(mesh, ElementVector(ElementTetP1()), quadrature=quad)
    stiffness = linear_elasticity(LAM, MU).assemble(basis)
    rhs = load.ravel()[free]
    u = np.zeros(p.shape)
    u.ravel()[free], iterations = _solve_free(stiffness[free][:, free], rhs, p[free_nodes])
    imbalance = (stiffness @ u.ravel()).reshape(-1, 3) - load
    relative_residual = np.linalg.norm(imbalance[free_nodes]) / np.linalg.norm(rhs)
    reaction = imbalance[clamp].sum(axis=0)
    resultant = load.sum(axis=0)
    force_error = np.linalg.norm(reaction + resultant)
    if (not np.isfinite(u).all() or not np.isfinite(relative_residual)
            or relative_residual > 1e-8 or force_error > 1e-6 * FORCE_N
            or np.linalg.norm(resultant - target) > 1e-10 * FORCE_N):
        raise RuntimeError(f"Force check failed: residual={relative_residual:g}, imbalance={force_error:g} N")

    grad_u = np.einsum("eai,eaj->eij", u[t], grads)
    strain = (grad_u + grad_u.swapaxes(1, 2)) * 0.5
    trace = np.trace(strain, axis1=1, axis2=2)
    stress = 2.0 * MU * strain + LAM * trace[:, None, None] * np.eye(3)
    dev = 2.0 * MU * (strain - (trace / 3.0)[:, None, None] * np.eye(3))
    vm = np.sqrt(1.5 * np.einsum("eij,eij->e", dev, dev))
    web_vm, web_vol = vm[web], vol[web]
    order = np.argsort(web_vm)
    cum_vol = np.cumsum(web_vol[order])
    p95 = web_vm[order[np.searchsorted(cum_vol, 0.95 * cum_vol[-1])]]
    work = np.einsum("ij,ij->", load, u)
    energy = 0.5 * np.einsum("e,eij,eij->", vol, stress, strain)
    if (not np.isfinite(vm).all() or not np.isfinite(energy) or work <= 0
            or not np.isclose(2.0 * energy, work, rtol=1e-7, atol=0.0)):
        raise RuntimeError(f"Energy check failed: 2U={2 * energy:g}, load work={work:g} N mm")
    result = {
        "displacement_mm": float(work / FORCE_N),
        "web_p95_mpa": float(p95),
        "peak_mpa": float(vm.max()),
        "web_peak_mpa": float(web_vm.max()),
        "traction_resultant_n": resultant.tolist(),
        "reaction_resultant_n": reaction.tolist(),
        "force_imbalance_n": float(force_error),
        "relative_residual": float(relative_residual),
        "strain_energy_n_mm": float(energy),
        "load_work_n_mm": float(work),
        "small_bore_area_mm2": float(areas.sum()),
        "big_bore_area_mm2": float(clamp_areas.sum()),
        "small_bore_facets": len(small),
        "big_bore_facets": len(big),
        "clamped_nodes": len(clamp),
        "n_nodes": len(p),
        "n_tets": len(t),
        "volume_mm3": float(vol.sum()),
        "web_volume_mm3": float(cum_vol[-1]),
        "min_tet_volume_mm3": float(vol.min()),
        "min_mean_ratio_quality": float(quality.min()),
        "cg_iterations": iterations,
        "solve_seconds": perf_counter() - started,
    }
    return (result, u) if return_u else result
