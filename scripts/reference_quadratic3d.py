"""Independent verification on curved quadratic tets. Only the central-hole tension case."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reference_convergence3d import compare_levels
from scripts.reference_ring3d import LEVELS, ring_mesh
from scripts.benchmark_solver3d import problem, save_json, source_hash
from meshb3d.geometry import H, T, W, near_features3d
from meshb3d.fem import E, NU, von_mises3d

import numpy as np
import psutil
import pyamg
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import cg
from skfem import ElementTetP2, MeshTet, MeshTet2
from skfem.quadrature import get_quadrature_tet


def basis_gradients(points):
    element = ElementTetP2()
    return np.stack([element.lbasis(points, i)[1].T for i in range(10)], axis=1)


def gradients(x, dr):
    jac = np.einsum("bni,qnj->bqij", x, dr)
    det = np.linalg.det(jac)
    linear_det = np.linalg.det(x[:, 1:4] - x[:, :1])
    if np.any(det * np.sign(linear_det)[:, None] <= 1e-14):
        raise ArithmeticError("Inverted quadratic mapping")
    return np.einsum("qnk,bqki->bqni", dr, np.linalg.inv(jac)), abs(det)


def make_mesh(dims, quarter=True, hole=True):
    if hole:
        p, tet, _ = ring_mesh(*dims)
    else:
        m = MeshTet.init_tensor(np.linspace(0, W, 5), np.linspace(0, H, 5), np.linspace(0, T, 5))
        p, tet = m.p.T, m.t.T
    if quarter:
        cent = p[tet].mean(axis=1)
        keep = (cent[:, 1] > H / 2) & (cent[:, 2] > T / 2)
        ids, compact = np.unique(tet[keep], return_inverse=True)
        p, tet = p[ids], compact.reshape(-1, 4)
    lin = MeshTet(p.T.copy(), tet.T.copy())
    mesh = MeshTet2.from_mesh(lin)
    xyz = mesh.p.T.copy()
    if hole:
        rad = np.hypot(lin.p[0] - W / 2, lin.p[1] - H / 2)
        wall = np.isclose(rad[lin.edges], .1).all(axis=0)
        mid = mesh.dofs.edge_dofs[0, wall]
        axis = np.array([W / 2, H / 2])
        v = xyz[mid, :2] - axis
        xyz[mid, :2] = axis + .1 * v / np.linalg.norm(v, axis=1)[:, None]
    return lin, mesh, xyz


def solve_case(dims, quarter=True, hole=True, nu=NU, order=5):
    started = time.perf_counter()
    lin, mesh, xyz = make_mesh(dims, quarter, hole)
    return solve_on_mesh(lin, mesh, xyz, problem("hole") if hole else problem("bend"),
                         quarter=quarter, nu=nu, order=order, patch=not hole, started=started)


def solve_on_mesh(lin, mesh, xyz, prob, *, quarter=False, nu=NU, order=5, patch=False, started=None):
    if started is None:
        started = time.perf_counter()
    traction = np.array([1., 0., 0.]) if patch else np.asarray(prob.traction)
    elems = mesh.dofs.element_dofs.T
    n = len(xyz)
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    c = np.diag([2 * mu] * 3 + [mu] * 3)
    c[:3, :3] += lam
    qp, qw = get_quadrature_tet(order)
    dr = basis_gradients(qp)
    k = csr_matrix((3 * n, 3 * n))
    vol = np.empty(len(elems))
    for begin in range(0, len(elems), 384):
        nodes = elems[begin:begin + 384]
        g, det = gradients(xyz[nodes], dr)
        w = det * qw
        vol[begin:begin + len(nodes)] = w.sum(axis=1)
        b = np.zeros((*w.shape, 6, 30))
        for i in range(3):
            b[:, :, i, i::3] = g[:, :, :, i]
        for row, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)), 3):
            b[:, :, row, i::3], b[:, :, row, j::3] = g[:, :, :, j], g[:, :, :, i]
        cb = (c @ b) * w[:, :, None, None]
        ke = b.reshape(len(nodes), -1, 30).transpose(0, 2, 1) @ cb.reshape(len(nodes), -1, 30)
        glob = (3 * nodes[:, :, None] + np.arange(3)).reshape(-1, 30)
        rows = np.broadcast_to(glob[:, :, None], ke.shape).ravel()
        cols = np.broadcast_to(glob[:, None, :], ke.shape).ravel()
        k += coo_matrix((ke.ravel(), (rows, cols)), shape=k.shape).tocsr()
    right = lin.facets_satisfying(lambda x: x[0] > W - 1e-9, boundaries_only=True)
    verts = lin.p.T[lin.facets[:, right].T]
    areas = np.linalg.norm(np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0]), axis=1) / 2
    f = np.zeros((n, 3))
    for edge in mesh.dofs.edge_dofs[0, lin.f2e[:, right]]:
        np.add.at(f, edge, areas[:, None] * traction / 3)
    scale = 4 if quarter else 1
    if not np.allclose(f.sum(axis=0) * scale, H * T * traction, atol=1e-10):
        raise ValueError("Incorrect resultant traction")
    fixed = np.broadcast_to(np.isclose(xyz[:, :1], 0), (n, 3)).copy()
    if quarter:
        fixed[:, 1] |= np.isclose(xyz[:, 1], H / 2)
        fixed[:, 2] |= np.isclose(xyz[:, 2], T / 2)
    free = ~fixed.ravel()
    a = k[free][:, free].tocsr()
    del k
    rhs = f.ravel()[free]
    rigid = np.zeros((n, 3, 6))
    for i in range(3):
        rigid[:, i, i] = 1
        rigid[:, :, 3 + i] = np.cross(np.eye(3)[i], xyz - xyz.mean(axis=0))
    candidates = rigid.reshape(-1, 6)[free]
    candidates /= np.linalg.norm(candidates, axis=0)
    np.random.seed(0)
    mg = pyamg.smoothed_aggregation_solver(a, B=candidates, symmetry="symmetric")
    u = np.zeros_like(f)
    solution, info = cg(a, rhs, M=mg.aspreconditioner(), rtol=1e-10, atol=0., maxiter=1500)
    residual = float(np.linalg.norm(a @ solution - rhs) / np.linalg.norm(rhs))
    if info or not np.isfinite(residual) or residual > 1e-8:
        raise ArithmeticError(f"CG info={info}, residual={residual}")
    u.ravel()[free] = solution
    del a, mg
    dr = basis_gradients(ElementTetP2().doflocs.T)
    sigma = np.zeros((n, 3, 3))
    weights = np.bincount(elems.ravel(), weights=np.repeat(vol, 10), minlength=n)
    for begin in range(0, len(elems), 384):
        nodes = elems[begin:begin + 384]
        g, _ = gradients(xyz[nodes], dr)
        gu = np.einsum("bni,bqnj->bqij", u[nodes], g)
        sig = mu * (gu + gu.swapaxes(2, 3)) + lam * np.trace(gu, axis1=2, axis2=3)[:, :, None, None] * np.eye(3)
        np.add.at(sigma, nodes.ravel(), (sig * vol[begin:begin + len(nodes), None, None, None]).reshape(-1, 3, 3))
    sigma /= weights[:, None, None]
    if quarter:
        for normal, mid in ((1, H / 2), (2, T / 2)):
            plane = np.isclose(xyz[:, normal], mid)
            for tang in range(3):
                if tang != normal:
                    sigma[plane, normal, tang] = sigma[plane, tang, normal] = 0
    vm = von_mises3d(sigma)
    roi = near_features3d(prob, *xyz.T) if not patch else np.ones(n, bool)
    rnodes = np.flatnonzero(roi)
    peak = rnodes[np.argmax(vm[roi])]
    near = xyz[roi & (vm >= .995 * vm[peak]), 2]
    entry = dict(elements=len(elems), full_equivalent_elements=scale * len(elems), dofs=3 * n,
                 peak=float(vm[peak]), peak_xyz=xyz[peak].tolist(),
                 mid_peak=float(vm[roi & (abs(xyz[:, 2] - T / 2) <= .05 * T)].max()),
                 peak_995_fraction_thickness_range=[float(near.min()/T),float(near.max()/T)],
                 energy=float((f*u).sum() * scale / 2), residual=residual,
                 full_volume=float(vol.sum()*scale), seconds=time.perf_counter()-started,
                 peak_process_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None))
    if patch:
        exact = np.zeros_like(u)
        exact[:, 0] = xyz[:, 0]
        entry["patch_max_displacement_error"] = float(abs(u - exact).max())
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/reference3d_r3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "results.json"
    src = [Path(__file__), Path(__file__).with_name("reference_ring3d.py"),
           Path(__file__).with_name("reference_convergence3d.py")]
    cfg = dict(orders=[5, 6], sources=[hashlib.sha256(p.read_bytes()).hexdigest() for p in src],
               full_equivalent_budgets=[20000, 80000, 200000], nu=NU, E=E, dependency_hash=source_hash(),
               packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "scikit-fem", "pyamg")})
    result = json.loads(record.read_text(encoding="utf-8")) if record.exists() else dict(config=cfg, levels={})
    if result["config"] != cfg:
        raise ValueError("Source mismatch")
    try:
        if "checks" not in result:
            patch = solve_case(None, hole=False, nu=0.)
            if (patch["patch_max_displacement_error"] > 1e-7 or abs(patch["energy"] - .4) > 1e-7
                    or abs(patch["peak"] - 1) > 1e-7):
                raise ValueError(f"Patch test failed: {patch}")
            coarse = (32, 4, 4)
            small = solve_case(coarse)
            whole = solve_case(coarse, quarter=False)
            quadrature = solve_case(coarse, order=6)
            for case, tol in ((whole, 1e-7), (quadrature, 1e-3)):
                if max(abs(case[k] / small[k] - 1) for k in ("peak","mid_peak","energy")) > tol:
                    raise ValueError(f"Full-domain or quadrature check failed: {case}, {small}")
            result["checks"] = dict(patch=patch, quarter=small, full=whole, quadrature_order6=quadrature)
            save_json(record, result)
        for budget in cfg["full_equivalent_budgets"]:
            key = str(budget)
            if key not in result["levels"]:
                print(f"Starting P2 full equivalent {budget}", flush=True)
                result["levels"][key] = solve_case(LEVELS[budget])
                save_json(record, result)
                print(f"{budget}: peak={result['levels'][key]['peak']:.6f}", flush=True)
        result["decision"] = compare_levels(result["levels"]["80000"], result["levels"]["200000"])
        save_json(record, result)
        print(result["decision"], flush=True)
        return 0 if result["decision"]["passed"] else 2
    except Exception as exc:
        result.setdefault("errors", []).append(str(exc))
        save_json(record, result)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
