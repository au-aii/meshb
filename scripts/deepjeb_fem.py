"""Linear isotropic elasticity for the fixed-width, single-solid DeepJEB decks.

Lengths are mm, forces are N, stresses are MPa. The original RBE3 is restricted
to the published translational, equally weighted independent nodes.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import re
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg, spsolve

from deepjeb_mesh import boundary_faces, split_surface


EDGES = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)])
DL = np.vstack((-np.ones(3), np.eye(3)))
PREFIX = {"vertical": "ver", "horizontal": "hor", "diagonal": "dia", "torsion": "tor"}


@dataclass
class Deck:
    ids: np.ndarray
    points: np.ndarray
    tet_ids: np.ndarray
    fixed_ids: np.ndarray
    lug_ids: np.ndarray
    center: np.ndarray
    young: float
    nu: float
    wrenches: dict


@dataclass
class Solution:
    displacement: np.ndarray
    nodal_vm: np.ndarray
    element_eta: np.ndarray
    metrics: dict


def nastran_float(s):
    return float(re.sub(r"(?<=[0-9.])([+-]\d+)$", r"E\1", s.replace("D", "E")))


def cards(path, subcases):
    name, fields, case, bulk = "", [], {}, False
    with open(path, encoding="ascii") as src:
        for line in src:
            line = line.split("$", 1)[0].rstrip()
            if not line:
                continue
            if not bulk:
                if line.startswith("SUBCASE"):
                    case = {}
                    subcases.append(case)
                elif "=" in line:
                    key, value = line.split("=", 1)
                    case[key.strip()] = value.strip()
                elif line.startswith("BEGIN BULK"):
                    bulk = True
                continue
            tag = line[:8].strip()
            if tag != "+":
                if name:
                    yield name, fields
                name, fields = tag, []
            fields.extend(line[i:i+8].strip() for i in range(8, min(72, len(line)), 8))
        if name:
            yield name, fields


def read_deck(path):
    ids, pts, tet, subcases = [], [], [], []
    clamps, spcs, spcadd, loads, actions = {}, {}, {}, {}, {}
    material, property_id, body_id, center_id, lug_ids = None, None, None, None, None
    for name, f in cards(path, subcases):
        if name == "GRID":
            if f[1] not in ("", "0") or any(x not in ("", "0") for x in f[5:]):
                raise ValueError("Only unconstrained global Cartesian GRID cards are supported.")
            ids.append(int(f[0]))
            pts.append(tuple(map(nastran_float, f[2:5])))
        elif name == "CTETRA":
            if len(f) != 12 or (body_id is not None and body_id != int(f[1])):
                raise ValueError("Expected uniformly assigned ten-node tetrahedra.")
            body_id = int(f[1])
            tet.append(tuple(map(int, f[2:])))
        elif name == "RBE2":
            if f[2] != "123456":
                raise ValueError("Partial RBE2 clamp.")
            clamps[int(f[1])] = np.array(f[3:], int)
        elif name == "RBE3":
            if center_id is not None or f[1] or f[3] != "123456" or nastran_float(f[4]) != 1 or f[5] != "123":
                raise ValueError("Unsupported RBE3 configuration.")
            center_id, lug_ids = int(f[2]), np.array(f[6:], int)
        elif name == "MAT1":
            if material is not None or f[2]:
                raise ValueError("Expected one isotropic MAT1 with derived shear modulus.")
            material = (int(f[0]), nastran_float(f[1]), nastran_float(f[3]))
        elif name == "PSOLID":
            if property_id is not None or any(f[2:]):
                raise ValueError("Expected one homogeneous PSOLID.")
            property_id = tuple(map(int, f[:2]))
        elif name in ("FORCE", "MOMENT"):
            if f[2] not in ("", "0"):
                raise ValueError("Unsupported local force coordinates.")
            wrench = np.zeros(6)
            slot = slice(0, 3) if name == "FORCE" else slice(3, 6)
            wrench[slot] = nastran_float(f[3]) * np.array(list(map(nastran_float, f[4:7])))
            actions[int(f[0])] = (int(f[1]), wrench)
        elif name == "LOAD":
            if len(f) != 4:
                raise ValueError("Expected a single force or moment per subcase.")
            loads[int(f[0])] = (nastran_float(f[1]) * nastran_float(f[2]), int(f[3]))
        elif name == "SPC":
            if f[2] != "123456" or nastran_float(f[3]) != 0:
                raise ValueError("Unsupported displacement constraint.")
            spcs[int(f[0])] = int(f[1])
        elif name == "SPCADD":
            spcadd[int(f[0])] = tuple(map(int, f[1:]))
        elif name not in ("EIGRL", "ENDDATA") and not name.startswith(("PARAM,", "GAPPRM,")):
            raise ValueError(f"Unexpected bulk card {name!r}.")
    if material is None or property_id != (body_id, material[0]) or center_id is None:
        raise ValueError("Missing or inconsistent solid material, property or loaded interface.")
    wrenches = {}
    for case in subcases:
        if case.get("ANALYSIS") != "STATICS":
            continue
        if {spcs[k] for k in spcadd[int(case["SPC"])]} != set(clamps):
            raise ValueError("Not every rigid support is clamped.")
        scale, action = loads[int(case["LOAD"])]
        ref, wrench = actions[action]
        if ref != center_id:
            raise ValueError("Load does not act on RBE3 reference point.")
        wrenches[case["LABEL"].lower()] = scale * wrench
    ids = np.array(ids)
    order = np.argsort(ids)
    ids, pts = ids[order], np.asarray(pts)[order]
    return Deck(ids, pts, np.asarray(tet), np.unique(np.concatenate(list(clamps.values()))),
                lug_ids, pts[indices(ids, [center_id])[0]], *material[1:], wrenches)


def indices(sorted_ids, query):
    pos = np.searchsorted(sorted_ids, query)
    if np.any(pos >= len(sorted_ids)) or not np.array_equal(sorted_ids[pos], query):
        raise ValueError("Unknown GRID in topology or results.")
    return pos


def base_mesh(deck):
    ids, tets = np.unique(deck.tet_ids[:, :4], return_inverse=True)
    return deck.points[indices(deck.ids, ids)], tets.reshape(-1, 4), ids


def quadratic_mesh(deck):
    ids, tets = np.unique(deck.tet_ids, return_inverse=True)
    return deck.points[indices(deck.ids, ids)], tets.reshape(-1, 10), ids


def rbe_transfer(points, center):
    r = points - center
    h = np.zeros((len(r), 3, 6))
    h[:, :, :3] = np.eye(3)
    for axis in range(3):
        h[:, :, 3 + axis] = np.cross(np.eye(3)[axis], r)
    hflat = h.reshape(-1, 6)
    return np.linalg.solve(hflat.T @ hflat, hflat.T).T.reshape(-1, 3, 6)


def surface_mass(points, triangles, nodes):
    tri = indices(nodes, triangles)
    xyz = points[triangles]
    areas = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
    element = areas[:, None, None] * (1 + np.eye(3)) / 12
    i, j = np.broadcast_arrays(tri[:, :, None], tri[:, None, :])
    return sparse.coo_matrix((element.ravel(), (i.ravel(), j.ravel())),
                             shape=(len(nodes), len(nodes))).tocsr()


def boundary_data(deck, points, tets, corner_ids, edge_parents=None):
    """Return fixed indices, load indices and loads per unit reference wrench.

    The P1 hierarchy uses the projected original RBE3 forces to reconstruct
    a continuous P1 traction on the original lug faces. Exact mass integration
    on descendants preserves work for every inherited P1 displacement.
    """
    if tets.shape[1] == 10:
        fixed, loaded = indices(corner_ids, deck.fixed_ids), indices(corner_ids, deck.lug_ids)
        return fixed, loaded, rbe_transfer(points[loaded], deck.center)
    original_t = indices(corner_ids, deck.tet_ids[:, :4])
    faces = boundary_faces(original_t)
    fixed = np.flatnonzero(np.isin(corner_ids, deck.fixed_ids))
    loaded = np.flatnonzero(np.isin(corner_ids, deck.lug_ids))
    mid_ids, first = np.unique(deck.tet_ids[:, 4:], return_index=True)
    ep = original_t[(first // 6)[:, None], EDGES[first % 6]]
    # Only full quadratic faces belong to a rigid patch. Interior chords can
    # connect two tagged nodes while crossing untagged material.
    edge_keys = np.sort(ep, axis=1)
    keys = edge_keys[:, 0] * len(corner_ids) + edge_keys[:, 1]
    order = np.argsort(keys)
    face_edges = faces[:, [[0, 1], [1, 2], [0, 2]]]
    face_keys = face_edges[:, :, 0] * len(corner_ids) + face_edges[:, :, 1]
    face_mids = mid_ids[order[indices(keys[order], face_keys)]]
    fixed_faces = faces[np.isin(faces, fixed).all(axis=1) & np.isin(face_mids, deck.fixed_ids).all(axis=1)]
    lug_faces = faces[np.isin(faces, loaded).all(axis=1) & np.isin(face_mids, deck.lug_ids).all(axis=1)]
    if not np.array_equal(np.unique(lug_faces), loaded) or not np.array_equal(np.unique(fixed_faces), fixed):
        raise ValueError("Rigid data do not cover complete patches on the external surface.")
    lug_mid = np.flatnonzero(np.isin(mid_ids, deck.lug_ids))
    if len(loaded) + len(lug_mid) != len(deck.lug_ids):
        raise ValueError("Incomplete RBE3 correspondence.")
    local_ep = indices(loaded, ep[lug_mid])
    xyz = np.vstack((points[loaded], points[ep[lug_mid]].mean(axis=1)))
    transfer = rbe_transfer(xyz, deck.center)
    coarse = transfer[:len(loaded)].copy()
    for k in range(2):
        np.add.at(coarse, local_ep[:, k], transfer[len(loaded):] / 2)
    if edge_parents is None or not len(edge_parents):
        return fixed, loaded, coarse
    mass = surface_mass(points, lug_faces, loaded)
    traction = np.zeros((len(points), 18))
    traction[loaded] = spsolve(mass.tocsc(), coarse.reshape(-1, 18))
    refined_fixed, _ = split_surface(fixed_faces, len(corner_ids), edge_parents)
    refined_lug, _ = split_surface(lug_faces, len(corner_ids), edge_parents)
    for k, (a, b) in enumerate(edge_parents, start=len(corner_ids)):
        traction[k] = (traction[a] + traction[b]) / 2
    loaded = np.unique(refined_lug)
    load = surface_mass(points, refined_lug, loaded) @ traction[loaded]
    return np.unique(refined_fixed), loaded, load.reshape(-1, 3, 6)


def read_field(path, ids, load="vertical"):
    prefix = PREFIX[load]
    with open(path, newline="", encoding="utf-8-sig") as src:
        header = next(csv.reader(src))
        cols = [header.index(k) for k in ["nodeID", *[f"{prefix}_{a}_disp(mm)" for a in "xyz"], f"{prefix}_stress(MPa)"]]
        data = np.loadtxt(src, delimiter=",", usecols=cols)
    order = np.argsort(data[:, 0])
    chosen = order[indices(data[order, 0], ids)]
    return data[chosen, 1:4], data[chosen, 4]


def derivatives(n, bary):
    if n == 4:
        return DL
    a, b = EDGES.T
    return np.vstack(((4 * bary[:, None] - 1) * DL,
                      4 * (bary[a, None] * DL[b] + bary[b, None] * DL[a])))


def quadrature(n):
    if n == 4:
        return [(np.full(4, .25), 1 / 6)]
    lo, hi = (5 - np.sqrt(5)) / 20, (5 + 3 * np.sqrt(5)) / 20
    return [(np.where(np.arange(4) == k, hi, lo), 1 / 24) for k in range(4)]


def geometry(x, dn):
    jac = (x - x[:, :1]).transpose(0, 2, 1) @ dn
    return dn @ np.linalg.inv(jac), np.linalg.det(jac)


def assemble(points, tets, lam, mu):
    """Assemble in node blocks so the 10-node reference fits workstation RAM."""
    n, k = len(points), tets.shape[1]
    pattern = np.unique((tets[:, :, None].astype(np.int64) * n + tets[:, None, :]).ravel())
    block = np.zeros((len(pattern), 3, 3))
    volumes = np.zeros(len(tets))
    quad = [(derivatives(k, b), w) for b, w in quadrature(k)]
    for start in range(0, len(tets), 512):
        sel = slice(start, start + 512)
        t = tets[sel]
        x = points[t]
        index = np.searchsorted(pattern, t[:, :, None].astype(np.int64) * n + t[:, None, :]).ravel()
        local = np.zeros((len(t), k, k, 3, 3))
        sign = None
        for dn, weight in quad:
            g, det = geometry(x, dn)
            if sign is None:
                sign = np.sign(det)
            if np.any(sign * det <= 0):
                raise ValueError("Zero or inverted isoparametric Jacobian in quadrature.")
            dv = abs(det) * weight
            volumes[sel] += dv
            outer = (g * dv[:, None, None])[:, :, None, :, None] * g[:, None, :, None, :]
            local += lam * outer + mu * outer.swapaxes(3, 4)
            shear = mu * np.trace(outer, axis1=3, axis2=4)
            for axis in range(3):
                local[:, :, :, axis, axis] += shear
        np.add.at(block, index, local.reshape(-1, 3, 3))
    rows, cols = np.divmod(pattern, n)
    ptr = np.r_[0, np.bincount(rows, minlength=n).cumsum()].astype(np.int32)
    return sparse.bsr_matrix((block, cols.astype(np.int32), ptr), shape=(3*n, 3*n)), volumes


def von_mises(stress):
    dev = stress - np.trace(stress, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", dev, dev))


def stresses(points, tets, u, volumes, young, nu):
    mu, lam = young/(2*(1+nu)), young*nu/((1+nu)*(1-2*nu))
    n, k = len(points), tets.shape[1]
    # Original H3D requests grid point stress. Equal adjacent-element averaging
    # and volume recovery can differ; use a fixed volume recovery on P1 trials.
    weighted = np.zeros((n, 3, 3))
    unweighted = np.zeros_like(weighted)
    sum_volume = np.bincount(tets.ravel(), np.repeat(volumes, k), minlength=n)
    counts = np.bincount(tets.ravel(), minlength=n)
    center_stress = np.zeros((len(tets), 3, 3))
    if k == 4:
        dn_values = [DL]
    else:
        locations = np.vstack((np.eye(4), np.eye(4)[EDGES].mean(axis=1)))
        dn_values = [derivatives(k, b) for b in locations]
    for start in range(0, len(tets), 2048):
        sel = slice(start, start+2048)
        t = tets[sel]
        xyz, disp = points[t], u[t].transpose(0, 2, 1)
        for i, dn in enumerate(dn_values):
            g, _ = geometry(xyz, dn)
            du = disp @ g
            sig = mu*(du + du.transpose(0, 2, 1)) + lam*np.trace(du, axis1=1, axis2=2)[:,None,None]*np.eye(3)
            for a in (range(k) if k == 4 else [i]):
                np.add.at(weighted, t[:, a], sig*volumes[sel,None,None])
                np.add.at(unweighted, t[:, a], sig)
            if k == 4:
                center_stress[sel] = sig
    weighted /= sum_volume[:, None, None]
    unweighted /= counts[:, None, None]
    eta = np.empty(0)
    if k == 4:
        eta = np.zeros(len(tets))
        for a in range(4):
            diff = weighted[tets[:, a]] - center_stress
            eta += ((1+nu)*np.einsum("nij,nij->n",diff,diff)
                    - nu*np.trace(diff, axis1=1,axis2=2)**2) * volumes / (4*young)
        eta = np.sqrt(np.maximum(eta, 0))
    return von_mises(weighted), von_mises(unweighted), eta


def solve_elastic(points, tets, fixed_nodes, loaded_nodes, weights, deck, load="vertical", *,
                  method="amg", rtol=1e-8):
    """Solve from zero displacement; preserve mesh order for physical-node comparisons."""
    started = perf_counter()
    e, nu = deck.young, deck.nu
    lam, mu = e*nu/((1+nu)*(1-2*nu)), e/(2*(1+nu))
    k, volumes = assemble(points, tets, lam, mu)
    assembled = perf_counter()
    f = np.zeros((len(points), 3))
    wrench = deck.wrenches[load]
    f[loaded_nodes] = weights @ wrench
    free_nodes = np.setdiff1d(np.arange(len(points)), fixed_nodes)
    free = (free_nodes[:,None]*3 + np.arange(3)).ravel()
    # Restrict whole nodal blocks, retaining elasticity structure for AMG.
    index = np.full(len(points), -1, dtype=np.int32)
    index[free_nodes] = np.arange(len(free_nodes))
    rows = np.repeat(np.arange(len(points)), np.diff(k.indptr))
    keep = (index[rows] >= 0) & (index[k.indices] >= 0)
    ptr = np.r_[0, np.bincount(index[rows[keep]], minlength=len(free_nodes)).cumsum()].astype(np.int32)
    a = sparse.bsr_matrix((k.data[keep], index[k.indices[keep]], ptr), shape=(len(free),len(free)))
    b = f[free_nodes].ravel()
    residuals = []
    if method == "amg":
        import pyamg
        xyz = points[free_nodes] - points[free_nodes].mean(axis=0)
        modes = np.zeros((len(free_nodes), 3, 6))
        modes[:, :, :3] = np.eye(3)
        for axis in range(3):
            modes[:,:,3+axis] = np.cross(np.eye(3)[axis], xyz)
        modes = modes.reshape(-1,6)
        modes /= np.linalg.norm(modes,axis=0)
        hierarchy = pyamg.smoothed_aggregation_solver(a, B=modes, symmetry="symmetric", max_coarse=120)
        def count(_):
            residuals.append(None)
        af = a.tocsr()
        x, info = cg(af,b,M=hierarchy.aspreconditioner(),rtol=rtol,atol=0,maxiter=1000,callback=count)
        if info:
            raise RuntimeError(f"Elasticity CG convergence failure {info}.")
    elif method == "direct":
        x = spsolve(a.tocsc(),b)
    elif method == "pardiso":
        from pypardiso import PyPardisoSolver
        # The clamped stiffness is symmetric positive definite. PARDISO's SPD
        # interface accepts its upper triangle; check residuals on the full K.
        factor = PyPardisoSolver(mtype=2)
        try:
            x = factor.solve(sparse.triu(a, format="csr"), b)
        finally:
            factor.free_memory(everything=True)
    else:
        raise ValueError(f"Unknown solution method {method}.")
    u = np.zeros(3*len(points))
    u[free] = x
    residual = (k @ u).reshape(-1,3) - f
    rel = np.linalg.norm(residual[free_nodes]) / np.linalg.norm(b)
    if not np.isfinite(rel) or rel > max(10*rtol,1e-10):
        raise RuntimeError(f"Unacceptable residual {rel}.")
    solved = perf_counter()
    u = u.reshape(-1,3)
    vm, vm_arith, eta = stresses(points,tets,u,volumes,e,nu)
    external = f + np.where((index < 0)[:,None], residual, 0.)
    force_scale = max(np.linalg.norm(wrench[:3]), np.linalg.norm(wrench[3:])/np.ptp(points,axis=0).max())
    length_scale = np.ptp(points,axis=0).max()
    metrics = dict(n_elements=len(tets), n_nodes=len(points), volume_mm3=float(volumes.sum()),
                   force_N=f.sum(axis=0).tolist(), moment_about_ref_Nmm=np.cross(points-deck.center,f).sum(axis=0).tolist(),
                   reaction_N=residual[fixed_nodes].sum(axis=0).tolist(),
                   force_balance_rel=float(np.linalg.norm(external.sum(axis=0))/force_scale),
                   moment_balance_rel=float(np.linalg.norm(np.cross(points-deck.center,external).sum(axis=0))/(force_scale*length_scale)),
                   free_residual_rel=float(rel), strain_energy_Nmm=float(.5*np.sum(f*u)),
                   max_disp_mm=float(np.linalg.norm(u,axis=1).max()), max_vm_MPa=float(vm.max()),
                   arithmetic_max_vm_MPa=float(vm_arith.max()), iterations=len(residuals),
                   assembly_sec=assembled-started, solve_sec=solved-assembled,
                   time_sec=perf_counter()-started)
    return Solution(u,vm,eta,metrics)


def verify_quadratic(deck, field_path, load):
    """Compare the independent original-deck solution on every published solid GRID."""
    points, tets, ids = quadratic_mesh(deck)
    fixed, loaded, transfer = boundary_data(deck, points, tets, ids)
    solution = solve_elastic(points, tets, fixed, loaded, transfer, deck, load)
    disp_ref, signed_ref = read_field(field_path, ids, load)
    vm_ref = abs(signed_ref)
    disp_max = np.linalg.norm(disp_ref, axis=1).max()
    i_ref = vm_ref.argmax()
    i_calc = solution.nodal_vm.argmax()
    interface = np.union1d(fixed, loaded)
    bulk = np.setdiff1d(np.arange(len(points)), interface)
    regions = {}
    for name, nodes in (("all_solid_nodes", np.arange(len(points))),
                        ("rbe_support_or_lug_nodes", interface),
                        ("remaining_nodes", bulk)):
        vm_error = solution.nodal_vm[nodes] - vm_ref[nodes]
        u_error = solution.displacement[nodes] - disp_ref[nodes]
        regions[name] = dict(
            count=len(nodes),
            displacement_relative_l2=float(np.linalg.norm(u_error) / np.linalg.norm(disp_ref[nodes])),
            unsigned_vm_relative_l2=float(np.linalg.norm(vm_error) / np.linalg.norm(vm_ref[nodes])),
        )
    return {
        **solution.metrics,
        "reference_max_disp_mm": float(disp_max),
        "reference_max_vm_MPa": float(vm_ref.max()),
        "relative_max_disp_error": float(abs(solution.metrics["max_disp_mm"]/disp_max - 1)),
        "relative_max_vm_error": float(abs(solution.metrics["max_vm_MPa"]/vm_ref.max() - 1)),
        "reference_peak_id": int(ids[i_ref]),
        "calculated_peak_id": int(ids[i_calc]),
        "reference_peak_xyz_mm": points[i_ref].tolist(),
        "calculated_peak_xyz_mm": points[i_calc].tolist(),
        "peak_separation_mm": float(np.linalg.norm(points[i_calc] - points[i_ref])),
        "regions": regions,
    }


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Validate the original curved CTETRA10 deck against its released field.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--loads", nargs="+", choices=PREFIX, default=["vertical", "horizontal"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    deck = read_deck(args.data / "SolverDeck" / f"{args.case}.fem")
    field_path = args.data / "Field" / f"{args.case}.csv"
    result = {"case": args.case, "reference": "original quadratic solid nodes, absolute published signed VM",
              "loads": {}}
    for load in args.loads:
        result["loads"][load] = verify_quadratic(deck, field_path, load)
        print(load, json.dumps(result["loads"][load], ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
