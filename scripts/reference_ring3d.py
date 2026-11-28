"""Independent structured refinement for the centered cylindrical hole in tension."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reference_convergence3d import compare_levels, diagnostics
from scripts.benchmark_solver3d import problem, save_json, source_hash
from meshb3d.fem import SolverConfig3D, solve3d
from meshb3d.geometry import H, T, W
import numpy as np

LEVELS = {20000: (40, 10, 8), 80000: (56, 15, 16), 200000: (80, 21, 20), 500000: (104, 27, 30)}


def ring_mesh(nt, nr, nz):
    radius = .1
    corner = math.atan(H / W)
    quarter = nt // 4
    ncorner = max(1, round(quarter * corner / (math.pi / 2)))
    q = np.r_[np.linspace(0, corner, ncorner, endpoint=False),
              np.linspace(corner, math.pi / 2, quarter - ncorner + 1)]
    upper = np.r_[q, math.pi - q[-2::-1]]
    theta = np.r_[upper, 2 * math.pi - upper[-2:0:-1]]
    co, si = np.cos(theta), np.sin(theta)
    outer = np.minimum(W / (2 * np.maximum(abs(co), 1e-12)), H / (2 * np.maximum(abs(si), 1e-12)))
    s = np.expm1(2.4 * np.linspace(0, 1, nr + 1)) / math.expm1(2.4)
    radial = radius + s[:, None] * (outer - radius)
    x, y = W / 2 + radial * co, H / 2 + radial * si
    p = np.empty((nz + 1, nr + 1, nt, 3))
    p[..., 0], p[..., 1], p[..., 2] = x, y, np.linspace(0, T, nz + 1)[:, None, None]
    p = p.reshape(-1, 3)
    half_z, ir, ia = np.indices((nz // 2, nr, nt // 2))
    half_z, ir, ia = half_z.ravel(), ir.ravel(), ia.ravel()
    pieces = []
    for ys in (1, -1):
        for zs in (1, -1):
            def index(a, r, z):
                return (((nz // 2 + zs * (half_z + z)) * (nr + 1) + ir + r) * nt
                        + (ys * (ia + a)) % nt)
            low, high = index(0, 0, 0), index(1, 1, 1)
            a, r, z = index(1, 0, 0), index(0, 1, 0), index(0, 0, 1)
            ar, az, rz = index(1, 1, 0), index(1, 0, 1), index(0, 1, 1)
            for n1, n2 in ((a, ar), (r, ar), (r, rz), (z, rz), (z, az), (a, az)):
                pieces.append(np.stack([low, n1, n2, high], axis=1))
    tet = np.concatenate(pieces)
    edges = p[tet[:, 1:]] - p[tet[:, :1]]
    det = np.linalg.det(edges)
    if abs(det).min() <= 1e-14:
        raise ValueError("Degenerate element")
    neg = det < 0
    tet[neg, 1], tet[neg, 2] = tet[neg, 2], tet[neg, 1].copy()
    volume = float(abs(det).sum() / 6)
    hole_area_error = abs((W * H - volume / T) / (math.pi * radius**2) - 1)
    if hole_area_error > .01:
        raise ValueError(f"Hole polygon area error {hole_area_error}")
    return p, tet, dict(volume=volume, relative_hole_area_error=hole_area_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/reference3d_r2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "results.json"
    files = [Path(__file__), Path(__file__).with_name("reference_convergence3d.py")]
    config = dict(grids={str(k): list(v) for k, v in LEVELS.items()},
                  sources=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files] + [source_hash()])
    result = json.loads(record.read_text(encoding="utf-8")) if record.exists() else dict(config=config, levels={})
    if result["config"] != config:
        raise ValueError("Changed configuration or sources")
    save_json(record, result)
    prob = problem("hole")
    for budget, dims in LEVELS.items():
        key = str(budget)
        if key in result["levels"]:
            continue
        try:
            print(f"Starting structured {budget}", flush=True)
            start = time.perf_counter()
            p, t, stats = ring_mesh(*dims)
            if abs(len(t) - budget) > .05 * budget:
                raise ValueError("Structured mesh outside budget")
            np.random.seed(0)
            sol = solve3d(prob, p, t, solver=SolverConfig3D("amg_cg"))
            entry = diagnostics(prob, sol)
            del sol, p, t
            entry.update(stats, mesh_and_solve_seconds=time.perf_counter() - start)
            result["levels"][key] = entry
            save_json(record, result)
            print(f"{budget}: {entry['peak']:.6f} at {entry['peak_xyz']}", flush=True)
        except Exception as exc:
            result.setdefault("errors", []).append(dict(budget=budget, error=str(exc)))
            save_json(record, result)
            raise
    result["decision"] = compare_levels(result["levels"]["200000"], result["levels"]["500000"])
    save_json(record, result)
    print(result["decision"], flush=True)
    return 0 if result["decision"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
