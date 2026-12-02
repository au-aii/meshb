"""Independently score every fixed #18 pilot output using curved P2 on each geometry."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.reference_quadratic3d import solve_on_mesh
from scripts.linear_data3d import DEFAULT_OUT, SPLITS
from scripts.benchmark_solver3d import save_json, source_hash
from meshb3d.geometry import Problem3D
from meshb3d.sizing import heuristic_field3d, mesh_at_budget3d
from skfem import MeshTet, MeshTet2
import numpy as np


def quadratic_mesh(prob, budget):
    p, tet = mesh_at_budget3d(prob, heuristic_field3d(prob), budget)
    lin = MeshTet(p.T.copy(), tet.T.copy())
    mesh = MeshTet2.from_mesh(lin)
    xyz = mesh.p.T.copy()
    boundary = lin.boundary_facets()
    for cut in prob.cuts:
        axis = np.array([cut.cx, cut.cy])
        wall_vertices = np.isclose(np.linalg.norm(p[:, :2] - axis, axis=1), cut.r, rtol=0, atol=1e-7)
        faces = boundary[wall_vertices[lin.facets[:, boundary]].all(axis=0)]
        if not len(faces):
            raise ValueError("No cylinder wall for a cut")
        edges = np.unique(lin.f2e[:, faces])
        mid = mesh.dofs.edge_dofs[0, edges]
        v = xyz[mid, :2] - axis
        xyz[mid, :2] = axis + cut.r * v / np.linalg.norm(v, axis=1)[:, None]
    return lin, mesh, xyz


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/reference3d_r4"))
    parser.add_argument("--pilot", type=Path, default=DEFAULT_OUT / "data_results.json")
    parser.add_argument("--extend-from", type=Path, help="Frozen R4 result. Extend only failed cases at 100k.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "results.json"
    inputs = [args.pilot, Path(__file__), Path(__file__).with_name("reference_quadratic3d.py")]
    if args.extend_from:
        inputs.append(args.extend_from)
    config = dict(budgets=[100000] if args.extend_from else [8000,20000,50000], source_hash=source_hash(),
                  hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
                  versions={s:importlib.metadata.version(s) for s in ("numpy","scipy","scikit-fem","gmsh","pyamg")})
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    previous = None
    if args.extend_from:
        if args.extend_from.resolve() == record.resolve():
            raise ValueError("Use a fresh output directory")
        previous = json.loads(args.extend_from.read_text(encoding="utf-8"))
        old = previous["config"]
        if (old["hashes"][args.pilot.name] != config["hashes"][args.pilot.name]
                or old["hashes"]["reference_quadratic3d.py"] != config["hashes"]["reference_quadratic3d.py"]
                or old["source_hash"] != config["source_hash"] or old["versions"] != config["versions"]
                or old["budgets"] != [8000,20000,50000]):
            raise ValueError("Existing R4 was generated from different inputs")
    result = (json.loads(record.read_text(encoding="utf-8")) if record.exists()
              else dict(config=config,cases=previous["cases"].copy() if previous else {}))
    if result["config"] != config:
        raise ValueError("Configuration or frozen inputs changed")
    for seed in (*SPLITS["test"], *SPLITS["ood"]):
        key = str(seed)
        original = pilot["cases"][key]
        required = {"uniform","heuristic","amr","stress_amr","model0","model1","model2","ref80000","ref200000"}
        if set(original["solves"]) != required:
            raise ValueError(f"Incomplete set of pilot solves for {seed}")
        if previous and previous["cases"][key]["decision"]["passed"]:
            save_json(record,result)
            continue
        prob = Problem3D.from_dict(original["problem"])
        row = result["cases"].setdefault(key, dict(levels={}))
        for n in config["budgets"]:
            if str(n) not in row["levels"]:
                try:
                    start = time.perf_counter()
                    lin, mesh, xyz = quadratic_mesh(prob,n)
                    row["levels"][str(n)] = solve_on_mesh(lin,mesh,xyz,prob,started=start)
                    del lin, mesh, xyz
                    save_json(record,result)
                    print(f"{seed} {n}: peak={row['levels'][str(n)]['peak']:.6f}",flush=True)
                except Exception as exc:
                    row.setdefault("failures", []).append(dict(budget=n,error=str(exc)))
                    save_json(record,result)
                    raise
        a,b = (row["levels"][str(n)] for n in ((50000,100000) if previous else (20000,50000)))
        peak_change = abs(a["peak"]/b["peak"]-1)
        energy_change = abs(a["energy"]/b["energy"]-1)
        location = float(np.linalg.norm(np.subtract(a["peak_xyz"],b["peak_xyz"])))
        row["decision"] = dict(peak_change=peak_change,energy_change=energy_change,location=location,
                               passed=peak_change<=.02 and energy_change<=.002 and location<=.03)
        row["scores"] = {k: dict(qoi_err=abs(v["qoi"]/b["peak"]-1),
                                      energy_err=abs(v["energy"]/b["energy"]-1)**.5)
                         for k,v in original["solves"].items()}
        save_json(record,result)
    return 0 if all(v["decision"]["passed"] for v in result["cases"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
