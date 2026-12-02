"""Compare direct and AMG-CG on identical 3D meshes (Issue #18).

uv run python scripts/benchmark_solver3d.py --budgets 20000 80000 --out runs/solver3d
Results checkpoint after each solve; reruns only reuse matching source/configuration.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import psutil

from meshb.geometry import Circle, Problem
from meshb3d.fem import SolverConfig3D, solve3d
from meshb3d.geometry import Problem3D
from meshb3d.sizing import mesh_at_budget3d, uniform_field3d


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_hash():
    names = ["scripts/benchmark_solver3d.py", "uv.lock"]
    names += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "meshb3d").glob("*.py"))]
    names += ["meshb/geometry.py"]
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def problem(name):
    if name == "hole":
        return Problem3D(layout=Problem(holes=[Circle(1.0, 0.5, 0.1)], load_angle=0.0))
    return Problem3D(layout=Problem(load_angle=0.0), tilt=math.pi / 2)


def worker(args):
    output = Path(args.worker)
    np.random.seed(0)
    try:
        with np.load(args.mesh, allow_pickle=False) as data:
            prob = Problem3D.from_dict(json.loads(str(data["problem"])))
            p, t = data["p"], data["t"]
        sol = solve3d(prob, p, t, solver=SolverConfig3D(args.method, args.rtol, args.maxiter))
        if prob.cuts and not math.isfinite(sol.qoi):
            raise RuntimeError("Nonfinite peak stress in a problem with a QoI region")
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output.parent / "fields.npz", u=sol.u)
        memory = psutil.Process().memory_info()
        worker_peak = getattr(memory, "peak_wset", None)
        save_json(output, dict(status="ok", n_elem=sol.n_elem, energy=sol.energy,
                              worker_peak_rss_mb=worker_peak / 2**20 if worker_peak is not None else None,
                              qoi=sol.qoi if math.isfinite(sol.qoi) else None,
                              solver=asdict(sol.solver_stats)))
        return 0
    except Exception as exc:
        save_json(output, dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        return 1


def run_worker(args, mesh, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(output),
               "--mesh", str(mesh), "--method", args.method,
               "--rtol", str(args.rtol), "--maxiter", str(args.maxiter)]
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    peak = 0
    started = time.perf_counter()
    with output.with_suffix(".log").open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        process = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                # Windows venv python.exe launches the actual interpreter as a child.
                processes = [process] + process.children(recursive=True)
                current = 0
                for item in processes:
                    try:
                        current += item.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                peak = max(peak, current)
            except psutil.NoSuchProcess:
                break
            time.sleep(0.05)
        code = child.wait()
    elapsed = time.perf_counter() - started
    if output.exists():
        result = json.loads(output.read_text(encoding="utf-8"))
    else:
        result = dict(status="failed", error=f"Worker exited without a result: {code}")
    worker_peak = result.get("worker_peak_rss_mb")
    result.update(exit_code=code, process_seconds=elapsed,
                  peak_rss_mb=worker_peak if worker_peak is not None else peak / 2**20,
                  memory_method="worker_os_peak_wset" if worker_peak is not None else "sampled_process_tree_rss_50ms")
    if code != 0:
        result["status"] = "failed"
    save_json(output, result)
    return result


def compare(case_dir, direct, iterative):
    with np.load(case_dir / "direct/fields.npz", allow_pickle=False) as data:
        u_direct = data["u"]
    with np.load(case_dir / "amg_cg/fields.npz", allow_pickle=False) as data:
        u_iterative = data["u"]
    du = float(np.linalg.norm(u_iterative - u_direct) / np.linalg.norm(u_direct))
    de = abs(iterative["energy"] / direct["energy"] - 1)
    dq = abs(iterative["qoi"] / direct["qoi"] - 1) if direct["qoi"] is not None else None
    checks = [du, de] + ([] if dq is None else [dq])
    passed = (all(math.isfinite(v) and v <= 1e-6 for v in checks)
              and all(r["solver"]["relative_residual"] <= 1e-8 for r in (direct, iterative)))
    return dict(displacement_relative_l2=du, energy_relative_difference=de,
                qoi_relative_difference=dq, accuracy_passed=passed,
                solve_speedup=direct["solver"]["total_seconds"] / iterative["solver"]["total_seconds"],
                peak_rss_ratio=iterative["peak_rss_mb"] / direct["peak_rss_mb"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", type=int, nargs="+", default=[20000, 80000])
    parser.add_argument("--out", type=Path, default=Path("runs/solver3d"))
    parser.add_argument("--rtol", type=float, default=1e-9)
    parser.add_argument("--maxiter", type=int, default=1000)
    parser.add_argument("--worker")
    parser.add_argument("--mesh")
    parser.add_argument("--method", choices=["direct", "amg_cg"], default="direct")
    args = parser.parse_args()
    SolverConfig3D("amg_cg", args.rtol, args.maxiter)
    if args.worker:
        return worker(args)
    if any(b <= 0 for b in args.budgets) or len(set(args.budgets)) != len(args.budgets):
        parser.error("budgets must be distinct positive integers")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(budgets=args.budgets, rtol=args.rtol, maxiter=args.maxiter, random_seed=0,
                    threads=1, source_sha256=source_hash())
    result_path = out / "results.json"
    versions = {n: importlib.metadata.version(n) for n in ("numpy", "scipy", "scikit-fem", "pyamg", "gmsh", "psutil")}
    environment = dict(python=sys.version, platform=platform.platform(), packages=versions)
    if result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        if results["config"] != settings or results["environment"] != environment:
            parser.error("Existing results have different source/configuration/environment; choose a new --out")
    else:
        results = dict(schema_version=1, config=settings, environment=environment,
                       revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                       created_at=datetime.now(timezone.utc).isoformat(), cases={})
        save_json(result_path, results)
    for name in ("hole", "bend"):
        for budget in args.budgets:
            key = f"{name}_{budget}"
            case_dir = out / key
            case_dir.mkdir(parents=True, exist_ok=True)
            case = results["cases"].setdefault(key, dict(problem=name, budget=budget, methods={}))
            mesh_path = case_dir / "fields.npz"
            if "n_elem" not in case:
                if mesh_path.exists():
                    parser.error(f"Uncommitted mesh checkpoint {mesh_path}; choose a new --out")
                t0 = time.perf_counter()
                prob = problem(name)
                try:
                    p, t = mesh_at_budget3d(prob, uniform_field3d(prob), budget)
                    np.savez_compressed(mesh_path, p=p, t=t, problem=prob.to_json())
                    case.update(n_elem=len(t), mesh_seconds=time.perf_counter() - t0,
                                mesh_sha256=hashlib.sha256(mesh_path.read_bytes()).hexdigest(),
                                budget_valid=abs(len(t) / budget - 1) <= 0.05)
                except Exception as exc:
                    case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    save_json(result_path, results)
                    print(f"{key}: mesh failed: {exc}", flush=True)
                    continue
                save_json(result_path, results)
            if not mesh_path.exists() or hashlib.sha256(mesh_path.read_bytes()).hexdigest() != case["mesh_sha256"]:
                parser.error(f"Missing or modified mesh checkpoint: {mesh_path}")
            if not case["budget_valid"]:
                case["status"] = "budget_failed"
                save_json(result_path, results)
                print(f"{key}: budget failed ({case['n_elem']})", flush=True)
                continue
            for method in ("direct", "amg_cg"):
                output = case_dir / method / "result.json"
                if method in case["methods"]:
                    if case["methods"][method]["status"] == "ok" and not (output.parent / "fields.npz").exists():
                        parser.error(f"Missing solution checkpoint: {output.parent}")
                    continue
                args.method = method
                method_result = run_worker(args, mesh_path, output)
                case["methods"][method] = method_result
                save_json(result_path, results)
                print(f"{key} {method}: {method_result['status']}, peak RSS {method_result['peak_rss_mb']:.0f} MiB", flush=True)
            if all(r["status"] == "ok" for r in case["methods"].values()):
                case["comparison"] = compare(case_dir, case["methods"]["direct"], case["methods"]["amg_cg"])
                case["status"] = "ok" if case["comparison"]["accuracy_passed"] else "accuracy_failed"
                print(f"{key}: {case['status']}, speedup {case['comparison']['solve_speedup']:.2f}x", flush=True)
            else:
                case["status"] = "solver_failed"
            save_json(result_path, results)
    return 0 if all(c.get("status") == "ok" for c in results["cases"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
