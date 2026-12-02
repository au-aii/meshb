"""Reproduce ROD1 using the archived FreeCAD solid. From repository root: python scripts/rod_study.py."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from rod_mesh import mesh
from rod_solver import solve
from rod_adapt import build_size_rule

ROOT = Path(__file__).resolve().parents[1]
CAD = ROOT / "cad/connecting-rod/connecting-rod.FCStd"
OUT = ROOT / "runs/rod1_final"
BUDGETS = (12000, 24000)
METHODS = ("uniform", "bore", "web", "blend", "adaptive")
MEASURES = ("displacement_mm", "web_p95_mpa")


def timed(fun, *args):
    start = time.perf_counter()
    result = fun(*args)
    return result, time.perf_counter() - start


def budget_mesh(mode, budget):
    h = 4 * (12000 / budget) ** (1/3)
    trials = []
    upper = lower = None
    best = None
    for _ in range(16):
        start = time.perf_counter()
        try:
            p, t = mesh(CAD, h, mode)
        except Exception as exc:
            if "PLC Error" not in str(exc):
                raise
            trials.append(dict(h=h, error=str(exc), seconds=time.perf_counter()-start))
            h *= 0.981
            continue
        elapsed = time.perf_counter()-start
        n = len(t)
        trials.append(dict(h=h, elements=n, seconds=elapsed))
        if best is None or abs(n-budget) < best[0]:
            best = (abs(n-budget), p, t)
        if best[0] <= .05 * budget:
            return best[1], best[2], trials
        if n > budget:
            lower = h
        else:
            upper = h
        if lower is not None and upper is not None:
            h = (lower*upper)**.5
        else:
            h *= np.clip((n/budget)**.45, .65, 1.65)
    raise ValueError(f"Unsatisfied mesh budget {budget}: {trials}")


def query(angle, target, method):
    pre = {}
    mode = method
    if method == "adaptive":
        (p, t), elapsed = timed(mesh, CAD, 4.0, "uniform")
        pre["mesh_trials"] = [dict(h=4.0, elements=len(t), seconds=elapsed)]
        (pre["probe"], u), pre["solve_seconds"] = timed(solve, p, t, angle, True)
        mode, pre["estimate_seconds"] = timed(build_size_rule, p, t, u)
    p, t, trials = budget_mesh(mode, target)
    metrics, solve_seconds = timed(solve, p, t, angle)
    total = (sum(row["seconds"] for row in trials+pre.get("mesh_trials", []))
             + solve_seconds + pre.get("solve_seconds", 0) + pre.get("estimate_seconds", 0))
    return dict(angle=angle, budget=target, method=method, elements=len(t), nodes=len(p),
                mesh_trials=trials, solve_seconds=solve_seconds, total_seconds=total,
                probe=pre, metrics=metrics)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [CAD, *(Path(__file__).with_name(n) for n in
                    ("rod_mesh.py","rod_solver.py","rod_adapt.py","rod_study.py"))]
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    rows = {}
    def run(angle, target, method):
        key = f"{angle}_{target}_{method}"
        dest = OUT / f"{key}.json"
        if dest.exists():
            row = json.loads(dest.read_text(encoding="utf8"))
            if row["source_sha256"] != fingerprint:
                raise ValueError(f"Stale result {dest}")
        else:
            print("begin", key, flush=True)
            row = query(angle, target, method)
            row["source_sha256"] = fingerprint
            write(dest, row)
            print("done", key, row["elements"], round(row["total_seconds"],2), flush=True)
        rows[(angle,target,method)] = row
        return row

    def errors(angle, budget, method):
        ref = rows[angle,100000,"uniform"]["metrics"]
        val = rows[angle,budget,method]["metrics"]
        return {m:100*abs(val[m]/ref[m]-1) for m in MEASURES}

    for angle in (0,30):
        for target in (50000,100000):
            run(angle,target,"uniform")
        for target in BUDGETS:
            for method in METHODS:
                run(angle,target,method)
    scores = {m: float(np.mean([max(errors(a,b,m).values()) for a in (0,30) for b in BUDGETS])) for m in METHODS}
    chosen = min(scores, key=scores.get)
    write(OUT/"selection.json", dict(scores=scores, chosen=chosen))
    for target in (50000,100000):
        run(60,target,"uniform")
    for target in BUDGETS:
        for method in dict.fromkeys(("uniform",chosen)):
            run(60,target,method)
    uncertainty = {a:max(errors(a,50000,"uniform").values()) for a in (0,30,60)}
    comparisons = []
    for (a,b,m), row in rows.items():
        if b not in BUDGETS:
            continue
        err = errors(a,b,m)
        comparisons.append(dict(angle=a,budget=b,method=m,elements=row["elements"],errors_pct=err,
                                score=max(err.values()),total_seconds=row["total_seconds"]))
    gains = {b:max(errors(60,b,"uniform").values())-max(errors(60,b,chosen).values()) for b in BUDGETS}
    write(OUT/"results.json", dict(source_sha256=fingerprint, cad_sha256=hashlib.sha256(CAD.read_bytes()).hexdigest(),
          dev_scores=scores, chosen=chosen, reference_change_pct=uncertainty, cases=comparisons,
          confirmation_gain_pp=gains, passed=all(v>max(1,uncertainty[60]) for v in gains.values())))


if __name__ == "__main__":
    main()
