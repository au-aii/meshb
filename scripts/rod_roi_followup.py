"""Run the preregistered ROD3 comparison after the timing slot is granted."""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import rod_study as rod  # Sets numerical thread limits before importing NumPy.
import numpy as np
from rod_mesh import _MODES


OUT = rod.ROOT / "runs/rod_roi"
ANGLES = (15, 75)
BUDGET = 12000
METHODS = ("uniform", "adaptive", "roi")
CASES = ((50000, "uniform"), (100000, "uniform"), *((BUDGET, m) for m in METHODS))


def roi_rule(p, t, u):
    adaptive = rod.build_size_rule(p, t, u)
    web = _MODES["web"]
    return lambda x, y, z: 0.5 * adaptive(x, y, z) + 0.5 * web(x, y, z)


def roi_query(angle):
    (p, t), coarse_mesh_s = rod.timed(rod.mesh, rod.CAD, 4.0, "uniform")
    probe = {"mesh_trials": [dict(h=4.0, elements=len(t), seconds=coarse_mesh_s)]}
    (probe["probe"], u), probe["solve_seconds"] = rod.timed(rod.solve, p, t, angle, True)
    mode, probe["estimate_seconds"] = rod.timed(roi_rule, p, t, u)
    p, t, trials = rod.budget_mesh(mode, BUDGET)
    metrics, solve_s = rod.timed(rod.solve, p, t, angle)
    total = (coarse_mesh_s + probe["solve_seconds"] + probe["estimate_seconds"]
             + sum(trial["seconds"] for trial in trials) + solve_s)
    return dict(angle=angle, budget=BUDGET, method="roi", elements=len(t), nodes=len(p),
                mesh_trials=trials, probe=probe, solve_seconds=solve_s,
                total_seconds=total, metrics=metrics)


def run_case(angle, budget, method):
    np.random.seed(0)
    started = time.perf_counter()
    try:
        row = roi_query(angle) if method == "roi" else rod.query(angle, budget, method)
        elapsed = time.perf_counter() - started
        if abs(row["elements"] - budget) > 0.05 * budget:
            raise ValueError(f"Element count {row['elements']} outside ±5% of {budget}")
        row.update(status="ok", wall_seconds=elapsed)
    except Exception as exc:
        row = dict(angle=angle, budget=budget, method=method, status="failed",
                   error=f"{type(exc).__name__}: {exc}", wall_seconds=time.perf_counter()-started)
    return row


def errors(row, ref):
    return {m: 100 * abs(row["metrics"][m] / ref["metrics"][m] - 1) for m in rod.MEASURES}


def assess(rows):
    results = {(r["angle"], r["budget"], r["method"]): r for r in rows if r["status"] == "ok"}
    angles = {}
    comparisons = []
    for angle in ANGLES:
        ref = results.get((angle, 100000, "uniform"))
        check = results.get((angle, 50000, "uniform"))
        change = errors(check, ref) if check and ref else None
        threshold = max(1.0, *change.values()) if change else None
        scores = {}
        for method in METHODS:
            row = results.get((angle, BUDGET, method))
            if row and ref:
                err = errors(row, ref)
                scores[method] = dict(errors_pct=err, worst_pct=max(err.values()),
                                      elements=row["elements"], wall_seconds=row["wall_seconds"])
        angles[angle] = dict(reference_change_pct=change, threshold_pp=threshold, scores=scores)
        for method in METHODS[:2]:
            base, new = scores.get(method), scores.get("roi")
            pair = dict(angle=angle, comparator=method, threshold_pp=threshold, status="unavailable")
            if base and new:
                gains = {m: base["errors_pct"][m] - new["errors_pct"][m] for m in rod.MEASURES}
                gain = base["worst_pct"] - new["worst_pct"]
                pair.update(gain_pp=gain, per_metric_gain_pp=gains,
                            unimproved_metrics=[m for m, v in gains.items() if v <= 0],
                            roi_to_comparator_wall_ratio=new["wall_seconds"] / base["wall_seconds"])
                if threshold is not None:
                    pair["status"] = "pass" if gain > threshold else "fail"
            comparisons.append(pair)
    passed = all(pair["status"] == "pass" for pair in comparisons)
    complete = all(pair["status"] != "unavailable" for pair in comparisons)
    return dict(angles=angles, comparisons=comparisons, passed=passed,
                verdict=("pass" if passed else "fail") if complete else "incomplete")


def provenance():
    scripts = Path(__file__).resolve().parent
    frozen = [rod.CAD, *(scripts / n for n in
                         ("rod_mesh.py", "rod_solver.py", "rod_adapt.py", "rod_study.py"))]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in frozen)).hexdigest()
    archive = json.loads((rod.OUT / "results.json").read_bytes())
    if digest != archive["source_sha256"]:
        raise ValueError("ROD1 code/CAD differs from the archived ROD1 fingerprint")
    files = [*frozen, Path(__file__).resolve(), OUT / "protocol.md"]
    return dict(rod1_source_sha256=digest, files_sha256={
        p.relative_to(rod.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }, python=Path(sys.executable).name, python_version=platform.python_version(), platform=platform.platform(),
        packages={n: version(n) for n in ("gmsh", "numpy", "scipy", "scikit-fem", "pyamg")},
        numpy_case_seed=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute the ten cases after GO")
    if not parser.parse_args().run:
        parser.print_help()
        return
    source = provenance()
    dest = OUT / "results.json"
    if dest.exists():
        data = json.loads(dest.read_bytes())
        if data["provenance"] != source:
            raise ValueError("Stored results have different inputs or environment")
    else:
        data = dict(study="ROD3", started_utc=datetime.now(timezone.utc).isoformat(),
                    provenance=source, cases=[])
    done = {(r["angle"], r["budget"], r["method"]) for r in data["cases"]}
    for angle in ANGLES:
        for budget, method in CASES:
            if (angle, budget, method) in done:
                continue
            print(f"begin {angle}° {budget} {method}", flush=True)
            row = run_case(angle, budget, method)
            data["cases"].append(row)
            data["assessment"] = assess(data["cases"])
            data["reference_wall_seconds"] = sum(r["wall_seconds"] for r in data["cases"]
                                                 if r["budget"] != BUDGET)
            data["study_wall_seconds"] = sum(r["wall_seconds"] for r in data["cases"]
                                             if r["budget"] == BUDGET)
            rod.write(dest, data)
            print(row["status"], row.get("error", row.get("elements")), flush=True)
    print("ROD3", data["assessment"]["verdict"], flush=True)
    if data["assessment"]["verdict"] == "incomplete":
        sys.exit(1)


if __name__ == "__main__":
    main()
