"""Tighter-budget sensitivity check for the frozen ROD1 60-degree comparison."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from importlib import import_module, metadata
from pathlib import Path
from time import perf_counter

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for name in THREAD_VARS:
    os.environ[name] = "1"
sys.dont_write_bytecode = True

from rod_study import CAD, MEASURES, ROOT, build_size_rule, mesh, solve, timed, write
import numpy as np

OUT = ROOT / "runs/rod_seeded"
VALIDATION = OUT / "validation.json"
ORIGINAL = ROOT / "runs/rod1_final"
ANGLE = 60
BUDGETS = (12000, 24000)
METHODS = ("uniform", "adaptive")
SEED = 0
MAX_MESH_CALLS = 20
FROZEN_SOURCE = "7822e642bd6aacb3c4cdac469dece97ff3e9c49b49db271c7e903ab12074332f"
ARCHIVES = {
    "60_50000_uniform.json": "2b0253c1602a04c7a624125a100b6a384666cbad63849b764d9333c7e627b5d3",
    "60_100000_uniform.json": "2c3f4a67c965c143ae0a44939ce85c3af7d6a396c893e95d4b9f82e8bf285b61",
    "results.json": "5b639f436dd246bead02a4ae7d98baff8d39a0a1d793bb5332b51b85c7fa40df",
}
PINS = {"gmsh": "4.15.2", "numpy": "2.5.5", "scipy": "1.18.1",
        "scikit-fem": "12.0.2", "pyamg": "5.4.1"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_bytes(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def provenance():
    if platform.system() != "Windows" or sys.implementation.name != "cpython" or sys.version_info[:3] != (3, 13, 5):
        raise ValueError("Expected the ROD1 Windows CPython 3.13.5 environment")
    packages = {}
    for name, pin in PINS.items():
        module = import_module("skfem" if name == "scikit-fem" else name)
        distribution = metadata.distribution(name)
        installed = distribution.version
        if installed != pin or module.__version__ != pin:
            raise ValueError(f"{name}: expected {pin}, installed {installed}, imported {module.__version__}")
        module_file = Path(module.__file__).resolve()
        package_root = Path(distribution.locate_file("")).resolve()
        packages[name] = {"version": installed,
                          "module": module_file.relative_to(package_root).as_posix(),
                          "module_sha256": digest(module_file.read_bytes())}

    paths = [ROOT / "scripts" / f"rod_{name}.py" for name in ("mesh", "solver", "adapt", "study")]
    combined = digest(CAD.read_bytes() + b"".join(text_bytes(p) for p in paths))
    if combined != FROZEN_SOURCE:
        raise ValueError(f"Frozen CAD or ROD1 scripts differ: {combined}")

    reference = {}
    archived = {}
    for filename, expected in ARCHIVES.items():
        data = text_bytes(ORIGINAL / filename)
        if digest(data) != expected:
            raise ValueError(f"Frozen reference changed: {filename}")
        record = json.loads(data)
        if record["source_sha256"] != combined:
            raise ValueError(f"Incompatible source: {filename}")
        if filename == "results.json":
            archived = {str(b): {"gain_pp": record["confirmation_gain_pp"][str(b)],
                                 "elements": {c["method"]: c["elements"] for c in record["cases"]
                                              if c["angle"] == ANGLE and c["budget"] == b}}
                        for b in BUDGETS}
        else:
            reference[str(record["budget"])] = {"elements": record["elements"],
                                                **{q: record["metrics"][q] for q in MEASURES}}
    return {
        "rod1_source_sha256": combined, "archive_sha256": ARCHIVES,
        "replay_sha256": digest(text_bytes(Path(__file__))),
        "protocol_sha256": digest(text_bytes(OUT / "protocol.md")),
        "python": {"implementation": platform.python_implementation(),
                   "version": platform.python_version(), "executable_name": Path(sys.executable).name},
        "packages": packages,
        "threads": {k: os.environ[k] for k in THREAD_VARS},
        "solver": "PyAMG smoothed aggregation + CG", "numpy_seed_per_case_and_solve": SEED,
        "gmsh_seed": 1, "angle_deg": ANGLE, "budgets": list(BUDGETS), "methods": list(METHODS),
        "tolerance_pct": 1, "max_mesh_calls_including_probe": MAX_MESH_CALLS,
        "reference": reference, "registered_60deg": archived,
    }


def measure_mesh(trials, h, mode, stage):
    started = perf_counter()
    trial = {"stage": stage, "h_mm": h}
    trials.append(trial)
    try:
        p, t = mesh(CAD, h, mode)
        trial["elements"] = len(t)
        return p, t
    except Exception as exc:
        if "PLC Error" not in str(exc):
            raise
        trial["error"] = str(exc)
        return None
    finally:
        trial["seconds"] = perf_counter() - started


def budget_mesh(mode, budget, trials):
    h = 4 * (12000 / budget) ** (1 / 3)
    lower = upper = None
    while len(trials) < MAX_MESH_CALLS:
        candidate = measure_mesh(trials, h, mode, "budget")
        if candidate is None:
            h *= 0.981
            continue
        n = len(candidate[1])
        if 100 * abs(n - budget) <= budget:
            return candidate
        if n > budget:
            lower = h
        else:
            upper = h
        if lower is not None and upper is not None:
            h = math.sqrt(lower * upper)
        else:
            h *= max(0.65, min(1.65, (n / budget) ** 0.45))
    return None


def seeded_solve(p, t, return_u=False):
    # PyAMG 5.4.1 samples its spectral-radius start vector from NumPy's legacy RNG.
    np.random.seed(SEED)
    result, seconds = timed(solve, p, t, ANGLE, return_u)
    metrics = result[0] if return_u else result
    if metrics["cg_iterations"] < 1:
        raise RuntimeError("Expected the frozen iterative solver, got the direct path")
    return result, seconds


def run_case(budget, method, reference):
    np.random.seed(SEED)
    trials = []
    row = {"angle_deg": ANGLE, "budget": budget, "method": method, "seed": SEED,
           "mesh_trials": trials, "probe_solve_seconds": 0.0, "estimate_seconds": 0.0,
           "final_solve_seconds": None}
    mode = method
    if method == "adaptive":
        coarse = measure_mesh(trials, 4.0, "uniform", "probe")
        if coarse is None:
            row.update(status="infeasible", reason="fixed_probe_meshing_failed")
        else:
            (row["probe_metrics"], u), row["probe_solve_seconds"] = seeded_solve(*coarse, True)
            mode, row["estimate_seconds"] = timed(build_size_rule, *coarse, u)

    if "status" not in row:
        final = budget_mesh(mode, budget, trials)
        if final is None:
            row.update(status="infeasible", reason="mesh_call_limit")
        else:
            metrics, seconds = seeded_solve(*final)
            errors = {q: 100 * abs(metrics[q] / reference[q] - 1) for q in MEASURES}
            row.update(status="complete", elements=len(final[1]), nodes=len(final[0]),
                       metrics=metrics, errors_pct=errors, score_pct=max(errors.values()),
                       final_solve_seconds=seconds)
    counts = [t["elements"] for t in trials if t["stage"] == "budget" and "elements" in t]
    row["closest_attempt_elements"] = min(counts, key=lambda n: abs(n - budget), default=None)
    row["meshing_seconds"] = sum(t["seconds"] for t in trials)
    row["total_seconds"] = (row["meshing_seconds"] + row["probe_solve_seconds"]
                            + row["estimate_seconds"] + (row["final_solve_seconds"] or 0))
    return row


def report(meta, cases):
    pairs = {}
    for b in BUDGETS:
        pair = [cases.get(f"{b}_{m}") for m in METHODS]
        if any(r is None for r in pair):
            pairs[str(b)] = {"status": "pending"}
        elif any(r["status"] == "infeasible" for r in pair):
            pairs[str(b)] = {"status": "infeasible"}
        else:
            uniform, adaptive = pair
            gain = uniform["score_pct"] - adaptive["score_pct"]
            pairs[str(b)] = {
                "status": "complete", "elements": {r["method"]: r["elements"] for r in pair},
                "adaptive_minus_uniform_elements": adaptive["elements"] - uniform["elements"],
                "element_gap_pct_of_uniform": 100 * (adaptive["elements"] / uniform["elements"] - 1),
                "gain_pp": gain, "change_from_registered_gain_pp": gain - meta["registered_60deg"][str(b)]["gain_pp"],
                "error_reduction_pp": {q: uniform["errors_pct"][q] - adaptive["errors_pct"][q] for q in MEASURES},
                "total_seconds": {r["method"]: r["total_seconds"] for r in pair},
                "adaptive_over_uniform_total_time": adaptive["total_seconds"] / uniform["total_seconds"],
            }
    status = "awaiting_go" if not cases else "partial"
    if all(p["status"] != "pending" for p in pairs.values()):
        status = "infeasible" if any(p["status"] == "infeasible" for p in pairs.values()) else "complete"
    refs = meta["reference"]
    reference_change = max(100 * abs(refs["50000"][q] / refs["100000"][q] - 1) for q in MEASURES)
    threshold = max(1.0, reference_change)
    payload = {"provenance": meta, "cases": cases}
    checksum = digest(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    return {**payload, "payload_sha256": checksum, "status": status, "pairs": pairs,
            "reference_change_pct": reference_change, "comparison_threshold_pp": threshold,
            "both_gains_exceed_threshold": all(p["gain_pp"] > threshold for p in pairs.values())
            if status == "complete" else None}


def load_cases(meta):
    saved = json.loads(VALIDATION.read_text(encoding="utf-8"))
    if saved["provenance"] != meta:
        raise ValueError("Stale validation: source, protocol, reference or environment changed")
    cases = saved["cases"]
    expected = {f"{b}_{m}" for b in BUDGETS for m in METHODS}
    if not cases.keys() <= expected or report(meta, cases) != saved:
        raise ValueError("Invalid validation checkpoint or inconsistent pair summary")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "prepare", "run"), nargs="?", default="check")
    action = parser.parse_args().action
    meta = provenance()
    if action == "check":
        cases = load_cases(meta)
    else:
        # Windows removes this exclusive handle on process exit, including a crash.
        lock = os.open(OUT / ".replay.lock", os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY)
        try:
            cases = load_cases(meta) if VALIDATION.exists() else {}
            if not VALIDATION.exists():
                write(VALIDATION, report(meta, cases))
            if action == "run":
                for budget in BUDGETS:
                    for method in METHODS:
                        key = f"{budget}_{method}"
                        if key in cases:
                            continue
                        print(f"Starting {ANGLE} deg {key}", flush=True)
                        cases[key] = run_case(budget, method, meta["reference"]["100000"])
                        write(VALIDATION, report(meta, cases))
                        print(key, cases[key]["status"], flush=True)
        finally:
            os.close(lock)
    print(report(meta, cases)["status"], f"({len(cases)}/4 cases)")


if __name__ == "__main__":
    main()
