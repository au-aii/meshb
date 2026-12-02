"""Preregistered fixed versus angle-dependent mesh study on the ROD1 CAD."""

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import rod_learned_sizing as learned
import rod_load_sweep as sweep
import rod_mesh
import rod_quadratic_reference as quadratic
import rod_study as rod


ANGLES = (7.5, 37.5, 52.5, 82.5)
OUT = rod.ROOT / "runs/rod_reuse"
RESULTS = OUT / "results.json"
METHODS = ("A", "B", "C")


def provenance():
    scripts = [Path(module.__file__) for module in
               (rod, rod_mesh, learned, sweep, quadratic, sys.modules["rod_adapt"],
                sys.modules["rod_solver"], sys.modules[__name__])]
    pins = rod.ROOT / "docs/rod-study/requirements.txt"
    packages = {}
    for line in pins.read_text().splitlines():
        if "==" in line:
            name, pin = line.split("==")
            packages[name] = version(name)
            if packages[name] != pin:
                raise RuntimeError(f"{name}: expected {pin}, got {packages[name]}")
    return dict(sha256={p.relative_to(rod.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [*scripts, rod.CAD, pins, OUT / "protocol.md"]},
                versions=packages, python=platform.python_version(), platform=platform.platform(),
                cpu=platform.processor(), threads={k: os.environ[k] for k in THREADS},
                gmsh_options=rod_mesh._OPTIONS.copy(), numpy_seed=0, angles=ANGLES,
                training_angles=learned.TRAIN)


def measured_mesh(generate, *args):
    get_quality = rod_mesh.gmsh.model.mesh.getElementQualities
    observed = []

    def observe(*args, **kwargs):
        values = get_quality(*args, **kwargs)
        if args[1] == "minSICN":
            observed.append(float(np.min(values)))
        return values

    with patch.object(rod_mesh.gmsh.model.mesh, "getElementQualities", observe):
        p, t = generate(*args)
    quality, = observed
    return p, t, quality


def mesh_info(p, t, quality):
    return dict(elements=len(t), nodes=len(p), min_sicn=quality,
                mesh_sha256=learned.mesh_hash(p, t))


def calibrated(rule, target):
    generate = rod.mesh
    best = None
    attempts = []

    def trial(cad, h, mode):
        nonlocal best
        start = perf_counter()
        entry = dict(h_mm=float(h))
        attempts.append(entry)
        try:
            p, t, quality = measured_mesh(generate, cad, h, mode)
            entry.update(elements=len(t), min_sicn=quality)
            if best is None or abs(len(t) - target) < abs(len(best[1]) - target):
                best = (p, t, quality)
            return p, t
        except Exception as exc:
            entry["error"] = str(exc)
            raise
        finally:
            entry["seconds"] = perf_counter() - start

    with patch.object(rod, "mesh", trial):
        try:
            p, t, _ = rod.budget_mesh(rule, target)
        except ValueError as exc:
            if best is None or not str(exc).startswith("Unsatisfied mesh budget"):
                raise
            p, t = best[:2]
    if t is not best[1]:
        raise RuntimeError("Selected calibration trial differs from closest trial")
    info = mesh_info(p, t, best[2])
    info.update(budget=target, within_budget=abs(len(t) - target) <= 0.05 * target,
                calibration=attempts)
    return p, t, info


def teachers(method):
    start = perf_counter()
    (p, t, quality), mesh_s = rod.timed(measured_mesh, learned.coarse_mesh)
    sys_coarse, factor_s = rod.timed(sweep.prepare, p, t)
    rows, rules, targets = [], [], []
    angles = (0, 90) if method == "B" else learned.TRAIN
    lattice = learned.Lattice.from_coarse_mesh(p, t) if method == "C" else None
    for angle in angles:
        direction = sweep.directions([angle])
        u, solve_s = rod.timed(sys_coarse.displacements, direction)
        rule, rule_s = rod.timed(rod.build_size_rule, p, t, u[0])
        row = dict(angle=angle, solve_s=solve_s, rule_s=rule_s)
        if method == "B":
            rules.append(rule)
        else:
            target, row["sample_s"] = rod.timed(lattice.sample, rule)
            targets.append(target)
        rows.append(row)
    info = dict(**mesh_info(p, t, quality), mesh_s=mesh_s, assembly_factor_s=factor_s,
                teachers=rows, teacher_generation_s=perf_counter() - start)
    if method == "B":
        first, second = rules
        return lambda x, y, z: min(first(x, y, z), second(x, y, z)), info
    targets = np.stack(targets)
    coeff, info["fit_s"] = rod.timed(learned.fit, targets)
    info["coefficients_sha256"] = hashlib.sha256(coeff.tobytes()).hexdigest()
    info["train_rmse_unclipped"] = np.sqrt(np.mean(
        (learned.features(angles) @ coeff - targets)**2, axis=1)).tolist()
    return (lattice, coeff), info


def prepare_final(rule, budget, record):
    (p, t, record["mesh"]), record["calibration_s"] = rod.timed(calibrated, rule, budget)
    system, record["assembly_factor_s"] = rod.timed(sweep.prepare, p, t)
    return t, system


def answer(t, system, angle, row):
    direction = sweep.directions([angle])
    u, row["rhs_and_solve_s"] = rod.timed(system.displacements, direction)
    fields, row["recovery_s"] = rod.timed(sweep.recover, system, t, u[0], direction[0])
    row["metrics"] = fields.metrics


def run_method(method, study, save):
    info = study["methods"][method] = dict(queries=[])
    start = perf_counter()
    model = None
    rule = "uniform"
    if method == "B":
        rule, info["training"] = teachers(method)
    if method == "C":
        model, info["training"] = teachers(method)
    else:
        t, system = prepare_final(rule, 12000, info)
    info["preparation_s"] = perf_counter() - start
    save()
    for angle in ANGLES:
        row = dict(angle=angle)
        start = perf_counter()
        if method == "C":
            rule, row["prediction_s"] = rod.timed(learned.predict, model, angle)
            t, system = prepare_final(rule, 12000, row)
        answer(t, system, angle, row)
        row["online_s"] = perf_counter() - start
        info["queries"].append(row)
        save()
    info["online_s"] = sum(row["online_s"] for row in info["queries"])
    info["four_query_total_s"] = info["preparation_s"] + info["online_s"]
    save()


def p1_reference(angle):
    row = dict(angle=angle)
    start = perf_counter()
    t, system = prepare_final("uniform", 100000, row)
    answer(t, system, angle, row)
    row["total_s"] = perf_counter() - start
    return row


def run_p2(study, save):
    ref = study["references"]["P2"] = dict(levels={}, cases=[])
    def mesh(target):
        (p, t, info), ref["calibration_s"] = rod.timed(calibrated, "uniform", target)
        ref["mesh"] = info
        return p, t, info["calibration"]

    # run_level checkpoints immediately after each solve, including its P1 lift.
    previous = perf_counter()
    def checkpoint():
        nonlocal previous
        case = ref["cases"][-1]
        case["elapsed_since_previous_s"] = perf_counter() - previous
        save()
        previous = perf_counter()

    with patch.object(quadratic, "uniform_mesh", mesh):
        quadratic.run_level(24000, ANGLES, ref, checkpoint)
    ref["total_s"] = sum(r["elapsed_since_previous_s"] for r in ref["cases"])
    save()


def assess(study):
    methods = study["methods"]
    refs = study["references"]
    scores = []
    for name, cases in (("P1", refs["P1"]), ("P2", refs["P2"]["cases"])):
        for i, ref in enumerate(cases):
            angle = ref["angle"]
            target = ref["metrics"] if name == "P1" else ref["p2"]
            row = dict(reference=name, angle=angle, methods={})
            maximum = {}
            for method, info in methods.items():
                query = info["queries"][i]
                if query["angle"] != angle or angle != ANGLES[i]:
                    raise ValueError("Angle mismatch")
                signed = {q: 100 * (query["metrics"][q] / target[q] - 1) for q in rod.MEASURES}
                absolute = {q: abs(v) for q, v in signed.items()}
                maximum[method] = max(absolute.values())
                row["methods"][method] = dict(signed_pct=signed, absolute_pct=absolute,
                                              score_pct=maximum[method])
            for left, right in (("B","C"), ("A","C"), ("A","B")):
                row[f"{left}_minus_{right}_pp"] = maximum[left] - maximum[right]
            scores.append(row)
    meshes = [methods[m]["mesh"] for m in ("A", "B")]
    meshes += [r["mesh"] for r in methods["C"]["queries"] + refs["P1"]]
    meshes.append(refs["P2"]["mesh"])
    budget_ok = all(m["within_budget"] for m in meshes)
    result = dict(scores=scores, all_final_meshes_within_budget=budget_ok)
    for method in ("B", "A"):
        failures = [dict(angle=r["angle"], reference=r["reference"]) for r in scores
                    if r[f"{method}_minus_C_pp"] > 1.0]
        cost = methods[method]["four_query_total_s"] / methods["C"]["four_query_total_s"]
        result[method] = dict(score_failures=failures, cost_ratio_to_C=cost,
                              reuse_candidate=budget_ok and not failures and cost <= 0.5)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if not parser.parse_args().run:
        parser.print_help()
        return
    rod_mesh._OPTIONS["Mesh.RandomSeed"] = 0
    np.random.seed(0)
    study = dict(provenance=provenance(), started_utc=datetime.now(timezone.utc).isoformat(),
                 methods={}, references=dict(P1=[]))
    with RESULTS.open("x", encoding="utf8") as stream:
        json.dump(study, stream, allow_nan=False)

    def save():
        rod.write(RESULTS, study)

    try:
        for method in METHODS:
            study["stage"] = method
            print(f"Running {method}", flush=True)
            run_method(method, study, save)
        for angle in ANGLES:
            study["stage"] = f"P1 {angle}"
            print(study["stage"], flush=True)
            study["references"]["P1"].append(p1_reference(angle))
            save()
        study["stage"] = "P2"
        print("Running shared P2", flush=True)
        run_p2(study, save)
        study["assessment"] = assess(study)
        study["stage"] = "complete"
        study["finished_utc"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        study["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
