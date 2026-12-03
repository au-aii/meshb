"""Run six frozen decision policies without loading test-panel references."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

from surrogate_design_panel import OUT, ROOT, check_new_geometry, parts, problem, read

from scripts.design_benchmark3d import CAP, TIMES, final_gate, predictor, solve_method
from scripts.direct_surrogate3d import predict_problem, sha, verify_hash
from scripts.holdout3d import NumericalFailure
from scripts.linear_data3d import exclusive_output
from scripts.nonlinear_study3d import BUDGET, save_json
from scripts.portable_student3d import restore_design
import torch

METHODS = ("ridge", "geometry", "amr10", "learned")


def direct_bundle(fit, name):
    record, = [spec for spec in fit["candidates"] if spec["name"] == name]
    return dict(model=record["model"], x_scale=fit["x_scale"], y_scale=fit["y_scale"])


def order_for_screen(rows):
    def key(row):
        over = max(0.0, row["ridge"]["final"]["peak"] - CAP)
        return over, row["mass"], row["seed"]
    return [r["seed"] for r in sorted(rows, key=key)[:2]]


def decision_list(rows, method, screen=None):
    lookup = {row["seed"]: row for row in rows}
    start = sum(row["ridge"]["seconds"] for row in rows) if screen is not None else 0.
    ordered = [lookup[seed] for seed in screen] if screen is not None else rows
    running = start
    completed = []
    for row in ordered:
        trial = row[method]
        running += trial["seconds"]
        completed.append(dict(seed=row["seed"], mass=row["mass"], seconds=running,
                              peak=trial["final"]["peak"] if trial["valid"] else None))

    def choose(limit):
        seen = [r for r in completed if r["seconds"] <= limit]
        eligible = [r for r in seen if r["peak"] is not None and r["peak"] <= CAP]
        selected = min(eligible, key=lambda r: (r["mass"], r["seed"])) if eligible else None
        return dict(completed=len(seen), seed=selected["seed"] if selected else None)

    return dict(seeds=[r["seed"] for r in ordered], warm_seconds=running,
                final=choose(float("inf")), deadlines={t:choose(t) for t in TIMES})


def operate(out):
    check_new_geometry()
    frozen = ROOT/"runs/surrogate_s0_verified"
    result_s0 = read(frozen/"results.json")
    verify_hash(frozen/"models.json", result_s0["models_sha256"])
    config = dict(protocol_sha=sha(OUT/"protocol.md"), study_sha=sha(Path(__file__)),
                  panel_sha=sha(Path(__file__).with_name("surrogate_design_panel.py")),
                  frozen_direct=result_s0["models_sha256"], meshb=final_gate(ROOT),
                  hardware=platform.processor(), python=platform.python_version(),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(0), budget=BUDGET, cap=CAP)
    dest = out/"operation.json"
    with exclusive_output(out/"operation-lock"):
        evidence = read(dest) if dest.exists() else dict(config=config, rows=[], complete=False)
        if evidence["config"] != config:
            raise ValueError("Frozen operation configuration has changed")
        if evidence["complete"]:
            return
        start = perf_counter()
        fit = read(frozen/"models.json")
        if fit["selected"] != ["ridge_1"]:
            raise ValueError("Frozen direct model selection changed")
        bundle = direct_bundle(fit, "ridge_1")
        extras = {n:direct_bundle(fit,n) for n in fit["best_mlp"]}
        evidence["direct_setup_s"] = perf_counter()-start
        start = perf_counter()
        restore_design(ROOT/"runs")
        predict_field = predictor(ROOT)
        evidence["meshb_setup_s"] = perf_counter()-start
        rows = evidence["rows"]
        for idx, part in enumerate(parts()):
            prob = problem(part)
            raw = json.loads(prob.to_json())
            if idx == len(rows):
                rows.append(dict(seed=part.seed, mass=part.mass, problem=raw))
            row = rows[idx]
            if row["problem"] != raw or row["seed"] != part.seed:
                raise ValueError("Candidate or ordering changed")
            for method in METHODS[idx:]+METHODS[:idx]:
                if method in row:
                    continue
                start = perf_counter()
                try:
                    if method == "ridge":
                        peak, energy, *tip = predict_problem(bundle, raw).tolist()
                        record = dict(final=dict(peak=peak,energy=energy,tip=tip))
                    else:
                        record = solve_method(prob, method, BUDGET, predict_field)
                    record["valid"] = True
                except NumericalFailure as exc:
                    record = dict(valid=False, reason=str(exc))
                record["seconds"] = perf_counter()-start
                row[method] = record
                save_json(dest,evidence)
                print(part.seed, method, round(record["seconds"],2),flush=True)
            row["mlp"] = {name:predict_problem(model,raw).tolist() for name,model in extras.items()}
        screen = order_for_screen(rows)
        policies = {m:decision_list(rows,m) for m in METHODS}
        policies.update({f"screen_{m}":decision_list(rows,m,screen) for m in ("geometry","learned")})
        evidence.update(complete=True,screen=screen,policies=policies)
        save_json(dest,evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    operate(parser.parse_args().out)
