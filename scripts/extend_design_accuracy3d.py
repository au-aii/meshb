"""D1b: extend only censored common-accuracy trials, keeping the complete D1 primary analysis."""
import argparse
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.certify_design3d import TOLERANCE, report
from scripts.design_benchmark3d import METHODS, final_gate, predictor, read_json, series, solve_method
from scripts.holdout3d import NumericalFailure
from scripts.linear_data3d import digest, exclusive_output
from scripts.nonlinear_study3d import errors, save_json

EXTRA_BUDGETS = (40000, 80000)


def gmsh_generation_failure(exc):
    trace = exc.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_globals.get("__name__") == "gmsh" and frame.f_code.co_name == "generate":
            return True
        trace = trace.tb_next
    return False


def measure_pair(part, method, budget, predict):
    # D1's frozen solver is reused. The larger meshes can also fail through Gmsh's generic exception.
    started = time.perf_counter()
    loads = {}
    for direction in (0, 1):
        try:
            loads[str(direction)] = solve_method(part.at(direction), method, budget, predict)
        except Exception as exc:
            if not isinstance(exc, NumericalFailure) and not gmsh_generation_failure(exc):
                raise
            return dict(seed=part.seed, mass=part.mass, loads=loads, valid=False, failed_load=direction,
                        failure=f"{type(exc).__name__}: {exc}", seconds=time.perf_counter()-started)
    return dict(seed=part.seed, mass=part.mass, loads=loads, valid=True,
                estimated_peak=max(v["final"]["peak"] for v in loads.values()), seconds=time.perf_counter()-started)


def compare(row, refs):
    if not row["valid"]:
        return {"valid": False, "reason": row["failure"]}
    evidence = {"valid": True}
    for level in ("low", "high"):
        values = [errors(row["loads"][str(d)]["final"], refs[d][level]) for d in (0, 1)]
        evidence[level] = values
        evidence[level + "_pass"] = all(v[k] <= limit for v in values for k, limit in TOLERANCE.items())
    return evidence


def outcome(base, attempts):
    if base["status"] in ("reached", "uncertain_reference"):
        if attempts:
            raise ValueError("Unexpected supplementary trial for a completed or uncertified case")
        return dict(status=base["status"], warm_seconds=base.get("warm_seconds"),
                    budget=base["levels"][-1]["budget"] if base["status"] == "reached" else None)
    seconds = base["warm_seconds"]
    sensitive = base["status"] == "reference_sensitive"
    for budget in EXTRA_BUDGETS:
        attempt = attempts.get(str(budget))
        if attempt is None:
            return dict(status="pending", warm_seconds=seconds, budget=None)
        seconds += attempt["measurement"]["seconds"]
        check = attempt["check"]
        if check["valid"]:
            if check["low_pass"] and check["high_pass"]:
                return dict(status="reached", warm_seconds=seconds, budget=budget)
            sensitive |= check["low_pass"] != check["high_pass"]
    return dict(status="reference_sensitive" if sensitive else "budget_ceiling", warm_seconds=seconds, budget=None)


def series_config(d1, idx, method):
    parts = series(idx)[:2]
    return dict(primary=digest(d1/"results.json"), source=digest(Path(__file__)), series=idx, method=method,
                extra_budgets=list(EXTRA_BUDGETS), tolerances=TOLERANCE,
                references={str(p.seed):[digest(d1/"refs"/f"{p.seed}_{d}"/"certification.json") for d in (0, 1)]
                            for p in parts})


def verify_attempt(attempt, part, budget, refs):
    measured = attempt["measurement"]
    if measured["seed"] != part.seed or measured["mass"] != part.mass or measured["seconds"] <= 0:
        raise ValueError("Wrong design or invalid measurement duration")
    for solution in measured["loads"].values():
        if any(abs(step["elements"] - budget) > .05*budget for step in solution["steps"]):
            raise ValueError("Incorrect supplementary element budget")
    if attempt["scoring_seconds"] < 0 or compare(measured, refs) != attempt["check"]:
        raise ValueError("Supplementary result differs from independent references")


def run_worker(study, d1, out, idx, method, started):
    original = read_json(d1/"results.json")["matched_accuracy"][f"{idx}_{method}"]
    cfg = series_config(d1, idx, method)
    destination = out/str(idx)/method
    with exclusive_output(destination):
        path = destination/"trial.json"
        state = read_json(path) if path.exists() else dict(config=cfg, startup_seconds=[], cases={key:{} for key in original})
        if state["config"] != cfg or set(state["cases"]) != set(original):
            raise ValueError("Changed D1b protocol or original D1 evidence")
        parts = series(idx)[:2]
        pending = any(outcome(base, state["cases"][key])["status"] == "pending" for key,base in original.items())
        if not pending:
            if not path.exists():
                save_json(path,state)
            return
        predict = predictor(study) if method == "learned" else None
        state["startup_seconds"].append(time.perf_counter()-started)
        save_json(path,state)
        for part in parts:
            key = str(part.seed)
            attempts = state["cases"][key]
            base = original[key]
            refs = [read_json(d1/"refs"/f"{part.seed}_{d}"/"certification.json") for d in (0, 1)]
            if (base["status"] == "uncertain_reference") != (not all(r["valid"] for r in refs)):
                raise ValueError("Changed original reference status")
            for budget in EXTRA_BUDGETS:
                if outcome(base, attempts)["status"] != "pending":
                    break
                if str(budget) in attempts:
                    continue
                measured = measure_pair(part, method, budget, predict)
                scoring_start = time.perf_counter()
                check = compare(measured, refs)
                attempts[str(budget)] = dict(measurement=measured, check=check,
                                             scoring_seconds=time.perf_counter()-scoring_start)
                verify_attempt(attempts[str(budget)],part,budget,refs)
                save_json(path,state)
                print("supplementary budget completed", idx,method,key,budget,flush=True)
        save_json(path,state)


def summarize(d1, out):
    primary = read_json(d1/"results.json")
    all_cases = {}
    for idx in range(3):
        for method in METHODS:
            group = f"{idx}_{method}"
            state = read_json(out/str(idx)/method/"trial.json")
            if state["config"] != series_config(d1,idx,method):
                raise ValueError("Supplementary inputs changed")
            scores = {}
            for part in series(idx)[:2]:
                key = str(part.seed)
                base = primary["matched_accuracy"][group][key]
                attempts = state["cases"][key]
                refs = [read_json(d1/"refs"/f"{part.seed}_{d}"/"certification.json") for d in (0,1)]
                prefix = {}
                for budget in EXTRA_BUDGETS:
                    if str(budget) in attempts:
                        if outcome(base,prefix)["status"] != "pending" or (budget==80000 and "40000" not in prefix):
                            raise ValueError("Skipped a budget or ran past the registered stopping rule")
                        verify_attempt(attempts[str(budget)],part,budget,refs)
                        prefix[str(budget)] = attempts[str(budget)]
                score = outcome(base,prefix)
                if score["status"]=="pending" or len(prefix)!=len(attempts):
                    raise ValueError("Incomplete or unregistered supplementary trial")
                scores[key] = dict(original_status=base["status"], original_seconds=base.get("warm_seconds"), **score)
            all_cases[group] = scores
    recovery = {}
    for method in ("geometry","amr10"):
        differences = []
        for idx in range(3):
            candidate = all_cases[f"{idx}_learned"]
            baseline = all_cases[f"{idx}_{method}"]
            for k,v in candidate.items():
                if v["status"] == baseline[k]["status"] == "reached":
                    differences.append(baseline[k]["warm_seconds"] - v["warm_seconds"])
        saving = statistics.mean(differences) if differences else None
        recovery[method] = dict(n_requested=6, n_matched=len(differences), paired_warm_savings_seconds=differences,
                                mean_saving=saving, payback=math.ceil(primary["preparation"]["serial_sum_seconds"]/saving)
                                if len(differences)==6 and saving>0 else None)
    return dict(primary=digest(d1/"results.json"), cases=all_cases, recovery=recovery,
                original_recovery=primary["recovery"], prep_worker_seconds=primary["preparation"]["serial_sum_seconds"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--d1", type=Path, default=Path("runs/design_d1"))
    parser.add_argument("--out", type=Path, default=Path("runs/design_d1b"))
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    parser.add_argument("--series", type=int, choices=range(3), help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        run_worker(args.study,args.d1,args.out,args.series,args.worker,args.started)
    else:
        if report(args.study,args.d1,final_gate(args.study)) != read_json(args.d1/"results.json"):
            raise ValueError("Original D1 report could not be reconstructed")
        with exclusive_output(args.out/"single_timing_process"):
            for idx in range(3):
                for method in METHODS[idx:]+METHODS[:idx]:
                    cmd=[sys.executable,str(Path(__file__).resolve()),"--study",str(args.study.resolve()),
                         "--d1",str(args.d1.resolve()),"--out",str(args.out.resolve()),"--series",str(idx),"--worker",method]
                    subprocess.run([*cmd,"--started",str(time.perf_counter())],check=True)
            save_json(args.out/"results.json",summarize(args.d1,args.out))
