"""S1 direct-screened FEM confirmation and independent reference adjudication."""
import argparse
import itertools
import math
from pathlib import Path
from time import perf_counter

from surrogate_design_panel import OUT, ROOT, parts, problem, read
from surrogate_design_operate import METHODS, direct_bundle, order_for_screen
from scripts.certify_design3d import TOLERANCE
from scripts.design_benchmark3d import CAP, TIMES, predictor, solve_method
from scripts.direct_surrogate3d import predict_problem, sha
from scripts.holdout3d import NumericalFailure
from scripts.linear_data3d import exclusive_output
from scripts.nonlinear_study3d import BUDGET, convergence, errors, save_json
import numpy as np


def choose(rows):
    eligible = [r for r in rows if r["peak"] is not None and r["peak"] <= CAP]
    return min(eligible,key=lambda r:(r["mass"],r["seed"]))["seed"] if eligible else None


def confirm(out):
    """Run both deployed two-stage paths again, timing the entire online operation."""
    dest = out/"confirmation.json"
    with exclusive_output(out/"confirmation-lock"):
        original = read(out/"operation.json")
        if not original["complete"]:
            raise ValueError("Complete single-method measurements first")
        config = dict(operation_sha=sha(out/"operation.json"), source=sha(Path(__file__)))
        data = read(dest) if dest.exists() else dict(config=config, procedures={})
        if data["config"] != config:
            raise ValueError("Frozen confirmation inputs changed")
        candidates = {part.seed:part for part in parts()}
        for method in ("geometry","learned"):
            if method in data["procedures"]:
                continue
            start = perf_counter()
            fit = read(ROOT/"runs/surrogate_s0_verified/models.json")
            direct = direct_bundle(fit, "ridge_1")
            predict_field = predictor(ROOT) if method=="learned" else None
            setup = perf_counter()-start
            start = perf_counter()
            screening = []
            for row in original["rows"]:
                vec = predict_problem(direct,row["problem"])
                screening.append(dict(seed=row["seed"],mass=row["mass"],ridge=dict(final=dict(peak=vec[0]))))
            shortlist = order_for_screen(screening)
            screened_s = perf_counter()-start
            if shortlist != original["screen"]:
                raise ValueError("Independent screening produced a different shortlist")
            finished = []
            for seed in shortlist:
                part = candidates[seed]
                try:
                    result = solve_method(problem(part),method,BUDGET,predict_field)
                    receipt = dict(valid=True,final=result["final"],steps=len(result["steps"]))
                except NumericalFailure as exc:
                    receipt = dict(valid=False,failure=str(exc))
                finished.append(dict(seed=seed,mass=part.mass,receipt=receipt,
                                     peak=receipt["final"]["peak"] if receipt["valid"] else None,
                                     elapsed_s=perf_counter()-start))
            choice = choose(finished)
            elapsed = perf_counter()-start
            if choice != original["policies"]["screen_"+method]["final"]["seed"]:
                raise ValueError("Independent two-stage recommendation changed")
            for r in finished:
                base = next(v for v in original["rows"] if v["seed"] == r["seed"])[method]
                if base["valid"] != r["receipt"]["valid"]:
                    raise ValueError("Independent solve validity changed")
                if base["valid"] and any(v>1e-8 for v in errors(r["receipt"]["final"],base["final"]).values()):
                    raise ValueError("Independent FEM result changed")
            data["procedures"][method] = dict(setup_s=setup, screen_s=screened_s, shortlist=shortlist,
                finished=finished, choice=choice, total_s=elapsed, deadlines={
                    t:dict(completed=sum(r["elapsed_s"]<=t for r in finished),
                           seed=choose([r for r in finished if r["elapsed_s"]<=t])) for t in TIMES})
            save_json(dest,data)
            print(f"Executed ridge screening plus {method} in {elapsed:.3f} s",flush=True)


def reference(out, row):
    path = out/"refs"/str(row["seed"])/"reference.json"
    result = read(path)
    if result["config"]["problem"] != row["problem"] or not result["complete"]:
        raise ValueError("Incomplete or mismatched reference")
    entry = dict(hash=sha(path), costs=sum(v["mesh_and_solve_seconds"] for v in result["solves"].values()),
                 levels=result.get("ref_levels",[]), valid=result["valid"], status="uncertain")
    if not result["valid"]:
        return entry, []
    pair = [result["solves"][str(k)] for k in result["ref_levels"]]
    if not convergence(*pair)["passed"] or convergence(*pair) != result["decision"]:
        raise ValueError("Invalid archived convergence certificate")
    peaks = [p["peak"] for p in pair]
    entry["status"] = "feasible" if max(peaks)<=CAP else "violated" if min(peaks)>CAP else "uncertain"
    entry["peaks"] = peaks
    return entry, pair


def score(out):
    operation, replay = read(out/"operation.json"), read(out/"confirmation.json")
    if not operation["complete"] or replay["config"]["operation_sha"] != sha(out/"operation.json"):
        raise ValueError("Confirmation is not for these measurements")
    audit = {}
    scores = {}
    for row in operation["rows"]:
        ref,pair = reference(out,row)
        ref["mass"] = row["mass"]
        audit[row["seed"]] = ref
        trials = {m:row[m] for m in METHODS}
        for name,(pk,en,*tip) in row["mlp"].items():
            trials[name] = dict(valid=True,final=dict(peak=pk,energy=en,tip=tip))
        for name,trial in trials.items():
            values = scores.setdefault(name,[])
            record = dict(seed=row["seed"],valid=trial["valid"],certified=ref["valid"])
            if trial["valid"]:
                record["estimated_feasible"] = trial["final"]["peak"]<=CAP
            if pair and trial["valid"]:
                low,high = [errors(trial["final"],p) for p in pair]
                record.update(low=low,high=high, pass_d1=all(e[k]<=TOLERANCE[k] for e in (low,high) for k in TOLERANCE),
                              pass_10pct=all(v<=.1 for e in (low,high) for v in e.values()),
                              signed_peak=trial["final"]["peak"]/pair[-1]["peak"]-1)
            values.append(record)
    summary = {}
    for name, rows in scores.items():
        valid = [r for r in rows if "high" in r]
        label = lambda r:audit[r["seed"]]["status"]
        summary[name] = dict(scored=len(valid),passed_d1=sum(r["pass_d1"] for r in valid),
            passed_10pct=sum(r["pass_10pct"] for r in valid),
            false_safe=sum(label(r)=="violated" and r["estimated_feasible"] for r in valid),
            violated=sum(label(r)=="violated" for r in valid),
            false_reject=sum(label(r)=="feasible" and not r["estimated_feasible"] for r in valid),
            feasible=sum(label(r)=="feasible" for r in valid),
            errors={m:dict(mean=np.mean([r["high"][m] for r in valid]),worst=max(r["high"][m] for r in valid))
                    for m in TOLERANCE} if valid else {})
    feasible = [s for s,r in audit.items() if r["status"]=="feasible"]
    best = min(feasible,key=lambda s:(audit[s]["mass"],s)) if feasible else None
    proven = best is not None and all(r["status"]!="uncertain" or r["mass"]>audit[best]["mass"] for r in audit.values())
    def judge(seed):
        state = audit[seed]["status"] if seed is not None else "no recommendation"
        gap = (audit[seed]["mass"]-audit[best]["mass"] if proven and state=="feasible" else None)
        return dict(seed=seed,status=state,mass=audit[seed]["mass"] if seed is not None else None,
                    optimal_mass_gap=gap)
    decisions = {}
    for name,raw in operation["policies"].items():
        if name.startswith("screen_"):
            proc = replay["procedures"][name.removeprefix("screen_")]
            elapsed, choice, deadlines = proc["total_s"],proc["choice"],proc["deadlines"]
        else:
            elapsed, choice, deadlines = raw["warm_seconds"],raw["final"]["seed"],raw["deadlines"]
        decisions[name] = dict(total_s=elapsed, final=judge(choice), deadlines={
            t:dict(completed=r["completed"],decision=judge(r["seed"])) for t,r in deadlines.items()})
    legacy = read(ROOT/"runs/surrogate_s0_verified/results.json")
    cost = legacy["cost"]
    fits = legacy["timing"]["all_candidate_fit_seconds"]
    training = dict(geometry=0.,amr10=0.,ridge=cost["direct_minimum_reference_task_seconds"]+fits,
                    learned=cost["recorded_campaign_task_seconds"])
    equal = []
    for a,b in itertools.combinations(METHODS,2):
        if summary[a]["passed_d1"] != len(audit) or summary[b]["passed_d1"] != len(audit):
            continue
        expensive, cheaper = sorted((a,b),key=lambda m:training[m],reverse=True)
        start_delta = training[expensive]-training[cheaper]
        warm_saving = decisions[cheaper]["total_s"]-decisions[expensive]["total_s"]
        payback = math.ceil(start_delta/warm_saving) if start_delta>0 and warm_saving>0 else None
        equal.append(dict(higher_prep=expensive,lower_prep=cheaper,
                          extra_preparation=start_delta,seconds_saved_per_panel=warm_saving,
                          break_even_panels=payback))
    result = dict(audit=audit,measurements=scores,summary=summary,decisions=decisions,
                  best_certified=best,optimality_certified=proven,
                  best_retained=best in operation["screen"] if proven else None,
                  reference_task_s=sum(r["costs"] for r in audit.values()),
                  preparation_task_s=training, extra_training_s=0.,
                  combined_ridge_meshb_preparation_task_s=training["learned"]+fits,
                  equal_accuracy_cost_pairs=equal)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--action",choices=("confirm","score","check"),required=True)
    args = parser.parse_args()
    if args.action=="confirm":
        confirm(args.out)
    else:
        result = score(args.out)
        import json
        # JSON object keys for the archived seed-indexed audit are strings.
        result = json.loads(json.dumps(result,allow_nan=False))
        target = args.out/"results.json"
        if args.action=="check":
            if read(target)!=result:
                raise ValueError("Saved S1 results differ from the independent reconstruction")
            print("All reference certificates, policy decisions, scores and costs reproduced.")
        else:
            save_json(target,result)
