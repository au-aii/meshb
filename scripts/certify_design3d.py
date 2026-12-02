"""Independently certify D1 recommendations and time-to-accuracy on the fixed design sequences."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import math
import json
from collections import Counter
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.design_benchmark3d import BUDGETS,CAP,METHODS,TIMES,accuracy_config,final_gate,read_json,recommendations,series
from scripts.holdout3d import physics,NumericalFailure
from scripts.linear_data3d import digest,exclusive_output
from scripts.nonlinear_study3d import AMPLITUDE,convergence,errors,p2_geometry,references,save_json,solve_hyperelastic,summarize
import numpy as np

TOLERANCE=dict(peak=.10,tip=.10,energy=.02)


def certify(part,d,out,gate):
    folder=out/"refs"/f"{part.seed}_{d}"
    with exclusive_output(folder):
        dest=folder/"certification.json"
        prob=part.at(d)
        cfg=dict(gate=gate,source=digest(Path(__file__)),problem=prob.to_json())
        if dest.exists():
            if read_json(dest)["config"]!=cfg:
                raise ValueError("Changed design certification")
            return
        path=folder/"reference.json"
        row=read_json(path) if path.exists() else dict(config=cfg,solves={})
        if row["config"]!=cfg:
            raise ValueError("Stale design reference")
        try:
            np.random.seed(0)
            if "100000" not in row["solves"]:
                physics(references,prob,row,path)
                if not row["decision"]["passed"]:
                    start=time.perf_counter()
                    sol=physics(solve_hyperelastic,prob,physics(p2_geometry,prob,100000),AMPLITUDE)
                    row["solves"]["100000"]=physics(summarize,sol,time.perf_counter()-start)
                    row["ref_levels"]=[50000,100000]
                    row["decision"]=convergence(row["solves"]["50000"],row["solves"]["100000"])
                    save_json(path,row)
            low,high=(row["solves"][str(n)] for n in row["ref_levels"])
            result=dict(valid=row["decision"]["passed"],low=low,high=high,levels=row["ref_levels"],change=row["decision"])
        except NumericalFailure as exc:
            result=dict(valid=False,reason=str(exc))
        save_json(dest,dict(config=cfg,**result))


def feasibility(pair):
    for r in pair:
        if r["valid"] and min(r["low"]["peak"],r["high"]["peak"])>CAP:
            return "violated"
    if all(r["valid"] and max(r["low"]["peak"],r["high"]["peak"])<=CAP for r in pair):
        return "feasible"
    return "uncertain"


def time_to_accuracy(rows,refs,setup):
    if not all(r["valid"] for r in refs):
        return dict(status="uncertain_reference")
    elapsed=0.
    levels=[]
    for b in BUDGETS:
        row=rows[str(b)]
        elapsed+=row["seconds"]
        info=dict(budget=b,elapsed_seconds=elapsed,valid=row["valid"])
        if row["valid"]:
            fine=[errors(row["loads"][str(d)]["final"],refs[d]["high"]) for d in (0,1)]
            coarse=[errors(row["loads"][str(d)]["final"],refs[d]["low"]) for d in (0,1)]
            reached=all(e[k]<=lim for e in fine for k,lim in TOLERANCE.items())
            info.update(fine_errors=fine,coarse_errors=coarse,
                        coarse_target_reached=all(e[k]<=lim for e in coarse for k,lim in TOLERANCE.items()))
            info["fine_target_reached"]=reached
            if reached and info["coarse_target_reached"]:
                return dict(status="reached",budget=b,warm_seconds=elapsed,
                            with_setup_seconds=elapsed+setup,levels=levels+[info])
        else:
            info["reason"]=row["failure"]
        levels.append(info)
    ambiguous=any(a.get("fine_target_reached")!=a.get("coarse_target_reached") for a in levels if a["valid"])
    return dict(status="reference_sensitive" if ambiguous else "budget_ceiling",warm_seconds=elapsed,levels=levels)


def preparation(study):
    run=study/"runs"
    selected=read_json(run/"holdout_f1/freeze.json")["round"]
    train=read_json(run/"holdout_f1/models/improved_0/training.json")["config"]["training"]
    primary_ids=(1101,1102,1103,1104,2000,2001,2002,2003)
    primary={f"{s}_{d}" for s in primary_ids for d in (0,1)}
    both_rounds=primary|{f"{s}_{d}" for s in (3000,3001) for d in (0,1)}
    required=set(train)
    if required!=(both_rounds if selected=="transfer_s2" else primary):
        raise ValueError("Incomplete frozen training set")
    rows=[read_json(run/"nonlinear_transfer"/k/"data.json") for k in sorted(both_rounds)]
    out={key:sum(r[key] for r in rows) for key in ("source_reference_seconds","source_amr_seconds","candidate_seconds")}
    updates=[read_json(run/"transfer_updates"/k/"update.json") for k in sorted(primary)]
    folds=[read_json(run/"transfer_updates/folds"/str(s)/"training.json") for s in primary_ids]
    if any(len(u["steps"])!=3 for u in updates) or any(len(f["predictions"])!=2 for f in folds):
        raise ValueError("Missing held-out prediction or adaptive attempt")
    out["adaptive_attempts"]=sum(s["mesh_and_solve_seconds"] for r in updates for s in r["steps"])
    out["held_out_training_and_prediction"]=sum(r["training_seconds"]+sum(p["seconds"] for p in r["predictions"].values()) for r in folds)
    # Both registered rounds were evaluated when choosing the deployment checkpoint.
    trials=[read_json(run/rd/f"{t}_{s}"/"training.json") for rd in ("transfer_s1","transfer_s2")
            for t in ("improved","amr") for s in range(3)]
    out["development_training_and_prediction"]=sum(r["training_seconds"]+sum(p["seconds"] for p in r["predictions"].values()) for r in trials)
    dev_ids=[f"{s}_{d}" for s in (100100,100101) for d in (0,1)]
    dev=[read_json(run/"nonlinear_transfer"/k/"data.json") for k in dev_ids]
    out["development_reference_amr"]=sum(r["source_reference_seconds"]+r["source_amr_seconds"] for r in dev)
    scored=[read_json(run/rd/"fem"/k/"result.json") for rd in ("transfer_s1","transfer_s2") for k in dev_ids]
    out["development_candidate_solves"]=sum(v["mesh_and_solve_seconds"] for r in scored for n,v in r["solves"].items() if n not in ("amr0","amr3","amr10"))
    return dict(selected=selected,measured_task_seconds=out,serial_sum_seconds=sum(out.values()),
                scope="Actual recorded solver, prediction and training task durations for both development rounds; sum across workers. Excludes historical method research, held-out study, AMBER, idle time and uninstrumented setup.")


def verified_trial(out,idx,method,gate):
    folder=out/"timed"/str(idx)/method
    trial=read_json(folder/"result.json")
    cfg=trial["config"]
    if (any(cfg[k]!=v for k,v in gate.items()) or cfg["series"]!=idx or cfg["method"]!=method
            or cfg["deadlines"]!=list(TIMES) or cfg["cap"]!=CAP):
        raise ValueError("Changed design trial identity")
    path=folder/trial["trace"]
    if digest(path)!=trial["trace_hash"]:
        raise ValueError("Changed or mixed trial trace")
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    candidates=series(idx)
    if len(rows)>len(candidates) or not all(r["seed"]==c.seed and r["mass"]==c.mass for r,c in zip(rows,candidates)):
        raise ValueError("Changed design candidate order")
    if recommendations(rows)!=trial["choices"]:
        raise ValueError("Recommendation does not match finished feasible rows")
    return trial


def decision_summary(decisions):
    by_deadline={}
    for seconds in map(str,TIMES):
        counts={}
        for method in METHODS:
            counter=Counter(decisions[f"{i}_{method}"][seconds]["status"] for i in range(3))
            counts[method]={k:counter[k] for k in ("feasible","violated","uncertain","no_recommendation")}
        paired={}
        for baseline in ("geometry","amr10"):
            diffs=[]
            for idx in range(3):
                a=decisions[f"{idx}_learned"][seconds]
                b=decisions[f"{idx}_{baseline}"][seconds]
                if a["status"]==b["status"]=="feasible":
                    diffs.append(dict(series=idx,baseline_minus_learned_mass=b["mass"]-a["mass"]))
            paired[baseline]=dict(trials=3,matched=len(diffs),differences=diffs)
        by_deadline[seconds]=dict(status_counts=counts,paired_feasible_mass=paired)
    return by_deadline


def report(study,out,gate):
    all_refs={}
    def pair(seed):
        if seed not in all_refs:
            all_refs[seed]=[read_json(out/"refs"/f"{seed}_{d}"/"certification.json") for d in (0,1)]
        return all_refs[seed]
    decisions={}
    matched={}
    for idx in range(3):
        for method in METHODS:
            trial=verified_trial(out,idx,method,gate)
            key=f"{idx}_{method}"
            decisions[key]={}
            for deadline,choice in trial["choices"].items():
                seed=choice["seed"]
                status=feasibility(pair(seed)) if seed is not None else "no_recommendation"
                decisions[key][deadline]=dict(choice,status=status)
            times=read_json(out/"accuracy"/str(idx)/method/"timings.json")
            if (times["config"]!=accuracy_config(gate,idx,method) or set(times["runs"])!=set(times["config"]["problems"])
                    or any(set(v)!=set(map(str,BUDGETS)) for v in times["runs"].values())):
                raise ValueError("Mismatched accuracy timing")
            matched[key]={k:time_to_accuracy(v,pair(int(k)),times["setup_seconds"]) for k,v in times["runs"].items()}
    cost=preparation(study)
    recovery={}
    for baseline in ("geometry","amr10"):
        diffs=[]
        for idx in range(3):
            learned=matched[f"{idx}_learned"]
            other=matched[f"{idx}_{baseline}"]
            diffs.extend(other[k]["warm_seconds"]-v["warm_seconds"] for k,v in learned.items()
                         if v["status"]==other[k]["status"]=="reached")
        saving=float(np.mean(diffs)) if diffs else None
        recovery[baseline]=dict(n_requested=6,n_matched=len(diffs),paired_warm_savings_seconds=diffs,
                mean_saving=saving,payback=math.ceil(cost["serial_sum_seconds"]/saving)
                if len(diffs)==6 and saving>0 else None)
    return dict(decisions=decisions,decision_summary=decision_summary(decisions),matched_accuracy=matched,preparation=cost,recovery=recovery)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("runs/design_d1"))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    gate=final_gate(args.study)
    parts={}
    for idx in range(3):
        candidates=series(idx)
        wanted={part.seed for part in candidates[:2]}
        for method in METHODS:
            row=verified_trial(args.out,idx,method,gate)
            wanted.update(choice["seed"] for choice in row["choices"].values() if choice["seed"] is not None)
        parts.update({part.seed:part for part in candidates if part.seed in wanted})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(certify,part,d,args.out,gate):(part.seed,d) for part in parts.values() for d in (0,1)}
        for f in as_completed(jobs):
            f.result()
            print("certified",jobs[f],flush=True)
    save_json(args.out/"results.json",report(args.study,args.out,gate))

