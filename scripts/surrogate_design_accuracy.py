"""Extend S1 to D1's three registered element budgets and measure time to accuracy."""
import argparse
import itertools
import math
from pathlib import Path
from time import perf_counter

from surrogate_design_panel import OUT,ROOT,parts,problem,read
from scripts.certify_design3d import TOLERANCE
from scripts.design_benchmark3d import BUDGETS,predictor,solve_method
from scripts.holdout3d import NumericalFailure
from scripts.linear_data3d import digest,exclusive_output
from scripts.nonlinear_study3d import errors,save_json


def run(out):
    dest=out/"accuracy_trials.json"
    config=dict(protocol=digest(OUT/"budget_protocol.md"),source=digest(Path(__file__)),
                first_stage=digest(out/"operation.json"))
    with exclusive_output(out/"accuracy-lock"):
        study=read(dest) if dest.exists() else dict(config=config,candidates={})
        if study["config"]!=config:
            raise ValueError("Budget comparison inputs changed")
        model=predictor(ROOT)
        for i,part in enumerate(parts()):
            row=study["candidates"].setdefault(str(part.seed),{})
            for budget in BUDGETS[1:]:
                level=row.setdefault(str(budget),{})
                methods=("learned","geometry","amr10")
                offset=i%3
                for name in methods[offset:]+methods[:offset]:
                    if name in level:
                        continue
                    start=perf_counter()
                    try:
                        sol=solve_method(problem(part),name,budget,model)
                        receipt=dict(valid=True,final=sol["final"],steps=sol["steps"],
                                     field_seconds=sol["field_seconds"])
                    except NumericalFailure as exc:
                        receipt=dict(valid=False,reason=str(exc))
                    receipt["seconds"]=perf_counter()-start
                    level[name]=receipt
                    save_json(dest,study)
                    print(part.seed,budget,name,round(receipt["seconds"],2),flush=True)


def score(out):
    trials=read(out/"accuracy_trials.json")
    baseline=read(out/"operation.json")
    if trials["config"]["first_stage"]!=digest(out/"operation.json"):
        raise ValueError("Primary measurements changed")
    primary=read(out/"results.json")
    methods=("ridge","geometry","amr10","learned")
    answers={name:[] for name in methods}
    for row in baseline["rows"]:
        key=str(row["seed"])
        ref=read(out/"refs"/key/"reference.json")
        if not ref["complete"] or ref["config"]["problem"]!=row["problem"]:
            raise ValueError("Invalid reference inventory")
        for name in methods:
            records=[(0 if name=="ridge" else BUDGETS[0],row[name])]
            if name!="ridge":
                records.extend((b,trials["candidates"][key][str(b)][name]) for b in BUDGETS[1:])
            spent=0.
            audited=[]
            passed=None
            for budget,trial in records:
                spent+=trial["seconds"]
                info=dict(budget=budget,cumulative_s=spent,valid=trial["valid"])
                if trial["valid"] and ref["valid"]:
                    all_errors=[errors(trial["final"],ref["solves"][str(stage)]) for stage in ref["ref_levels"]]
                    good=all(e[m]<=maximum for e in all_errors for m,maximum in TOLERANCE.items())
                    info.update(errors=all_errors,passes=good)
                    if good and passed is None:
                        passed=dict(budget=budget,cumulative_s=spent)
                audited.append(info)
            state=("reference_uncertain" if not ref["valid"] else "reached" if passed else "ceiling")
            answers[name].append(dict(seed=row["seed"],status=state,first=passed,trials=audited))
    totals={m:sum(x["first"]["cumulative_s"] for x in rows)
            for m,rows in answers.items() if all(x["status"]=="reached" for x in rows)}
    prep=primary["preparation_task_s"]
    comparisons=[]
    for x,y in itertools.combinations(totals,2):
        a,b=sorted((x,y),key=lambda n:prep[n],reverse=True)
        delta=prep[a]-prep[b]
        saving=totals[b]-totals[a]
        comparisons.append(dict(higher_prep=a,lower_prep=b,extra_prep=delta,warm_panel_saving=saving,
                                break_even_panels=math.ceil(delta/saving) if delta>0 and saving>0 else None))
    return dict(first_accurate=answers,complete_panel_seconds=totals,comparisons=comparisons,
                eligible_at_prep_ceiling={m:[n for n,c in prep.items() if c<=prep[m]] for m in ("ridge","learned")})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("run","score","check"))
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    if args.action=="run":
        run(args.out)
    elif args.action=="score":
        save_json(args.out/"accuracy_results.json",score(args.out))
    elif read(args.out/"accuracy_results.json")!=score(args.out):
        raise ValueError("Time to joint accuracy changed")
    else:
        print("All cumulative time-to-accuracy comparisons verified.")
