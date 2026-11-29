"""Paired nonlinear FEM scoring and development decisions for frozen student predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import ROOT, VALID
from scripts.nonlinear_study3d import BUDGET, errors, measure, save_json, summarize
from scripts.linear_data3d import digest, exclusive_output
from scripts.summarize_headroom3d import reference_matches
from meshb3d.geometry import Problem3D
from meshb3d.sizing import GX, uniform_field3d, heuristic_field3d
import numpy as np

TEACHERS=("amr","improved")
METRICS=("peak","energy","tip")


def verify_paired_training(model_dir):
    common=None
    for teacher in TEACHERS:
        for seed in range(3):
            cfg=json.loads((model_dir/f"{teacher}_{seed}"/"training.json").read_text())["config"]
            if cfg["teacher"]!=teacher or cfg["seed"]!=seed:
                raise ValueError("Model is in the wrong comparison arm")
            shared={k:v for k,v in cfg.items() if k not in ("teacher","seed")}
            if common is None:
                common=shared
            elif shared!=common:
                raise ValueError("Unpaired training data, architecture or training settings")
    return common


def score_one(data,model_dir,key):
    f=data/key
    baseline_json=f/"data.json"
    r=json.loads(baseline_json.read_text())
    prob=Problem3D.from_dict(r["config"]["problem"])
    if not r.get("complete") or key!=f"{prob.seed}_{r['config']['direction']}":
        raise ValueError("Unexpected target or incomplete reference")
    out=model_dir/"fem"/key
    with exclusive_output(out):
        dest=out/"result.json"
        cfg=dict(data=digest(baseline_json),source=digest(Path(__file__)),problem=json.loads(prob.to_json()))
        state=json.loads(dest.read_text()) if dest.exists() else dict(config=cfg,solves={},failures={})
        if state["config"]!=cfg:
            raise ValueError("Changed target or evaluation")
        if not r["valid"]:
            state.update(valid=False,reason="Reference failed its registration criteria")
            save_json(dest,state)
            return
        ref_path=f/"reference.json"
        if not reference_matches(ref_path,r["reference_hash"]):
            raise ValueError("Reference fingerprint mismatch")
        ref=json.loads(ref_path.read_text())
        low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
        sols=state["solves"]
        for name,value in r["baseline"].items():
            sols[name]=dict(value,errors=errors(value,high),coarse_errors=errors(value,low))
        variants=["uniform","geometry"]+[f"{t}_{s}" for t in TEACHERS for s in range(3)]
        for name in variants:
            fingerprint=None
            infer=0.
            if name=="uniform":
                field=uniform_field3d(prob)
            elif name=="geometry":
                field=heuristic_field3d(prob)
            else:
                teacher,seed=name.split("_")
                path=model_dir/name/(key+".npy")
                m=json.loads((path.parent/"training.json").read_text())
                prediction=m["predictions"][key]
                if (m["config"]["seed"]!=int(seed) or m["config"]["teacher"]!=teacher
                        or prediction["problem"]!=prob.to_json() or digest(path)!=prediction["sha256"]
                        or any(k.split("_")[0]==str(prob.seed) for k in m["config"]["training"])):
                    raise ValueError("Prediction/input provenance mismatch")
                field=np.load(path,allow_pickle=False)
                fingerprint=prediction["sha256"]
                infer=prediction["seconds"]
            if name in sols:
                if sols[name].get("field_hash")!=fingerprint:
                    raise ValueError("Scored field changed")
                continue
            if name in state["failures"]:
                continue
            try:
                if field.shape!=GX.shape or not np.isfinite(field).all():
                    raise ValueError("Invalid field")
                np.random.seed(0)
                begin=time.perf_counter()
                sol=measure(prob,field)
                row=summarize(sol,time.perf_counter()-begin)
                if abs(row["elements"]-BUDGET)>.05*BUDGET:
                    raise ValueError("Outside element budget")
                sols[name]=dict(row,field_hash=fingerprint,inference_seconds=infer,
                                errors=errors(row,high),coarse_errors=errors(row,low))
            except Exception as exc:
                state["failures"][name]=f"{type(exc).__name__}: {exc}"
            save_json(dest,state)
        state.update(valid=not state["failures"],threshold=max(.02,2*ref["decision"]["peak"]),
                     reference_levels=ref["ref_levels"],reference_change=ref["decision"])
        save_json(dest,state)


def mean_dict(rows):
    return {k:float(np.mean([v[k] for v in rows])) for k in rows[0]}


def summarize_cohort(data,model_dir,seeds):
    cases={}
    by_shape={}
    for seed in seeds:
        cases_for_shape=[]
        for d in (0,1):
            k=f"{seed}_{d}"
            state=json.loads((model_dir/"fem"/k/"result.json").read_text())
            source=data/k/"data.json"
            if not reference_matches(source,state["config"]["data"]) or state["config"]["problem"]["seed"]!=seed:
                raise ValueError("Evidence mismatch: "+k)
            if not state["valid"]:
                cases[k]=dict(valid=False,reason=state.get("reason",state.get("failures")))
                continue
            sols=state["solves"]
            for v in sols.values():
                if abs(v["elements"]-BUDGET)>.05*BUDGET:
                    raise ValueError("Budget mismatch")
            strong=min(("amr3","amr10"),key=lambda n:sols[n]["errors"]["peak"])
            coarse=min(sols[n]["coarse_errors"]["peak"] for n in ("amr3","amr10"))
            stats={}
            for s in range(3):
                new=sols[f"improved_{s}"]["errors"]
                initial=sols[f"amr_{s}"]["errors"]
                stats[str(s)]=dict(gain=sols[strong]["errors"]["peak"]-new["peak"],
                     label_gain=initial["peak"]-new["peak"],tip_penalty=new["tip"]-sols[strong]["errors"]["tip"],
                     energy_penalty=new["energy"]-sols[strong]["errors"]["energy"],
                     coarse_gain=coarse-sols[f"improved_{s}"]["coarse_errors"]["peak"],threshold=state["threshold"])
            entry=cases[k]=dict(valid=True,strong=strong,by_seed=stats,
                                 errors={name:v["errors"] for name,v in sols.items()})
            cases_for_shape.append(entry)
        if len(cases_for_shape)==2:
            by_shape[str(seed)]={str(s):mean_dict([c["by_seed"][str(s)] for c in cases_for_shape]) for s in range(3)}
    per_seed={str(s):mean_dict([v[str(s)] for v in by_shape.values()]) for s in range(3)} if by_shape else {}
    all_means=mean_dict(list(per_seed.values())) if per_seed else {}
    valid=len(by_shape)==len(seeds)
    passed=(valid and all(v["gain"]>0 for v in per_seed.values()) and all_means["gain"]>all_means["threshold"]
            and all_means["tip_penalty"]<=.01 and all_means["energy_penalty"]<=.01 and all_means["label_gain"]>0)
    return dict(stage="development transfer",n_shapes=len(seeds),n_valid_shapes=len(by_shape),
                passed=bool(passed),means=all_means,per_seed=per_seed,by_shape=by_shape,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    p.add_argument("--models",type=Path,default=Path("runs/transfer_s1"))
    p.add_argument("--seeds",type=int,nargs="+",default=VALID)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        p.error("Duplicate evaluation shape")
    verify_paired_training(args.models)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(score_one,args.data,args.models,f"{s}_{d}") for s in args.seeds for d in (0,1)]
        for f in as_completed(jobs):
            f.result()
    report=summarize_cohort(args.data,args.models,args.seeds)
    save_json(args.models/"results.json",report)
    print(json.dumps({k:report[k] for k in ("passed","n_valid_shapes","means")}),flush=True)
    raise SystemExit(0 if report["passed"] else 2)
