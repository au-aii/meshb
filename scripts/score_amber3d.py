"""Score the actual AMBER tetrahedra in meshb's nonlinear solver, never its training environment."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import portable_source, PACKAGE_ROOT
from scripts.nonlinear_study3d import AMPLITUDE, BUDGET, errors, linear_geometry, solve_hyperelastic, summarize, save_json
from scripts.linear_data3d import digest, exclusive_output
from scripts.summarize_headroom3d import reference_matches
from meshb3d.geometry import Problem3D
import numpy as np


def score(case, seed, data, inputs, models):
    target=data/case
    folder=models/f"seed{seed}"
    query=inputs/"query"/case/"input.json"
    predicted=folder/(case+".json")
    training=folder/"training.json"
    basefile=target/"data.json"
    reference=target/"reference.json"
    outer=target.parent.parent/"status"/case/"case.json"
    if outer.exists() and not json.loads(outer.read_text())["valid"] and not basefile.exists():
        return dict(valid=False,reason="Unavailable target reference",status_hash=digest(outer))
    cfg=dict(case=case,seed=seed,physics=portable_source(PACKAGE_ROOT),scorer=digest(Path(__file__)),
             training=digest(training),prediction=digest(predicted),query=digest(query),case_data=digest(basefile))
    meta=json.loads(training.read_text())
    q=json.loads(query.read_text())
    rec=json.loads(predicted.read_text())
    base=json.loads(basefile.read_text())
    prob=Problem3D.from_dict(base["config"]["problem"])
    if (q["config"]["role"]!="query" or q["config"]["problem"]!=base["config"]["problem"]
            or meta["settings"]["seed"]!=seed or meta["model_hash"]!=rec["model_hash"]
            or digest(folder/"model.pt")!=rec["model_hash"] or cfg["query"]!=rec["input_hash"]
            or any(k.split("_")[0]==str(prob.seed) for k in meta["settings"]["training"])
            or not reference_matches(reference,base["reference_hash"])):
        raise ValueError("AMBER prediction, reference or geometry mismatch")
    with exclusive_output(folder/"fem"/case):
        output=folder/"fem"/case/"result.json"
        if output.exists():
            saved=json.loads(output.read_text())
            if saved["config"]!=cfg:
                raise ValueError("Evidence changed")
            return saved
        state=dict(config=cfg,valid=False,inference_and_meshing_seconds=rec["seconds"],
                   initial_mesh_and_export_seconds=q.get("geometry_export_seconds"))
        if not rec["valid"] or not base["valid"]:
            state["reason"]=rec.get("failure","Reference failed")
        else:
            meshfile=folder/(case+".npz")
            if digest(meshfile)!=rec["mesh_hash"]:
                raise ValueError("Mesh fingerprint changed")
            with np.load(meshfile,allow_pickle=False) as datafile:
                p,t=datafile["points"],datafile["cells"]
            if not (p.ndim==2 and p.shape[1]==3 and t.ndim==2 and t.shape[1]==4
                    and abs(len(t)-BUDGET)<=.05*BUDGET and len(t)==rec["elements"][-1][-1]
                    and np.isfinite(p).all() and t.min()>=0 and t.max()<len(p)):
                raise ValueError("Invalid AMBER mesh")
            ref=json.loads(reference.read_text())
            lo,hi=(ref["solves"][str(n)] for n in ref["ref_levels"])
            try:
                np.random.seed(0)
                start=time.perf_counter()
                sol=solve_hyperelastic(prob,linear_geometry(p,t),AMPLITUDE)
                row=summarize(sol,time.perf_counter()-start)
                state.update(valid=True,solve=row,errors=errors(row,hi),coarse_errors=errors(row,lo))
            except (ArithmeticError,ValueError,RuntimeError) as exc:
                state["reason"]=str(exc)
        save_json(output,state)
    return state


def verify_final(inputs, models, data, freeze_path, cases, seeds):
    from scripts.holdout3d import GROUPS
    from scripts.transfer_evaluate3d import verify_paired_training
    freeze=json.loads(freeze_path.read_text())
    root=freeze_path.parent
    queries_file=root/"queries.json"
    queries=json.loads(queries_file.read_text())
    if (digest(queries_file)!=freeze["queries_hash"] or set(cases)!=set(queries) or sorted(seeds)!=[0,1,2]
            or len(cases)!=sum(2*len(band) for band in GROUPS.values()) or data.resolve()!=(root/"data").resolve()):
        raise ValueError("Incomplete or mismatched final benchmark")
    expected={k:h for k,h in verify_paired_training(root/"models")["training"].items() if h is not None}
    train_inputs={}
    for key,label in expected.items():
        file=inputs/"train"/key/"input.json"
        row=json.loads(file.read_text())
        if row["config"]["label"]!=label or row["config"]["role"]!="training":
            raise ValueError("AMBER teacher bank differs from the frozen model")
        train_inputs[key]=digest(file)
    for key,raw in queries.items():
        row=json.loads((inputs/"query"/key/"input.json").read_text())
        if row["config"]["problem"]!=raw or row["geometry_export_seconds"]<=0:
            raise ValueError("Blind geometry or timing mismatch")
    shared=None
    for s in seeds:
        report=json.loads((models/f"seed{s}"/"training.json").read_text())
        cfg=report["settings"]
        if (cfg["seed"]!=s or cfg["epochs"]!=24 or cfg["steps"]!=32 or report["optimizer_steps"]!=768
                or report["online_examples"]<1 or cfg["training"]!=train_inputs
                or cfg["commit"]!="92ec0e40a94a10632b77b2c4718daec0828ed3d1"):
            raise ValueError("AMBER training protocol differs from the registered comparison")
        settings={k:v for k,v in cfg.items() if k!="seed"}
        if shared is not None and shared!=settings:
            raise ValueError("AMBER configuration differs by seed")
        shared=settings


def paired_comparison(root, rows):
    from scripts.holdout3d import GROUPS, interval
    groups={}
    for band,seeds in GROUPS.items():
        for direction in (0,1):
            paired=[]
            for seed in seeds:
                case=f"{seed}_{direction}"
                state=json.loads((root/"status"/case/"case.json").read_text())
                if not state["valid"] or not all(rows[f"{case}_s{s}"]["valid"] for s in range(3)):
                    continue
                reference=json.loads((root/"models"/"fem"/case/"result.json").read_text())["solves"]
                paired.append(float(np.mean([rows[f"{case}_s{s}"]["errors"]["peak"]-reference[f"improved_{s}"]["errors"]["peak"] for s in range(3)])))
            groups[f"{band}_{direction}"]=dict(n_requested=len(seeds),n_paired=len(paired),
                    amber_minus_proposed_peak=interval(paired) if paired else None)
    return groups


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("data","inputs","models"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,choices=range(3),default=(0,1,2))
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--freeze",type=Path,help="Required for a final study result; otherwise this is a development run")
    args=p.parse_args()
    cases=sorted(path.parent.name for path in (args.inputs/"query").glob("*/input.json"))
    if not cases:
        p.error("No exported queries")
    if args.freeze:
        verify_final(args.inputs,args.models,args.data,args.freeze,cases,args.seeds)
    rows={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(score,case,s,args.data,args.inputs,args.models):(case,s) for case in cases for s in args.seeds}
        for f in as_completed(jobs):
            case,s=jobs[f]
            row=f.result()
            rows[f"{case}_s{s}"]=row
            print(case,s,row.get("errors",row.get("reason")),flush=True)
    result=dict(stage="final" if args.freeze else "development",cases=rows,failures=sum(not i["valid"] for i in rows.values()))
    if args.freeze:
        result["paired_by_shape_and_load"]=paired_comparison(args.freeze.parent,rows)
        result["freeze_hash"]=digest(args.freeze)
    save_json(args.models/"results.json",result)

