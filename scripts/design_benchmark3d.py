"""D1 design decisions on a wall-clock budget; high-order certification is a separate process."""
import argparse
from dataclasses import dataclass
import json
import math
import subprocess
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import portable_source,PACKAGE_ROOT
from scripts.holdout3d import physics,NumericalFailure
from scripts.linear_data3d import digest,exclusive_output
from scripts.nonlinear_study3d import ANGLES,BUDGET,measure,summarize,save_json
from scripts.summarize_headroom3d import reference_matches
from meshb.geometry import Problem,Circle
from meshb3d.geometry import Problem3D,T,H,W,near_features3d
from meshb3d.sizing import heuristic_field3d,uniform_field3d,field_from_elements3d
import numpy as np
from scipy.stats import qmc

METHODS=("geometry","amr10","learned")
TIMES=(60,180,600)
CAP=.154
BUDGETS=(5000,10000,20000)


@dataclass(frozen=True)
class Candidate:
    seed: int
    holes: tuple

    def at(self,direction):
        a,b=np.deg2rad(ANGLES[direction])
        return Problem3D(Problem(holes=[Circle(*c) for c in self.holes],load_angle=float(a),seed=self.seed),
                         tilt=float(b),seed=self.seed)

    @property
    def mass(self):
        return T*(W*H-math.pi*sum(r*r for _,_,r in self.holes))


def series(index):
    if index not in range(3):
        raise ValueError("Invalid design series")
    unit=qmc.Sobol(d=6,scramble=True,seed=210+index).random_base2(9)
    lower=[.62,.30,.09,1.27,.59,.09]
    upper=[.82,.40,.145,1.47,.69,.145]
    scaled=qmc.scale(unit,lower,upper)
    return [Candidate(700000+1000*index+i,(tuple(p[:3]),tuple(p[3:]))) for i,p in enumerate(scaled)]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def final_gate(study):
    folder=study/"runs/holdout_f1"
    report=read_json(folder/"results.json")
    if (not report["passed"] or len(report["cohorts"])!=4
            or not all(g["passed"] and g["valid"]==g["n_shapes"]==12 for g in report["cohorts"].values())):
        raise ValueError("Final four-group accuracy gate did not pass")
    freeze=read_json(folder/"freeze.json")
    if (not reference_matches(study/"scripts/holdout3d.py",freeze["study"])
            or portable_source(study)!=portable_source(PACKAGE_ROOT)):
        raise ValueError("Design/evaluation physics or frozen protocol changed")
    return dict(freeze=digest(folder/"freeze.json"),result=digest(folder/"results.json"),
                physics=portable_source(PACKAGE_ROOT),source=digest(Path(__file__)))


def predictor(study):
    import torch
    from scripts.transfer_model3d import ConditionalMeshModel,load_cases,predict
    folder=study/"runs/holdout_f1"
    freeze=read_json(folder/"freeze.json")
    trained=folder/"models/improved_0"
    weights=trained/"model.pt"
    meta=read_json(trained/"training.json")
    if digest(weights)!=freeze["models"]["improved_0"] or digest(trained/"training.json")!=freeze["predictions"]["improved_0"]:
        raise ValueError("Design model differs from final test")
    ids=sorted({int(k.split("_")[0]) for k in meta["config"]["training"]})
    updates=study/"runs/transfer_updates" if freeze["round"]=="transfer_s2" else None
    bank=load_cases(study/"runs/nonlinear_transfer",ids,True,updates)
    if (not reference_matches(Path(__file__).with_name("transfer_model3d.py"),meta["config"]["model"])
            or {k:v["prob"].to_json() for k,v in bank.items()}!=meta["config"]["training_problems"]
            or {k:v.get("label_hash") for k,v in bank.items()}!=meta["config"]["training"]):
        raise ValueError("Design model template bank changed")
    device=torch.device(meta["config"]["device"])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    model=ConditionalMeshModel().to(device)
    model.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
    model.eval()
    return lambda prob:predict(model,bank,dict(seed=prob.seed,prob=prob),"improved",device)


def solve_method(prob,method,budget,predict_field):
    start=time.perf_counter()
    np.random.seed(0)
    if method=="learned":
        rel=predict_field(prob)
    elif method=="geometry":
        rel=heuristic_field3d(prob)
    elif method=="amr10":
        rel=uniform_field3d(prob)
    else:
        raise ValueError("Unknown comparison")
    field_seconds=time.perf_counter()-start
    rows=[]
    for step in range(7 if method=="amr10" else 1):
        lap=time.perf_counter()
        sol=physics(measure,prob,rel,budget)
        row=physics(summarize,sol,time.perf_counter()-lap)
        if abs(row["elements"]-budget)>.05*budget:
            raise NumericalFailure("Element budget missed")
        rows.append(row)
        if method=="amr10" and step<6:
            prev=np.log(6*math.sqrt(2)*sol.vol)/3
            cen=sol.p[sol.t].mean(axis=1)
            next_size=prev-.4*np.log(sol.eta+1e-30)-.2*np.log1p(10*near_features3d(prob,*cen.T))
            rel=field_from_elements3d(prob,sol.p,sol.t,next_size)
    return dict(final=rows[-1],steps=rows,field_seconds=field_seconds,seconds=time.perf_counter()-start)


def two_loads(part,method,budget,predict_field):
    start=time.perf_counter()
    loads={}
    for d in (0,1):
        try:
            loads[str(d)]=solve_method(part.at(d),method,budget,predict_field)
        except NumericalFailure as exc:
            return dict(seed=part.seed,mass=part.mass,loads=loads,valid=False,failed_load=d,
                        failure=str(exc),seconds=time.perf_counter()-start)
    peak=max(s["final"]["peak"] for s in loads.values())
    return dict(seed=part.seed,mass=part.mass,loads=loads,valid=True,estimated_peak=peak,
                seconds=time.perf_counter()-start)


def recommendations(rows):
    choices={}
    for deadline in TIMES:
        eligible=[r for r in rows if r["finished_seconds"]<=deadline and r["valid"] and r["estimated_peak"]<=CAP]
        best=min(eligible,key=lambda r:(r["mass"],r["seed"])) if eligible else None
        choices[str(deadline)]=dict(n_evaluated=sum(r["finished_seconds"]<=deadline for r in rows),
                seed=best["seed"] if best else None,mass=best["mass"] if best else None)
    return choices


def timed_series(study,out,gate,idx,method,begin):
    directory=out/"timed"/str(idx)/method
    candidates=series(idx)
    cfg=dict(**gate,series=idx,method=method,deadlines=TIMES,cap=CAP)
    with exclusive_output(directory):
        dest=directory/"result.json"
        if dest.exists():
            old=read_json(dest)
            if old["config"]!=json.loads(json.dumps(cfg)) or digest(directory/old["trace"])!=old["trace_hash"]:
                raise ValueError("Changed completed timing trial")
            return
        trace=directory/f"attempt{len(list(directory.glob('attempt*.jsonl'))):03d}.jsonl"
        summaries=[]
        with trace.open("x",encoding="utf-8") as log:
            predict_field=predictor(study) if method=="learned" else None
            setup_seconds=time.perf_counter()-begin
            for part in candidates:
                rec=two_loads(part,method,BUDGET,predict_field)
                rec["finished_seconds"]=time.perf_counter()-begin
                log.write(json.dumps(rec,allow_nan=False)+"\n")
                log.flush()
                summaries.append({k:v for k,v in rec.items() if k!="loads"})
                if rec["finished_seconds"]>=TIMES[-1]:
                    break
        save_json(dest,dict(config=cfg,trace=trace.name,trace_hash=digest(trace),setup_seconds=setup_seconds,
                actual_seconds=time.perf_counter()-begin,choices=recommendations(summaries)))
        print("completed",idx,method,len(summaries),flush=True)


def accuracy_config(gate,idx,method):
    return dict(gate=gate,series=idx,method=method,budgets=list(BUDGETS),
                problems={str(part.seed):[part.at(d).to_json() for d in (0,1)] for part in series(idx)[:2]})


def accuracy_series(study,out,gate,idx,method,start):
    directory=out/"accuracy"/str(idx)/method
    with exclusive_output(directory):
        path=directory/"timings.json"
        config=accuracy_config(gate,idx,method)
        if path.exists():
            old=read_json(path)
            if old["config"]!=config:
                raise ValueError("Changed accuracy run")
            return
        predict_field=predictor(study) if method=="learned" else None
        setup=time.perf_counter()-start
        rows={}
        for part in series(idx)[:2]:
            rows[str(part.seed)]={str(b):two_loads(part,method,b,predict_field) for b in BUDGETS}
        save_json(path,dict(config=config,setup_seconds=setup,runs=rows))
        print("accuracy timings",idx,method,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True,help="Checkout holding completed original F1")
    parser.add_argument("--out",type=Path,default=Path("runs/design_d1"))
    parser.add_argument("--worker",choices=("timed","accuracy"),help=argparse.SUPPRESS)
    parser.add_argument("--series",type=int,choices=range(3),help=argparse.SUPPRESS)
    parser.add_argument("--method",choices=METHODS,help=argparse.SUPPRESS)
    parser.add_argument("--started",type=float,help=argparse.SUPPRESS)
    args=parser.parse_args()
    gate=final_gate(args.study)
    if args.worker:
        fn=timed_series if args.worker=="timed" else accuracy_series
        fn(args.study,args.out,gate,args.series,args.method,args.started)
        raise SystemExit(0)
    with exclusive_output(args.out/"single_timing_process"):
        for stage in ("timed","accuracy"):
            for idx in range(3):
                for method in METHODS[idx:]+METHODS[:idx]:
                    cmd=[sys.executable,str(Path(__file__).resolve()),"--study",str(args.study.resolve()),
                         "--out",str(args.out.resolve()),"--worker",stage,"--series",str(idx),"--method",method]
                    subprocess.run([*cmd,"--started",str(time.perf_counter())],check=True)

