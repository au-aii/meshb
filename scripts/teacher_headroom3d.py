"""Score the preregistered #19 development study, retaining every failed case or candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from meshb3d.geometry import W
from scripts.linear_data3d import exclusive_output
from scripts.nonlinear_study3d import (AMPLITUDE, ANGLES, BUDGET, TRIALS, GX, GY, candidate_fields, errors,
                                      get_amr, measure, save_json, source_hash, specimen, summarize)


def all_candidates(prob, strong):
    yield from candidate_fields(prob,strong)
    distal=(GX/W)**2
    zones=[np.exp(-(np.maximum(0,np.hypot(GX-c.cx,GY-c.cy)-c.r)/(1.5*c.r))**2) for c in prob.cuts]
    yield "distal",strong-.6*distal
    yield "distal_holes",strong-.6*distal*np.maximum.reduce(zones)


def study_case(folder,seed,direction,phase):
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/"teacher.json"
    prob=specimen(seed,ANGLES[direction])
    source=Path(__file__).with_name("nonlinear_study3d.py")
    base_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    cfg=dict(physics=source_hash(),study_sha=base_hash,runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             seed=seed,direction=direction,problem=json.loads(prob.to_json()),budget=BUDGET,amplitude=AMPLITUDE)
    data=json.loads(file.read_text()) if file.exists() else dict(config=cfg,solves={},failures={})
    if data["config"]!=cfg:
        raise ValueError("Teacher source or case configuration changed")
    fields={}
    for w in (0,3,10):
        key=f"amr{w}"
        if key in data["failures"]:
            continue
        try:
            np.random.seed(0)
            fields[w]=get_amr(prob,w,data,file)
        except Exception as exc:
            data["failures"][key]=str(exc)
            save_json(file,data)
    if phase=="prepare":
        return
    ref_file=folder/"reference.json"
    ref=json.loads(ref_file.read_text())
    rc=ref["config"]
    if (rc["source"]!=cfg["physics"] or rc["files"][source.name]!=base_hash or rc["budget"]!=BUDGET or
        rc["amplitude"]!=AMPLITUDE or ref["problem"]!=cfg["problem"]):
        raise ValueError("Reference and teacher configuration differ")
    ref_hash=hashlib.sha256(ref_file.read_bytes()).hexdigest()
    if data.setdefault("reference_sha256",ref_hash)!=ref_hash:
        raise ValueError("Reference changed after scoring")
    if not ref.get("decision",{}).get("passed") or len(fields)!=3:
        data["decision"]=dict(passed=False,reason="Uncertified reference or incomplete baselines")
        save_json(file,data)
        return
    low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
    baseline=min((3,10),key=lambda w:errors(data["solves"][f"amr{w}"],high)["peak"])
    eb=errors(data["solves"][f"amr{baseline}"],high)
    for name,rel in all_candidates(prob,fields[baseline]):
        if name in data["solves"] or name in data["failures"]:
            continue
        try:
            np.random.seed(0)
            started=time.perf_counter()
            data["solves"][name]=summarize(measure(prob,rel),time.perf_counter()-started)
        except Exception as exc:
            data["failures"][name]=str(exc)
        save_json(file,data)
    scored={name:errors(v,high) for name,v in data["solves"].items()}
    allowed=[n for n in scored if not n.startswith("amr") and all(scored[n][k]-eb[k]<=.01 for k in ("energy","tip"))]
    best=min(allowed,key=lambda n:scored[n]["peak"]) if allowed else f"amr{baseline}"
    gain=eb["peak"]-scored[best]["peak"]
    coarse_gain=min(errors(data["solves"][f"amr{w}"],low)["peak"] for w in (3,10))-errors(data["solves"][best],low)["peak"]
    threshold=max(.02,2*ref["decision"]["peak"])
    data["decision"]=dict(strong=baseline,best=best,errors=scored,gain=gain,threshold=threshold,
                          coarse_reference_gain=coarse_gain,passed=gain>threshold and coarse_gain>0)
    save_json(file,data)
    print(f"{seed}_{direction}: {best}, gain={gain:.4f}, threshold={threshold:.4f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","score"])
    parser.add_argument("--out",type=Path,default=Path("runs/nonlinear_n2"))
    parser.add_argument("--seeds",type=int,nargs="+",default=TRIALS)
    parser.add_argument("--directions",type=int,nargs="+",choices=[0,1],default=[0,1])
    args=parser.parse_args()
    failures={}
    for s in args.seeds:
        for i in args.directions:
            folder=args.out/f"{s}_{i}"
            try:
                with exclusive_output(folder/"teacher_lock"):
                    study_case(folder,s,i,args.phase)
            except Exception as exc:
                failures[folder.name]=f"{type(exc).__name__}: {exc}"
                print(f"{folder.name}: {failures[folder.name]}",flush=True)
    if failures:
        print(json.dumps(failures),flush=True)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
