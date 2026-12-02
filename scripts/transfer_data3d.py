"""Frozen nonlinear FEM data for #7. A directory is independently resumable per shape/load."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable]="1"
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.bend_teacher3d import bend_fields, load_reference
from scripts.nonlinear_study3d import (ANGLES, BUDGET, AMPLITUDE, errors, get_amr, measure, references,
                                      save_json, source_hash, specimen, summarize)
from scripts.linear_data3d import digest, exclusive_output
from scripts.summarize_headroom3d import reference_matches
from meshb3d.geometry import Problem3D
import numpy as np

HIST = (1101,1102,1103,1104)
NEW_TRAIN = (2000,2001,2002,2003)
VALID = (100100,100101)
ROOT = Path("runs/nonlinear_transfer")
PHYSICS_FILES = ("scripts/nonlinear_study3d.py","scripts/reference_pilot3d.py",
                 "scripts/reference_quadratic3d.py","meshb/geometry.py","uv.lock")
PACKAGE_ROOT=Path(__file__).resolve().parents[1]


def portable_source(directory):
    paths=list(PHYSICS_FILES)+[p.relative_to(PACKAGE_ROOT).as_posix()
                               for p in sorted((PACKAGE_ROOT/"meshb3d").glob("*.py"))]
    h=hashlib.sha256()
    for name in paths:
        h.update(name.encode())
        h.update((directory/name).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()


def case_problem(seed,direction):
    rng=np.random.default_rng(np.random.SeedSequence([7,seed,direction]))
    angles=(rng.uniform(-18,18),(-1 if direction else 1)*rng.uniform(20,36))
    return specimen(seed,ANGLES[direction] if seed in HIST else angles)


def select_label(baseline, candidates, high):
    base=errors(baseline,high)
    best, best_peak = "baseline", base["peak"]
    for name,row in candidates.items():
        e=errors(row,high)
        if e["peak"]<best_peak and all(e[k]<=base[k]+.01 for k in ("energy","tip")):
            best,best_peak=name,e["peak"]
    return best


def historical(folder, source, seed, direction, problem, cfg):
    parent=source/"runs"/("nonlinear_n2" if seed<=1102 else "nonlinear_n3")/f"{seed}_{direction}"
    old=json.loads((parent/"teacher.json").read_text())
    if old["config"]["problem"]!=problem or old["config"]["seed"]!=seed or old["config"]["direction"]!=direction:
        raise ValueError("Historical case mismatch")
    ref, pair=load_reference(parent)
    if ref["problem"]!=problem or not reference_matches(parent/"reference.json",old["reference_sha256"]):
        raise ValueError("Historical reference mismatch")
    if portable_source(source)!=cfg["physics"]:
        raise ValueError("Historical evaluator source differs")
    for name, data in (("reference.json",ref),):
        save_json(folder/name,data)
    if not pair:
        return None, None
    baseline, fields={},{}
    for key in ("amr0","amr3","amr10"):
        row=old["solves"][key]
        file=parent/key/"field6.npy"
        if digest(file)!=row["field_hash"]:
            raise ValueError("Historical source field modified")
        baseline[key]=row
        fields[key]=np.load(file,allow_pickle=False)
    return baseline, fields


def generate(folder, prob, cfg):
    ref_file=folder/"reference.json"
    ref=json.loads(ref_file.read_text()) if ref_file.exists() else dict(config=cfg,problem=cfg["problem"],solves={})
    if ref["config"]!=cfg:
        raise ValueError("Reference configuration changed")
    np.random.seed(0)
    references(prob,ref,ref_file)
    if not ref["decision"]["passed"]:
        return None,None
    file=folder/"baselines.json"
    state=json.loads(file.read_text()) if file.exists() else dict(config=cfg,solves={})
    if state["config"]!=cfg:
        raise ValueError("AMR configuration changed")
    fields={}
    for w in (0,3,10):
        np.random.seed(0)
        fields[f"amr{w}"]=get_amr(prob,w,state,file)
    return state["solves"],fields


def run_case(root, source, seed, direction, override=None):
    folder=root/f"{seed}_{direction}"
    with exclusive_output(folder):
        return run_locked(folder,source,seed,direction,override)


def run_locked(folder, source, seed, direction, override):
    prob=Problem3D.from_dict(override) if override else case_problem(seed,direction)
    if prob.seed!=seed:
        raise ValueError("Seed/override mismatch")
    cfg=dict(seed=seed,direction=direction,problem=json.loads(prob.to_json()),budget=BUDGET,amplitude=AMPLITUDE,
             physics=portable_source(PACKAGE_ROOT),runtime_source=source_hash(),protocol=digest(Path(__file__)),
             teacher_source=digest(Path(__file__).with_name("bend_teacher3d.py")))
    manifest=folder/"data.json"
    state=json.loads(manifest.read_text()) if manifest.exists() else dict(config=cfg,candidates={})
    if state["config"]!=cfg:
        raise ValueError("Data configuration changed")
    if state.get("complete"):
        if state.get("labels_hash") and digest(folder/"labels.npz")!=state["labels_hash"]:
            raise ValueError("Labels changed after completion")
        return state.get("valid",False)
    started=time.perf_counter()
    try:
        if seed in HIST:
            if not source:
                raise ValueError("--history must point to reproduced N2/N3 with AMR fields")
            baseline,fields=historical(folder,source,seed,direction,cfg["problem"],cfg)
        else:
            baseline,fields=generate(folder,prob,cfg)
        ref=json.loads((folder/"reference.json").read_text())
        state["reference_hash"]=digest(folder/"reference.json")
        state["reference_check"]=ref["decision"]
        state["reference_levels"]=ref["ref_levels"]
        if baseline is None:
            state.update(complete=True,valid=False,reason="Uncertified peak, energy or location")
            save_json(manifest,state)
            return False
        low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
        strong=min(("amr3","amr10"),key=lambda k: errors(baseline[k],high)["peak"])
        state.update(strong=strong,baseline=baseline)
        if seed not in VALID:
            start_field=fields[strong]
            candidate_fields=dict(bend_fields(prob,start_field,baseline[strong]["peak_xyz"]))
            for name, rel in candidate_fields.items():
                if name not in state["candidates"]:
                    np.random.seed(0)
                    begin=time.perf_counter()
                    sol=measure(prob,rel)
                    state["candidates"][name]=summarize(sol,time.perf_counter()-begin)
                    save_json(manifest,state)
            best=select_label(baseline[strong],state["candidates"],high)
            improved=start_field if best=="baseline" else candidate_fields[best]
            np.savez_compressed(folder/"labels.npz", amr=start_field, improved=improved)
            state.update(best=best,labels_hash=digest(folder/"labels.npz"))
        state.update(complete=True,valid=True,source_reference_seconds=sum(v["mesh_and_solve_seconds"] for v in ref["solves"].values()),
                     source_amr_seconds=sum(v["total_amr_seconds"] for v in baseline.values()),
                     candidate_seconds=sum(v["mesh_and_solve_seconds"] for v in state["candidates"].values()),
                     final_invocation_seconds=time.perf_counter()-started)
        save_json(manifest,state)
        return True
    except Exception as exc:
        state.setdefault("attempt_errors",[]).append(f"{type(exc).__name__}: {exc}")
        save_json(manifest,state)
        raise


def run_parallel(jobs,workers):
    failed=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo={pool.submit(run_case,*j):j[2:4] for j in jobs}
        for f in as_completed(todo):
            try:
                print(todo[f],"valid" if f.result() else "uncertified",flush=True)
            except Exception as exc:
                print(todo[f],"FAILED",exc,flush=True)
                failed.append(todo[f])
    return not failed


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--history",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--directions",type=int,nargs="+",choices=(0,1),default=(0,1))
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if set(args.seeds)-set(HIST+NEW_TRAIN+VALID):
        p.error("Unknown S1 case")
    jobs=[(args.out,args.history,s,d) for s in args.seeds for d in args.directions]
    raise SystemExit(0 if run_parallel(jobs,args.workers) else 1)
