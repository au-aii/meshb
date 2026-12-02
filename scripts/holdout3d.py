"""Frozen F1 geometry, calibration, nonlinear FEM and clustered statistics for four cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import Manager
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import PACKAGE_ROOT, portable_source
from scripts.nonlinear_study3d import (AMPLITUDE, BUDGET, convergence, errors, get_amr, measure, p2_geometry,
                                       references, save_json, solve_hyperelastic, specimen, summarize)
from scripts.linear_data3d import digest, exclusive_output
from scripts.summarize_headroom3d import reference_matches
from scripts.transfer_evaluate3d import score_one, verify_paired_training
from meshb3d.geometry import Problem3D
import numpy as np

GROUPS = {"in": tuple(range(500100,500112)), "out": tuple(range(900100,900112))}


def target_problem(shape_seed, direction, outside):
    rng = np.random.default_rng(np.random.SeedSequence([731, shape_seed, direction]))
    sign = (1 if shape_seed % 2 == 0 else -1) * (1 if direction == 0 else -1)
    if direction == 0:
        angles = rng.uniform(-18,18), sign*rng.uniform(20,36)
    else:
        angles = rng.choice([-1,1])*rng.uniform(24,38), sign*rng.uniform(42,54)
    prob = specimen(shape_seed, angles)
    if outside:
        shape_rng = np.random.default_rng(np.random.SeedSequence([732,shape_seed]))
        prob.cuts[0].cy = float(shape_rng.uniform(.48,.54))
        prob.cuts[1].cy = float(shape_rng.uniform(.43,.48))
    return prob


def study_queries():
    return {f"{s}_{d}": json.loads(target_problem(s,d,band=="out").to_json())
            for band,seeds in GROUPS.items() for s in seeds for d in (0,1)}


class NumericalFailure(Exception):
    """A recorded convergence/budget failure; file and provenance errors remain fatal."""


def physics(fn, *args):
    try:
        return fn(*args)
    except ArithmeticError as exc:
        raise NumericalFailure(str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        msg=str(exc).lower()
        if any(token in msg for token in ("mesh budget","outside element budget","invalid nonlinear result","inverted",
                                          "nonpositive deformation jacobian","missing loaded face","no cylinder wall")):
            raise NumericalFailure(str(exc)) from exc
        raise


def reference_and_baselines(folder, prob, direction, large_solve):
    with exclusive_output(folder):
        cfg = dict(problem=json.loads(prob.to_json()), direction=direction, seed=prob.seed,
                   budget=BUDGET, amplitude=AMPLITUDE, physics=portable_source(PACKAGE_ROOT),
                   protocol=digest(Path(__file__)))
        ref_path, base_path, manifest = (folder/p for p in ("reference.json","baselines.json","data.json"))
        if manifest.exists():
            data = json.loads(manifest.read_text())
            if data["config"]!=cfg or not reference_matches(ref_path,data["reference_hash"]):
                raise ValueError("Changed final data")
            return
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else dict(config=cfg,problem=cfg["problem"],solves={})
        if ref["config"]!=cfg:
            raise ValueError("Stale final reference")
        np.random.seed(0)
        if "100000" not in ref["solves"]:
            physics(references, prob, ref, ref_path)
            if not ref["decision"]["passed"]:
                start=time.perf_counter()
                with large_solve:
                    geometry=physics(p2_geometry,prob,100000)
                    sol=physics(solve_hyperelastic,prob,geometry,AMPLITUDE)
                    del geometry
                ref["solves"]["100000"]=summarize(sol,time.perf_counter()-start)
                ref["ref_levels"]=[50000,100000]
                ref["decision"]=convergence(ref["solves"]["50000"],ref["solves"]["100000"])
                save_json(ref_path,ref)
                del sol
        valid=ref["decision"]["passed"]
        data=dict(config=cfg,complete=True,valid=valid,reference_hash=digest(ref_path),
                  reference_levels=ref["ref_levels"],reference_change=ref["decision"])
        if valid:
            base=json.loads(base_path.read_text()) if base_path.exists() else dict(config=cfg,solves={})
            if base["config"]!=cfg:
                raise ValueError("Stale baseline")
            for weight in (0,3,10):
                np.random.seed(0)
                physics(get_amr,prob,weight,base,base_path)
            data["baseline"]=base["solves"]
        save_json(manifest,data)


def run_physics_case(root, key, raw, large_solve, progress):
    direction=int(key.split("_")[1])
    prob=Problem3D.from_dict(raw)
    folder=root/"data"/key
    progress[0]="reference_or_amr"
    reference_and_baselines(folder,prob,direction,large_solve)
    progress[0]="student_and_baselines"
    score_one(root/"data",root/"models",key)
    driver=json.loads((root/"models"/"fem"/key/"result.json").read_text())
    if not driver["valid"]:
        raise NumericalFailure(str(driver.get("reason",driver.get("failures"))))
    progress[0]="swapped_load"
    other=f"{prob.seed}_{1-direction}"
    with exclusive_output(root/"swapped"/key):
        dest=root/"swapped"/key/"result.json"
        for s in range(3):
            model=root/"models"/f"improved_{s}"
            prediction=model/(other+".npy")
            pred=json.loads((model/"training.json").read_text())["predictions"][other]
            if digest(prediction)!=pred["sha256"]:
                raise ValueError("Swapped prediction changed")
            cfg=dict(source=digest(Path(__file__)),problem=raw)
            state=json.loads(dest.read_text()) if dest.exists() else dict(config=cfg,solves={})
            if state["config"]!=cfg:
                raise ValueError("Changed load-swap experiment")
            if str(s) not in state["solves"]:
                np.random.seed(0)
                start=time.perf_counter()
                sol=physics(measure,prob,np.load(prediction,allow_pickle=False))
                state["solves"][str(s)]=dict(summarize(sol,time.perf_counter()-start),field_hash=pred["sha256"])
                save_json(dest,state)
            elif state["solves"][str(s)]["field_hash"]!=pred["sha256"]:
                raise ValueError("Changed swapped prediction")


def solve_case(root, key, raw, large_solve):
    status_dir = root/"status"/key
    with exclusive_output(status_dir):
        path=status_dir/"case.json"
        cfg=dict(freeze=digest(root/"freeze.json"), study=digest(Path(__file__)), key=key, problem=raw)
        if path.exists():
            previous=json.loads(path.read_text())
            if previous["config"]!=cfg or not previous["complete"]:
                raise ValueError("Stale final case status")
            return
        progress=["starting"]
        try:
            run_physics_case(root,key,raw,large_solve,progress)
            result=dict(valid=True)
        except NumericalFailure as exc:
            result=dict(valid=False,stage=progress[0],reason=str(exc))
        save_json(path,dict(config=cfg,complete=True,**result))


def interval(values):
    v=np.asarray(values,dtype=float)
    rng=np.random.default_rng(731)
    boot=v[rng.integers(len(v),size=(20000,len(v)))].mean(axis=1)
    return [float(v.mean()),*np.quantile(boot,[.025,.975]).tolist()]


def calculate(root):
    cohorts={}
    for band,seeds in GROUPS.items():
        for direction in (0,1):
            cases={}
            for s in seeds:
                key=f"{s}_{direction}"
                status=json.loads((root/"status"/key/"case.json").read_text())
                if not status["complete"] or status["config"]["freeze"]!=digest(root/"freeze.json"):
                    raise ValueError("Incomplete or mismatched final run")
                if not status["valid"]:
                    cases[key]=dict(valid=False,stage=status["stage"],reason=status["reason"])
                    continue
                baseline=root/"data"/key/"data.json"
                ref_path=baseline.with_name("reference.json")
                data=json.loads(baseline.read_text())
                row=json.loads((root/"models"/"fem"/key/"result.json").read_text())
                if not (reference_matches(baseline,row["config"]["data"]) and reference_matches(ref_path,data["reference_hash"])):
                    raise ValueError("Final evidence changed")
                if not row["valid"]:
                    cases[key]=dict(valid=False,reason=row.get("reason",row.get("failures")))
                    continue
                ref=json.loads(ref_path.read_text())
                high=ref["solves"][str(ref["ref_levels"][-1])]
                sols=row["solves"]
                strong=min(("amr3","amr10"),key=lambda k:sols[k]["errors"]["peak"])
                base=sols[strong]["errors"]
                coarse=min(sols[k]["coarse_errors"]["peak"] for k in ("amr3","amr10"))
                swap=json.loads((root/"swapped"/key/"result.json").read_text())["solves"]
                scores=[]
                for i in range(3):
                    learned=sols[f"improved_{i}"]; e=learned["errors"]
                    gain=base["peak"]-e["peak"]
                    scores.append(dict(gain=gain,margin=gain-row["threshold"],
                        label_gain=sols[f"amr_{i}"]["errors"]["peak"]-e["peak"],
                        tip_penalty=e["tip"]-base["tip"],energy_penalty=e["energy"]-base["energy"],
                        coarse_gain=coarse-learned["coarse_errors"]["peak"],swap_gain=errors(swap[str(i)],high)["peak"]-e["peak"]))
                cases[key]=dict(valid=True,strong=strong,by_seed=scores,
                                errors={n:v["errors"] for n,v in sols.items()})
            accepted=[v["by_seed"] for v in cases.values() if v["valid"]]
            summary={}
            if accepted:
                for name in accepted[0][0]:
                    summary[name]=interval([np.mean([x[name] for x in triple]) for triple in accepted])
            seeds_gain=[float(np.mean([t[i]["gain"] for t in accepted])) for i in range(3)] if accepted else []
            passed=(len(accepted)==len(seeds) and min(seeds_gain)>0 and summary["margin"][1]>0
                    and summary["tip_penalty"][0]<=.01 and summary["energy_penalty"][0]<=.01
                    and summary["label_gain"][0]>0 and summary["coarse_gain"][0]>0)
            cohorts[band+("_angle_in" if direction==0 else "_angle_out")]=dict(passed=bool(passed),
                    n_shapes=len(seeds),valid=len(accepted),means_with_ci=summary,seed_gain=seeds_gain,cases=cases)
    return dict(cohorts=cohorts,passed=all(c["passed"] for c in cohorts.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/holdout_f1"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--keys",nargs="+",help="Process a registered subset; summary requires every registered result")
    args=p.parse_args()
    freeze=json.loads((args.root/"freeze.json").read_text())
    queries_file=args.root/"queries.json"
    queries=json.loads(queries_file.read_text())
    if (digest(Path(__file__))!=freeze["study"] or digest(Path(__file__).with_name("transfer_evaluate3d.py"))!=freeze["scorer"]):
        raise ValueError("Final protocol changed after weights were frozen")
    if queries!=study_queries() or digest(queries_file)!=freeze["queries_hash"]:
        raise ValueError("Changed final cohort")
    verify_paired_training(args.root/"models")
    for arm,expected in freeze["models"].items():
        model=args.root/"models"/arm
        if digest(model/"model.pt")!=expected or digest(model/"training.json")!=freeze["predictions"][arm]:
            raise ValueError("Changed frozen weights/predictions")
    with Manager() as manager, ProcessPoolExecutor(max_workers=args.workers) as pool:
        large_solve=manager.BoundedSemaphore(1)
        jobs={pool.submit(solve_case,args.root,k,queries[k],large_solve):k for k in (args.keys or list(queries))}
        for future in as_completed(jobs):
            future.result()
            print("completed",jobs[future],flush=True)
    if not args.keys or all((args.root/"status"/k/"case.json").exists() for k in queries):
        result=calculate(args.root)
        save_json(args.root/"results.json",result)
        print("F1 passed",result["passed"],flush=True)
        raise SystemExit(0 if result["passed"] else 2)

