"""A training-only, out-of-fold two-update AMR round, followed by hard-shape sampling."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import (ROOT, HIST, NEW_TRAIN, run_parallel, measure, errors, summarize,
                                    save_json, digest, exclusive_output)
from scripts.summarize_headroom3d import reference_matches
from meshb3d.geometry import near_features3d, Problem3D
from meshb3d.sizing import field_from_elements3d
import numpy as np

EXTRA=(3000,3001)


def predict_oof(data,out,device):
    import torch
    from scripts.transfer_model3d import load_cases,train_predict
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    bank=load_cases(data,HIST+NEW_TRAIN,True)
    for seed in HIST+NEW_TRAIN:
        fit={k:v for k,v in bank.items() if v["seed"]!=seed}
        targets={k:v for k,v in bank.items() if v["seed"]==seed and v["valid"]}
        train_predict(fit,targets,out/"folds"/str(seed),"improved",0,torch.device(device))


def update_case(data,out,seed,d):
    key=f"{seed}_{d}"
    folder=data/key
    item=json.loads((folder/"data.json").read_text())
    if not item["valid"]:
        return
    fold=out/"folds"/str(seed)
    prediction=fold/(key+".npy")
    manifest=json.loads((fold/"training.json").read_text())
    cfg=item["config"]
    prob=Problem3D.from_dict(cfg["problem"])
    if (manifest["predictions"][key]["sha256"]!=digest(prediction)
            or manifest["predictions"][key]["problem"]!=prob.to_json()
            or any(int(k.split("_")[0])==seed for k in manifest["config"]["training"])):
        raise ValueError("Training-target leakage or stale fold")
    refpath=folder/"reference.json"
    if not reference_matches(refpath,item["reference_hash"]):
        raise ValueError("Reference mismatch")
    ref=json.loads(refpath.read_text())
    high=ref["solves"][str(ref["ref_levels"][-1])]
    target=out/key
    with exclusive_output(target):
        file=target/"update.json"
        config=dict(source=digest(Path(__file__)),prediction=digest(prediction),data=digest(folder/"data.json"))
        state=json.loads(file.read_text()) if file.exists() else dict(config=config,steps=[])
        if state["config"]!=config:
            raise ValueError("Update configuration changed")
        if state.get("selected"):
            return
        base=item["baseline"][item["strong"]]
        weight=int(item["strong"][3:])
        field=np.load(prediction,allow_pickle=False)
        for step in range(3):
            if step<len(state["steps"]):
                if step<2:
                    fieldfile=target/f"step{step}.npy"
                    if digest(fieldfile)!=state["steps"][step]["next_hash"]:
                        raise ValueError("Changed intermediate AMR field")
                    field=np.load(fieldfile,allow_pickle=False)
                continue
            started=time.perf_counter()
            np.random.seed(0)
            sol=measure(prob,field)
            record=summarize(sol,time.perf_counter()-started)
            record["errors"]=errors(record,high)
            if step<2:
                old=np.log(6*math.sqrt(2)*sol.vol)/3
                c=sol.p[sol.t].mean(axis=1)
                sizes=old-.4*np.log(sol.eta+1e-30)-.2*np.log1p(weight*near_features3d(prob,*c.T))
                field=field_from_elements3d(prob,sol.p,sol.t,sizes)
                fieldfile=target/f"step{step}.npy"
                np.save(fieldfile,field,allow_pickle=False)
                record["next_hash"]=digest(fieldfile)
            state["steps"].append(record)
            save_json(file,state)
        base_e=errors(base,high)
        prior=base if item["best"]=="baseline" else item["candidates"][item["best"]]
        chosen=state["steps"][-1]["errors"]
        eligible=(chosen["peak"]<errors(prior,high)["peak"]
                  and all(chosen[k]-base_e[k]<=.01 for k in ("energy","tip")))
        state.update(selected="amr2" if eligible else "prior",source_label_hash=item["labels_hash"],
                     start_peak_excess=state["steps"][0]["errors"]["peak"]-base_e["peak"])
        if eligible:
            np.save(target/"improved.npy",field,allow_pickle=False)
            state["field_hash"]=digest(target/"improved.npy")
        save_json(file,state)


def hard_neighbours(data,out):
    ranking=[]
    for seed in HIST+NEW_TRAIN:
        records=[out/f"{seed}_{d}"/"update.json" for d in (0,1)]
        if all(f.exists() for f in records):
            values=[json.loads(f.read_text())["start_peak_excess"] for f in records]
            ranking.append((float(np.mean(values)),seed))
    ranking.sort(key=lambda pair:(-pair[0],pair[1]))
    if len(ranking)<2:
        raise ValueError("Too few valid parent shapes")
    jobs=[]
    parents={}
    for new,(loss,parent) in zip(EXTRA,ranking[:2],strict=True):
        parents[str(new)]=dict(parent=parent,mean_excess=loss)
        rng=np.random.default_rng(np.random.SeedSequence([7,new,parent]))
        jitter=rng.uniform(-1,1,(2,3))
        for d in (0,1):
            source=json.loads((data/f"{parent}_{d}"/"data.json").read_text())["config"]["problem"]
            source["seed"]=source["layout"]["seed"]=new
            for cut,(dx,dy,dr) in zip(source["layout"]["holes"],jitter,strict=True):
                cut["cx"]+=.018*dx
                cut["cy"]+=.012*dy
                cut["r"]=float(np.clip(cut["r"]+.007*dr,.09,.145))
            jobs.append((data,None,new,d,source))
    save_json(out/"mining.json",dict(ranking=ranking,parents=parents))
    return jobs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,default=Path("runs/transfer_updates"))
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    predict_oof(args.data,args.out,args.device)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(update_case,args.data,args.out,s,d) for s in HIST+NEW_TRAIN for d in (0,1)]
        for f in as_completed(jobs):
            f.result()
    raise SystemExit(0 if run_parallel(hard_neighbours(args.data,args.out),args.workers) else 1)
