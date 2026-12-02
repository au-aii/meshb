"""Select between completed development rounds, then predict F1 with their frozen weights."""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.holdout3d import study_queries
from scripts.summarize_headroom3d import reference_matches
from scripts.transfer_evaluate3d import verify_paired_training, summarize_cohort, TEACHERS
from scripts.transfer_data3d import ROOT, VALID
from scripts.transfer_model3d import load_cases, train_predict
from scripts.linear_data3d import digest, exclusive_output
from scripts.benchmark_solver3d import save_json
from meshb3d.geometry import Problem3D
import torch


def select_round(roots, data):
    candidates=[]
    for index, folder in enumerate(roots):
        verify_paired_training(folder)
        observed=summarize_cohort(data, folder, VALID)
        if observed!=json.loads((folder/"results.json").read_text()):
            raise ValueError("Development report does not match its FEM records")
        for key in observed["cases"]:
            fem=json.loads((folder/"fem"/key/"result.json").read_text())
            if not reference_matches(Path(__file__).with_name("transfer_evaluate3d.py"),fem["config"]["source"]):
                raise ValueError("Changed development scorer")
            if not fem["valid"]:
                continue
            for teacher in TEACHERS:
                for seed in range(3):
                    name=f"{teacher}_{seed}"
                    path=folder/name
                    training=json.loads((path/"training.json").read_text())
                    pred=training["predictions"][key]
                    if (pred["sha256"]!=fem["solves"][name]["field_hash"] or digest(path/(key+".npy"))!=pred["sha256"]
                            or json.loads(pred["problem"])!=fem["config"]["problem"]
                            or digest(path/"model.pt")!=training["model_hash"]):
                        raise ValueError("Development scores do not belong to the frozen model")
        if observed["passed"]:
            candidates.append((observed["means"]["gain"],-index,folder))
    return max(candidates)[2] if candidates else None


def freeze(data, roots, dest, updates):
    winner=select_round(roots,data)
    if winner is None:
        print("Neither development round met the registered criteria. Final cases remain sealed.")
        return False
    common=verify_paired_training(winner)
    train_ids=sorted({int(k.split("_")[0]) for k in common["training"]})
    bank=load_cases(data,train_ids,True,updates if winner==roots[1] else None)
    if {k:v.get("label_hash") for k,v in bank.items()}!=common["training"]:
        raise ValueError("Frozen training bank changed")
    queries=study_queries()
    targets={k:dict(seed=raw["seed"],prob=Problem3D.from_dict(raw)) for k,raw in queries.items()}
    if set(train_ids)&{x["seed"] for x in targets.values()}:
        raise ValueError("Final split overlap")
    with exclusive_output(dest):
        querypath=dest/"queries.json"
        if querypath.exists() and json.loads(querypath.read_text())!=queries:
            raise ValueError("Final inputs changed")
        if not querypath.exists():
            save_json(querypath,queries)
        weights, predicted={},{}
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        for label in TEACHERS:
            for seed in range(3):
                name=f"{label}_{seed}"
                original=winner/name
                path=dest/"models"/name
                path.mkdir(parents=True,exist_ok=True)
                state=json.loads((original/"training.json").read_text())
                if digest(original/"model.pt")!=state["model_hash"]:
                    raise ValueError("Original weights changed")
                if not (path/"model.pt").exists():
                    shutil.copyfile(original/"model.pt",path/"model.pt")
                if digest(path/"model.pt")!=state["model_hash"]:
                    raise ValueError("Frozen weights changed")
                manifest=path/"training.json"
                if not manifest.exists():
                    save_json(manifest,dict(state,predictions={}))
                present=json.loads(manifest.read_text())
                if present["config"]!=state["config"] or present["model_hash"]!=state["model_hash"]:
                    raise ValueError("Frozen training provenance changed")
                train_predict(bank,targets,path,label,seed,torch.device(common["device"]))
                weights[name]=digest(path/"model.pt")
                predicted[name]=digest(manifest)
        record=dict(source=digest(Path(__file__)),study=digest(Path(__file__).with_name("holdout3d.py")),
                    registration="b77c5fd",scorer=digest(Path(__file__).with_name("transfer_evaluate3d.py")),round=winner.name,models=weights,predictions=predicted,
                    queries_hash=digest(querypath),development={p.name:digest(p/"results.json") for p in roots})
        destfile=dest/"freeze.json"
        if destfile.exists() and json.loads(destfile.read_text())!=record:
            raise ValueError("Existing final freeze differs")
        save_json(destfile,record)
        print("Frozen",winner,len(queries),"queries",flush=True)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    p.add_argument("--rounds",type=Path,nargs=2,default=(Path("runs/transfer_s1"),Path("runs/transfer_s2")))
    p.add_argument("--out",type=Path,default=Path("runs/holdout_f1"))
    p.add_argument("--updates",type=Path,default=Path("runs/transfer_updates"))
    args=p.parse_args()
    raise SystemExit(0 if freeze(args.data,args.rounds,args.out,args.updates) else 2)

