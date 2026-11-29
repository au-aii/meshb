"""Export the six small fitted metrics and replay the frozen predictions from tracked teacher fields."""
import argparse
import hashlib
import io
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_model3d import ConditionalMeshModel,LABELS,load_cases,predict
from scripts.linear_data3d import digest
from scripts.summarize_headroom3d import reference_matches
from scripts.benchmark_solver3d import save_json
from meshb3d.geometry import Problem3D
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text())


def field_hash(field):
    return hashlib.sha256(np.ascontiguousarray(field,dtype="<f8").tobytes()).hexdigest()


def bank_info(bank):
    return {k:dict(problem=v["prob"].to_json(),valid=v["valid"],
                   labels={label:field_hash(v["labels"][label]) for label in LABELS} if v["valid"] else {})
            for k,v in bank.items()}


def bank_for(runs,ids,selected):
    return load_cases(runs/"nonlinear_transfer",ids,True,runs/"transfer_updates" if selected=="transfer_s2" else None)


def export(runs):
    root=runs/"holdout_f1"
    freeze=read(root/"freeze.json")
    first=read(root/"models/improved_0/training.json")
    ids=sorted({int(k.split("_")[0]) for k in first["config"]["training"]})
    bank=bank_for(runs,ids,freeze["round"])
    out=dict(model_source=first["config"]["model"],selected=freeze["round"],ids=ids,bank=bank_info(bank),
             queries=freeze["queries_hash"],models={})
    for label in LABELS:
        for seed in range(3):
            name=f"{label}_{seed}"
            modeldir=root/"models"/name
            manifest=read(modeldir/"training.json")
            if (digest(modeldir/"model.pt")!=freeze["models"][name]
                    or not reference_matches(modeldir/"training.json",freeze["predictions"][name])):
                raise ValueError("Original weights or predictions changed")
            state=torch.load(modeldir/"model.pt",map_location="cpu",weights_only=True)
            if set(state)!={"metric"} or tuple(state["metric"].shape)!=(3,8):
                raise ValueError("Unexpected model architecture")
            out["models"][name]=dict(metric=state["metric"].tolist(),original=manifest["model_hash"],
                                        predictions={k:p["sha256"] for k,p in manifest["predictions"].items()})
    save_json(root/"portable_students.json",out)


def restore_design(runs,archive=None):
    root=runs/"holdout_f1"
    name="improved_0"
    folder=root/"models"/name
    freeze=read(root/"freeze.json")
    spec=read(archive or root/"portable_students.json")
    record=spec["models"][name]
    manifest=folder/"training.json"
    trained=read(manifest)
    expected=freeze["models"][name]
    if (expected!=record["original"] or expected!=trained["model_hash"]
            or not reference_matches(manifest,freeze["predictions"][name])
            or not reference_matches(Path(__file__).with_name("transfer_model3d.py"),trained["config"]["model"])):
        raise ValueError("Deployment checkpoint provenance differs from the frozen study")
    dest=folder/"model.pt"
    if not dest.exists():
        device=torch.device(trained["config"]["device"])
        model=ConditionalMeshModel().to(device)
        model.load_state_dict({"metric":torch.tensor(record["metric"],dtype=torch.float32,device=device)})
        with TemporaryDirectory(dir=folder) as scratch:
            # PyTorch includes the output basename and the tensor device in the archive.
            candidate=Path(scratch)/dest.name
            torch.save(model.state_dict(),candidate)
            if digest(candidate)!=expected:
                raise ValueError("Restored bytes differ from the frozen checkpoint; check the original PyTorch/CUDA environment")
            try:
                os.link(candidate,dest)
            except FileExistsError:
                pass  # Another restorer may already have published the same verified bytes.
    if digest(dest)!=expected:
        raise ValueError("Existing deployment checkpoint differs from the frozen study")
    return dest


def replay(runs,device,archive=None):
    root=runs/"holdout_f1"
    spec=read(archive or root/"portable_students.json")
    if (not reference_matches(Path(__file__).with_name("transfer_model3d.py"),spec["model_source"])
            or not reference_matches(root/"queries.json",spec["queries"])):
        raise ValueError("Different forward model or target cohort")
    bank=bank_for(runs,spec["ids"],spec["selected"])
    if bank_info(bank)!=spec["bank"]:
        raise ValueError("Training geometry, load or template differs from the archive")
    queries=read(root/"queries.json")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    verified=0
    for name,record in spec["models"].items():
        label,_=name.split("_")
        model=ConditionalMeshModel().to(device)
        model.load_state_dict({"metric":torch.tensor(record["metric"],dtype=torch.float32,device=device)})
        model.eval()
        if set(record["predictions"])!=set(queries):
            raise ValueError("Incomplete prediction inventory")
        for key,raw in queries.items():
            target=dict(seed=raw["seed"],prob=Problem3D.from_dict(raw))
            field=predict(model,bank,target,label,device)
            blob=io.BytesIO()
            np.save(blob,field,allow_pickle=False)
            if hashlib.sha256(blob.getvalue()).hexdigest()!=record["predictions"][key]:
                raise ValueError("Prediction is not byte-identical for this runtime: "+name+"/"+key)
            verified+=1
    print("Exact frozen sizing fields reproduced:",verified,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("export","replay","restore-design"))
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--archive",type=Path,help="Portable model JSON (defaults to the archive in --runs)")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=parser.parse_args()
    if args.action=="export":
        export(args.runs)
    elif args.action=="restore-design":
        print("Verified deployment checkpoint:",restore_design(args.runs,args.archive),flush=True)
    else:
        replay(args.runs,torch.device(args.device),args.archive)

