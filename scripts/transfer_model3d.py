"""Learn load-conditioned mixtures of geometry-aligned training meshes with no target FEM input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import HIST, NEW_TRAIN, VALID, ROOT
from scripts.linear_data3d import digest, exclusive_output
from scripts.benchmark_solver3d import save_json
from meshb3d.geometry import H,T,W,Problem3D
from meshb3d.sizing import GX,GY,GZ,NX,NY,NZ,domain_mask3d,normalize3d
import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch import nn

EPOCHS=48
LABELS=("amr","improved")


def problem_from_data(data):
    return Problem3D.from_dict(data["config"]["problem"])


def load_cases(root, seeds, training=False, round_dir=None):
    cases={}
    for seed in seeds:
        for d in (0,1):
            folder=root/f"{seed}_{d}"
            manifest=folder/"data.json"
            row=json.loads(manifest.read_text())
            if not row.get("complete"):
                raise ValueError("Incomplete data: "+str(folder))
            if row["config"]["seed"]!=seed or row["config"]["direction"]!=d:
                raise ValueError("Mislabelled case: "+str(folder))
            item=dict(seed=seed,direction=d,prob=problem_from_data(row),valid=row["valid"],data_hash=digest(manifest))
            if training and row["valid"]:
                if digest(folder/"labels.npz")!=row["labels_hash"]:
                    raise ValueError("Data/label fingerprint mismatch")
                with np.load(folder/"labels.npz",allow_pickle=False) as bundle:
                    item["labels"]={k:bundle[k].copy() for k in LABELS}
                item["label_hash"]=row["labels_hash"]
                if round_dir:
                    update=round_dir/f"{seed}_{d}"/"update.json"
                    if seed in HIST+NEW_TRAIN and not update.exists():
                        raise ValueError("Missing registered S2 update: "+str(update))
                    if update.exists():
                        rec=json.loads(update.read_text())
                        if rec["source_label_hash"]!=row["labels_hash"]:
                            raise ValueError("Stale round update")
                        if rec["selected"]!="prior":
                            path=update.with_name("improved.npy")
                            if digest(path)!=rec["field_hash"]:
                                raise ValueError("Round field changed")
                            item["labels"]["improved"]=np.load(path,allow_pickle=False)
                        item["label_hash"]=digest(update)
            cases[f"{seed}_{d}"]=item
    return cases


def aligned_field(source,target,field):
    # Locally scale/translate each circular aperture; vanish at the clamped and loaded faces.
    dx_total=np.zeros_like(GX[0])
    dy_total=np.zeros_like(GY[0])
    x,y=GX[0],GY[0]
    boundary=np.minimum.reduce([x,W-x,y,H-y])
    ramp=np.clip(boundary/.16,0,1)
    ramp=ramp*ramp*(3-2*ramp)
    for src,tgt in zip(source.cuts,target.cuts,strict=True):
        dx,dy=x-tgt.cx,y-tgt.cy
        dist=np.maximum(np.hypot(dx,dy)-tgt.r,0)
        weight=np.exp(-(dist/.24)**2)*ramp
        scale=src.r/tgt.r-1
        dx_total+=weight*(src.cx-tgt.cx+dx*scale)
        dy_total+=weight*(src.cy-tgt.cy+dy*scale)
    iz=GZ*NZ/T-.5
    if source.tilt*target.tilt<0:
        iz=NZ-1-iz
    coords=np.stack([iz,(GY+dy_total)*NY/H-.5,(GX+dx_total)*NX/W-.5])
    return map_coordinates(field,coords,order=1,mode="nearest",prefilter=False)


def differences(source,target):
    features=[]
    for a,b in zip(source.cuts,target.cuts,strict=True):
        features.extend([(a.cx-b.cx)/.2,(a.cy-b.cy)/.1,(a.r-b.r)/.055])
    features.extend([(source.layout.load_angle-target.layout.load_angle)/.45,
                     (abs(source.tilt)-abs(target.tilt))/.28])
    return np.square(features,dtype=np.float32)


def numeric(value,device):
    return torch.as_tensor(np.ascontiguousarray(value),dtype=torch.float32,device=device)


def example(bank, target, teacher, device, learn):
    prob=target["prob"]
    sources=[ex for ex in bank.values() if ex["seed"]!=target["seed"] and ex["valid"]]
    if not sources:
        raise ValueError("No independent templates")
    mask=domain_mask3d(prob)
    zones=[]
    for cut in prob.cuts:
        d=np.maximum(np.hypot(GX-cut.cx,GY-cut.cy)-cut.r,0.)
        zones.append(np.exp(-(d/(2*cut.r))**2))
    coverage=np.maximum.reduce(zones)
    regions=np.stack([1-coverage,*zones])
    regions/=regions.sum(axis=0,keepdims=True)
    fields=np.stack([normalize3d(aligned_field(s["prob"],prob,s["labels"][teacher]),mask).ravel() for s in sources])
    data=dict(fields=numeric(fields,device),features=numeric([differences(s["prob"],prob) for s in sources],device),
              regions=numeric(regions.reshape(3,-1),device),mask=numeric(mask.ravel(),device))
    if learn:
        data["target"]=numeric(normalize3d(target["labels"][teacher],mask).ravel(),device)
        data["loss_weight"]=numeric((mask*(1+3*coverage)).ravel(),device)
    return data


class ConditionalMeshModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.metric=nn.Parameter(.15*torch.randn(3,8))

    def forward(self,x):
        logits=-nn.functional.softplus(self.metric)@x["features"].T
        estimates=logits.softmax(dim=1)@x["fields"]
        result=(estimates*x["regions"]).sum(0)
        return result-(result*x["mask"]).sum()/x["mask"].sum()


def fit(bank,teacher,seed,device):
    torch.manual_seed(seed)
    model=ConditionalMeshModel().to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    samples=[example(bank,t,teacher,device,True) for t in bank.values() if t["valid"]]
    history=[]
    for epoch in range(EPOCHS):
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(len(samples))
        total=0.
        for idx in order:
            item=samples[idx]
            opt.zero_grad()
            delta=model(item)-item["target"]
            loss=(delta.square()*item["loss_weight"]).sum()/item["loss_weight"].sum()
            loss.backward()
            opt.step()
            total+=float(loss.detach())
        history.append(total/len(samples))
    return model,history


def predict(model,bank,target,teacher,device):
    with torch.inference_mode():
        arr=model(example(bank,target,teacher,device,False)).cpu().numpy().reshape(GX.shape)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite prediction")
    return arr


def train_predict(bank,targets,out,teacher,seed,device):
    with exclusive_output(out):
        cfg=dict(teacher=teacher,seed=seed,model=digest(Path(__file__)),epochs=EPOCHS,
                 training={k:t.get("label_hash") for k,t in bank.items()},
                 training_problems={k:t["prob"].to_json() for k,t in bank.items()},device=str(device),torch=str(torch.__version__))
        started=time.perf_counter()
        model=ConditionalMeshModel().to(device)
        weights=out/"model.pt"
        manifest=out/"training.json"
        if manifest.exists():
            state=json.loads(manifest.read_text())
            if cfg!=state["config"] or digest(weights)!=state["model_hash"]:
                raise ValueError("Changed model or training inputs")
            model.load_state_dict(torch.load(weights,weights_only=True,map_location=device))
        else:
            model,history=fit(bank,teacher,seed,device)
            torch.save(model.state_dict(),weights)
            state=dict(config=cfg,model_hash=digest(weights),training_seconds=time.perf_counter()-started,
                       history=history,predictions={})
            save_json(manifest,state)
        for key,t in targets.items():
            dest=out/(key+".npy")
            previous=state["predictions"].get(key)
            if previous:
                if digest(dest)!=previous["sha256"] or t["prob"].to_json()!=previous["problem"]:
                    raise ValueError("Changed prediction or target problem")
                continue
            begin=time.perf_counter()
            arr=predict(model,bank,t,teacher,device)
            elapsed=time.perf_counter()-begin
            np.save(dest,arr,allow_pickle=False)
            state["predictions"][key]=dict(sha256=digest(dest),seconds=elapsed,problem=t["prob"].to_json())
            save_json(manifest,state)
        print(teacher,seed,"training_s",round(state["training_seconds"],2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path,default=Path("runs/transfer_s1"))
    parser.add_argument("--train",type=int,nargs="+",default=HIST+NEW_TRAIN)
    parser.add_argument("--targets",type=int,nargs="+",default=VALID)
    parser.add_argument("--round-dir",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    if set(args.train)&set(args.targets):
        raise ValueError("Overlapping shape IDs")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    bank=load_cases(args.data,args.train,True,args.round_dir)
    targets=load_cases(args.data,args.targets)
    for teacher in LABELS:
        for seed in range(3):
            train_predict(bank,targets,args.out/f"{teacher}_{seed}",teacher,seed,torch.device(args.device))
