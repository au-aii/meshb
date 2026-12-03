"""Check the three frozen mesh model seeds on the same four S1 designs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

from surrogate_design_panel import OUT, ROOT, parts, problem, read
from scripts.design_benchmark3d import solve_method
from scripts.holdout3d import NumericalFailure
from scripts.linear_data3d import digest, exclusive_output
from scripts.nonlinear_study3d import BUDGET, errors, save_json
from scripts.portable_student3d import bank_for, bank_info
from scripts.transfer_model3d import ConditionalMeshModel, predict
from meshb3d.geometry import Problem3D
from scripts.certify_design3d import TOLERANCE
import numpy as np
import torch


def gather(out):
    holdout = ROOT/"runs/holdout_f1"
    arch = read(holdout/"portable_students.json")
    bank = bank_for(ROOT/"runs", arch["ids"],arch["selected"])
    if bank_info(bank)!=arch["bank"]:
        raise ValueError("Deployed template bank changed")
    src = out/"replicate_models.json"
    config = dict(protocol=digest(OUT/"seed_protocol.md"),source=digest(Path(__file__)),
                  operation=digest(out/"operation.json"),archive=digest(holdout/"portable_students.json"))
    with exclusive_output(out/"sensitivity-lock"):
        state = read(src) if src.exists() else dict(config=config,models={})
        if state["config"]!=config:
            raise ValueError("Seed run configuration changed")
        query,raw = next(iter(sorted(read(holdout/"queries.json").items())))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(2)
        device = torch.device("cuda")
        for seed in (1,2):
            name = f"improved_{seed}"
            frozen = arch["models"][name]
            model = ConditionalMeshModel().to(device)
            model.load_state_dict({"metric":torch.tensor(frozen["metric"],dtype=torch.float32,device=device)})
            model.eval()
            def field(prob):
                return predict(model,bank,dict(seed=prob.seed,prob=prob),"improved",device)
            blob = io.BytesIO()
            np.save(blob,field(Problem3D.from_dict(raw)),allow_pickle=False)
            if hashlib.sha256(blob.getvalue()).hexdigest()!=frozen["predictions"][query]:
                raise ValueError("Frozen seed failed archived calibration prediction")
            rows = state["models"].setdefault(name,{})
            for part in parts():
                if str(part.seed) in rows:
                    continue
                start = perf_counter()
                try:
                    result=solve_method(problem(part),"learned",BUDGET,field)
                    row=dict(valid=True,final=result["final"])
                except NumericalFailure as exc:
                    row=dict(valid=False,reason=str(exc))
                row["seconds"]=perf_counter()-start
                rows[str(part.seed)] = row
                save_json(src,state)


def score(out):
    main = read(out/"operation.json")
    extra = read(out/"replicate_models.json")
    if extra["config"]["operation"]!=digest(out/"operation.json"):
        raise ValueError("Sensitivity analysis is tied to different operations")
    models = dict(improved_0={str(r["seed"]):r["learned"] for r in main["rows"]},**extra["models"])
    primary = read(out/"results.json")
    summary = {}
    for name,records in models.items():
        cases=[]
        for part in parts():
            ref=read(out/"refs"/str(part.seed)/"reference.json")
            record=records[str(part.seed)]
            row=dict(seed=part.seed,valid=record["valid"],certified=ref["valid"])
            if row["valid"] and row["certified"]:
                errs=[errors(record["final"],ref["solves"][str(level)]) for level in ref["ref_levels"]]
                row.update(high=errs[-1],pass_d1=all(e[k]<=limit for e in errs for k,limit in TOLERANCE.items()))
            cases.append(row)
        summary[name]=dict(cases=cases,passes=sum(r.get("pass_d1",False) for r in cases))
    if summary["improved_0"]["passes"]!=primary["summary"]["learned"]["passed_d1"]:
        raise ValueError("Deployment seed differs from primary study")
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("run","score","check"))
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    if args.action=="run":
        gather(args.out)
    elif args.action=="score":
        save_json(args.out/"seed_results.json",score(args.out))
    elif read(args.out/"seed_results.json")!=score(args.out):
        raise ValueError("Seed comparison changed")
    else:
        print("Three frozen mesh model seeds verified.")
