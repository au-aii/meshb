"""Summarize the frozen four-case linear pilot. Keep reference decisions and failure counts visible."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from meshb.evaluator import gap_closed
from scripts.benchmark_solver3d import save_json
import numpy as np


def summarize(pilot, reference):
    out = {}
    for split in ("test", "ood"):
        keys = [k for k, v in pilot["cases"].items() if v["split"] == split]
        if len(keys) != 2 or any(k not in reference["cases"] for k in keys):
            raise ValueError(f"Incomplete pilot split: {split}")
        cases = [reference["cases"][k] for k in keys]
        methods = ("uniform","heuristic","amr","stress_amr","model0","model1","model2")
        metrics = {}
        for metric in ("qoi_err","energy_err"):
            mean = {m:float(np.mean([c["scores"][m][metric] for c in cases])) for m in methods}
            denom = mean["uniform"] - mean["amr"]
            gc = {m:gap_closed(mean["uniform"],mean[m],mean["amr"]) if denom > .001 else None
                  for m in methods}
            metrics[metric] = dict(mean_errors=mean,gap_closed=gc,uniform_to_amr=denom)
        out[split] = dict(case_ids=keys,reference_checks={k:reference["cases"][k]["decision"] for k in keys},
                          all_references_passed=all(c["decision"]["passed"] for c in cases),
                          metrics=metrics,failures={k:dict(pilot=len(pilot["cases"][k].get("errors", [])),
                              reference=len(reference["cases"][k].get("failures", []))) for k in keys},
                          local_mesh_and_solve_seconds={
                              m:float(np.mean([pilot["cases"][k]["solves"][m]["seconds"] for k in keys]))
                              for m in methods})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,default=Path("runs/linear3d_pilot_l1/data_results.json"))
    parser.add_argument("--reference",type=Path,default=Path("runs/reference3d_r4/results.json"))
    parser.add_argument("--out",type=Path,default=Path("runs/linear3d_pilot_l1/results.json"))
    args=parser.parse_args()
    data = args.pilot.read_bytes()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    if hashlib.sha256(data).hexdigest() != reference["config"]["hashes"][args.pilot.name]:
        raise ValueError("Pilot differs from frozen reference input")
    save_json(args.out,summarize(json.loads(data),reference))
