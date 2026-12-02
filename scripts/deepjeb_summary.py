"""Summarize every registered case and export the element-wise training targets."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from deepjeb_transfer import LOADS, SEEDS, TEACHERS, TEST, TRAIN, save_json


def summarize(out):
    choices, packed, tests = Counter(), {}, []
    deltas, budget_deviation = [], []
    for design in TRAIN:
        for load in LOADS:
            key = f"{design}_{load}"
            case = json.loads((out / "teach" / f"{key}.json").read_text())
            chosen = case["selected"]
            choices[chosen] += 1
            methods = case["methods"]
            deltas.append(methods["amr"]["stress_err_pct"] - methods[chosen]["stress_err_pct"])
            with np.load(out / "labels" / f"{key}.npz") as lab:
                for kind, method in (("amr", "amr"), ("selected", chosen)):
                    y = lab[kind]
                    if int(y.sum()) != methods[method]["elements"] - case["original_elements"]:
                        raise ValueError("Mismatch between cell targets and scored mesh.")
                    packed[f"{key}_{kind}"] = y
            budget_deviation.extend(abs(m["elements"] / case["target_elements"] - 1)
                                    for m in methods.values())
    np.savez_compressed(out / "teacher_targets.npz", **packed)
    metrics = ("stress_err_pct", "disp_err_pct", "peak_distance_mm")
    passes = {}
    for design in TEST:
        passes[design] = True
        for load in LOADS:
            case = json.loads((out / "test" / f"{design}_{load}.json").read_text())
            methods = case["methods"]
            budget_deviation.extend(abs(m["elements"] / case["target_elements"] - 1)
                                    for m in methods.values())
            scores = {m: {k: methods[m][k] for k in metrics} for m in ("largest", "amr")}
            for teacher in TEACHERS:
                name = f"learned_{teacher}"
                scores[name] = {k: float(np.mean([methods[f"{name}_{s}"][k] for s in SEEDS]))
                                for k in metrics}
            baseline, learn = scores["amr"], scores["learned_selected"]
            passed = bool(learn["stress_err_pct"] < baseline["stress_err_pct"] and
                          learn["disp_err_pct"] <= baseline["disp_err_pct"] + 1)
            passes[design] &= passed
            tests.append(dict(part=design, load=load, target=case["target_elements"],
                              pass_load=passed, scores=scores))
    report = dict(selected=dict(choices), train_stress_gain_pp_mean=float(np.mean(deltas)),
                  max_budget_error_pct=100 * max(budget_deviation), cases=tests, passes=passes)
    if report["max_budget_error_pct"] > 5:
        raise ValueError("Unmatched target budget.")
    save_json(out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    summarize(cli.parse_args().out)
