"""Evaluate the same frozen 2D sizing predictions at three element budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meshb.evaluator import Reference, amr, run, score
from meshb.geometry import Problem
from meshb.sizing import heuristic_field, normalize, uniform_field

OUT = ROOT / "runs/budget_transfer"
BUDGETS = (800, 2000, 5000)
FAMILIES = ("test", "ood")
METHODS = ("uniform", "heuristic", "amr", "model0", "model1", "model2")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(args):
    import torch
    from scripts.evaluate import load_model
    torch.set_num_threads(1)
    fields, sources = {}, {}
    for seed in range(3):
        folder = args.weights / f"unet16_search_s{seed}"
        model, config = load_model(folder)
        assert config["seed"] == seed and not config.get("drop_load")
        sources[f"model{seed}"] = sha(folder / "model.pt")
        for family in FAMILIES:
            path = args.data / f"{family}.npz"
            with np.load(path) as data, torch.inference_mode():
                fields[f"{family}{seed}"] = model(torch.from_numpy(data["x"])).numpy()
            sources[family] = sha(path)
    fields["sources"] = np.array(json.dumps(sources, sort_keys=True))
    with args.predictions.open("xb") as stream:
        np.savez_compressed(stream, **fields)


def solve_case(job):
    family, index, problem, ref, fields = job
    prob = Problem.from_dict(problem)
    reference = Reference(**ref)
    rows = []
    for budget in BUDGETS:
        solutions = [run(prob, uniform_field(prob), budget), run(prob, heuristic_field(prob), budget),
                     amr(prob, budget, iters=6)[1]]
        solutions.extend(run(prob, field, budget) for field in fields)
        scores = {k: score(s, reference).as_dict() for k,s in zip(METHODS, solutions)}
        rows.append(dict(split=family, index=index, budget=budget, scores=scores))
    return rows


def summary(rows):
    groups = []
    for split in FAMILIES:
        for budget in BUDGETS:
            cases = [r["scores"] for r in rows if r["split"] == split and r["budget"] == budget]
            assert len(cases) == (50 if split == "test" else 40)
            outside = {k: sum(abs(s[k]["n_elem"] - budget) > .05 * budget for s in cases) for k in METHODS}
            group = dict(split=split, budget=budget, n=len(cases), outside_budget=outside)
            for metric in ("qoi_err", "energy_err"):
                means = {m: float(np.mean([s[m][metric] for s in cases])) for m in METHODS}
                model = float(np.mean([means[f"model{i}"] for i in range(3)]))
                gain = means["uniform"] - model
                denom = means["uniform"] - means["amr"]
                group[metric] = dict(means=means, model=model, model_gain_pp=100*gain,
                                     gap_closed=(gain/denom if denom > 0 else None),
                                     model_minus_heuristic_pp=100*(model-means["heuristic"]))
            groups.append(group)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", type=Path, help="freeze predictions from three E10 checkpoints")
    parser.add_argument("--predictions", type=Path, default=OUT/"predictions.npz")
    parser.add_argument("--output", type=Path, default=OUT/"results.json")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.weights:
        freeze(args)
    jobs = []
    with np.load(args.predictions) as frozen:
        sources = json.loads(str(frozen["sources"]))
        for split in FAMILIES:
            path = args.data / f"{split}.npz"
            assert sources[split] == sha(path)
            with np.load(path) as data:
                meta = json.loads(str(data["meta"]))
                masks = data["mask"]
                preds = [frozen[f"{split}{s}"] for s in range(3)]
                for i, case in enumerate(meta):
                    fields = [normalize(p[i].astype(np.float64), masks[i]) for p in preds]
                    jobs.append((split, i, case["problem"], case["ref"], fields))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(solve_case, jobs)):
            rows.extend(result)
            if (i+1) % 10 == 0:
                print(f"{i+1}/{len(jobs)} geometries", flush=True)
    groups = summary(rows)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(dict(sources=sources, groups=groups, cases=rows), out, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    for g in groups:
        print(g["split"], g["budget"], g["qoi_err"]["model_gain_pp"], g["outside_budget"])


if __name__ == "__main__":
    main()
