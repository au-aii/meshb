"""Train the metric model and score real isotropic and anisotropic BAMG meshes."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gmsh
import numpy as np
import scipy
import torch

from meshb import anisotropy, evaluator, fem, raster, sizing
from meshb.geometry import Problem, sample_problem
from meshb.model import UNet, masked_centered_mse


TRAIN = range(2000, 2032)
TEST = range(510800, 510808)
SEEDS = (0, 1, 2)
BUDGET = 1200
METHODS = ("isotropic", "anisotropic")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_rotation():
    results = []
    for direction, long_axis in [(1, 1), (-1, 0)]:
        fields = np.zeros((3, sizing.NY, sizing.NX))
        fields[1] = direction * math.log(3)
        p, t, trials = anisotropy.at_budget(Problem(), fields, BUDGET)
        centers = p[t].mean(axis=1)
        interior = (centers[:, 0] > .3) & (centers[:, 0] < 1.7) & (centers[:, 1] > .2) & (centers[:, 1] < .8)
        ratio, axis = anisotropy.triangle_shapes(p, t[interior])
        alignment = float(np.median(abs(axis[:, long_axis])))
        aspect = float(np.median(ratio))
        if alignment < .9 or aspect < 2:
            raise ValueError(f"Constant metric rotation failed: {alignment=}, {aspect=}")
        results.append(dict(long_axis=long_axis, alignment=alignment, median_aspect=aspect, trials=trials))
    return results


def train(x, y, seed, output):
    torch.manual_seed(seed)
    model = UNet(base=8, depth=2, outputs=3).to(x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    order = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(40):
        total = 0.
        for indices in torch.randperm(len(x), generator=order).split(8):
            xb, yb = x[indices], y[indices]
            mask = xb[:, 0]
            pred = model(xb)
            size_loss = masked_centered_mse(pred[:, 0], yb[:, 0], mask)
            direction_loss = ((pred[:, 1:] - yb[:, 1:]).square() * mask[:, None]).sum() / (2 * mask.sum())
            loss = size_loss + direction_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        losses.append(total / len(x))
    weights = output / f"weights_seed{seed}.npz"
    np.savez_compressed(weights, **{key: val.detach().cpu().numpy() for key, val in model.state_dict().items()})
    return model.eval(), dict(seed=seed, losses=losses, weights=weights.name,
                              weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest())


def run_case(problem, reference, prediction, method, plot_path=None):
    fields = prediction.copy()
    if method == "isotropic":
        fields[1:] = 0
    p, t, trials = anisotropy.at_budget(problem, fields, BUDGET)
    sol = fem.solve(problem, p, t)
    scores = evaluator.score(sol, reference)
    ratio, _ = anisotropy.triangle_shapes(p, t)
    if plot_path is not None:
        np.savez_compressed(plot_path, p=p, t=t)
    return dict(**asdict(scores), energy=sol.energy, qoi=sol.qoi, trials=trials,
                triangle_aspect_median=float(np.median(ratio)),
                triangle_aspect_p90=float(np.quantile(ratio, .9)))


def assess(cases):
    decisions = []
    for seed in SEEDS:
        rows = [c for c in cases if c["model_seed"] == seed]
        if [c["problem_seed"] for c in rows] != list(TEST):
            raise ValueError("Incomplete test group")
        means = {m: {key: float(np.mean([c[m][key] for c in rows])) for key in ("qoi_err", "energy_err")}
                 for m in METHODS}
        gain = 1 - means["anisotropic"]["qoi_err"] / means["isotropic"]["qoi_err"]
        energy_change = means["anisotropic"]["energy_err"] / means["isotropic"]["energy_err"] - 1
        in_budget = all(abs(c[m]["n_elem"] - BUDGET) <= .05 * BUDGET for c in rows for m in METHODS)
        decisions.append(dict(seed=seed, means=means, qoi_gain=gain, energy_change=energy_change,
                              within_budget=in_budget, passes=(gain >= .05 and energy_change <= .02 and in_budget)))
    return dict(seeds=decisions, adopted=all(r["passes"] for r in decisions))


def run(output, device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    results = output / "results.json"
    with results.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    data = dict(device=str(device), versions=dict(python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, gmsh=gmsh.__version__),
                training_seeds=list(TRAIN), test_seeds=list(TEST), rotation=validate_rotation(),
                models=[], references={}, cases=[])
    print("Preparing coarse stress teachers", flush=True)
    inputs, labels = [], []
    for seed in TRAIN:
        prob = sample_problem(seed)
        inputs.append(raster.encode(prob))
        labels.append(anisotropy.teacher(prob))
    x = torch.tensor(np.stack(inputs), device=device, dtype=torch.float32)
    y = torch.tensor(np.stack(labels), device=device, dtype=torch.float32)
    data["labels_sha256"] = hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()
    save(results, data)
    refs = {}
    for sample in TEST:
        prob = sample_problem(sample)
        refs[sample] = evaluator.reference(prob, sizing.heuristic_field(prob), 20000)
        data["references"][sample] = asdict(refs[sample])
    for seed in SEEDS:
        print(f"Training and scoring seed {seed}", flush=True)
        model, record = train(x, y, seed, output)
        data["models"].append(record)
        for sample in TEST:
            prob = sample_problem(sample)
            with torch.no_grad():
                pred = model(torch.tensor(raster.encode(prob)[None], device=device))[0].cpu().numpy()
            mask = sizing.domain_mask(prob)
            predicted_ratio = np.exp(np.minimum(np.hypot(pred[1], pred[2]), math.log(anisotropy.MAX_RATIO)))
            case = dict(model_seed=seed, problem_seed=sample, problem=json.loads(prob.to_json()),
                        target_ratio_median=float(np.median(predicted_ratio[mask])),
                        target_ratio_p90=float(np.quantile(predicted_ratio[mask], .9)))
            for method in METHODS:
                mesh_path = output / f"mesh_{method}.npz" if seed == 0 and sample == TEST.start else None
                case[method] = run_case(prob, refs[sample], pred, method, mesh_path)
            data["cases"].append(case)
            save(results, data)
    data["assessment"] = assess(data["cases"])
    save(results, data)
    print(json.dumps(data["assessment"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run(args.output, args.device)
