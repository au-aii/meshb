"""Independent post-pilot test of whether a selectable mesh is needed under reversed loads."""
import json
from time import perf_counter

import gmsh
import numpy as np

from scripts.spatial_observation import LAYOUTS, OUT, interval, targets
from scripts.spatial_observation_data import budget_mesh, plate_mesh, pull_toward_hole, solve


def evaluate(seed):
    x, y, r = np.random.default_rng(seed).uniform([28, 32, 5.5], [31, 35, 6.5])
    centers = np.array([[x, y], [100-x, y]])
    points, tri = budget_mesh(centers, r)
    ref = plate_mesh(centers, r, .72)
    layouts = [(p, tri) for p in (points, *(pull_toward_hole(points, c, r) for c in centers))]
    scores, hot = [], []
    for action in ("future", "mirror"):
        truth = np.array([s["response"] for s in solve(ref, centers, r, False, future_action=action)])
        bank = np.array([[s["response"] for s in solve(mesh, centers, r, False, future_action=action)]
                         for mesh in layouts])
        scores.append([targets(bank[:, i], t).mean(axis=1).tolist() for i, t in enumerate(truth)])
        hot.append(truth[:, :2].argmax(axis=1).tolist())
    return dict(seed=seed, elements=len(tri), scores=scores, hot=hot)


def main():
    start = perf_counter()
    fixed = LAYOUTS.index(json.loads((OUT/"results.json").read_text())["best_fixed"])
    if fixed == 0:
        raise ValueError("The initially selected layout must be lateral for the reversal rule")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        cases = [evaluate(seed) for seed in range(500012, 500024)]
    finally:
        gmsh.finalize()
    s = np.array([c["scores"] for c in cases])  # shape, action, material side, layout
    hot = np.array([c["hot"] for c in cases])
    best = s.argmin(axis=-1)
    pooled = s.mean(axis=(0, 2)).argmin(axis=1)
    load_only = np.stack([s[:, a, :, layout] for a, layout in enumerate(pooled)], axis=1)
    gains = (load_only - s.min(axis=-1)).mean(axis=(1, 2))
    results = dict(cases=cases, best_layout_switch=float(np.mean(best[:, 0] != best[:, 1])),
                   critical_hole_switch=float(np.mean(hot[:, 0] != hot[:, 1])),
                   original_fixed=float(s[..., fixed].mean()),
                   reflected_rule=float((s[:, 0, :, fixed].mean()+s[:, 1, :, 3-fixed].mean())/2),
                   hindsight_load_only_layouts=[LAYOUTS[i] for i in pooled],
                   hindsight_load_only=float(load_only.mean()), hindsight=float(s.min(axis=-1).mean()),
                   individual_headroom=interval(gains), seconds=perf_counter()-start)
    (OUT/"reversal.json").write_text(json.dumps(results, indent=1, allow_nan=False)+"\n")
    print({k: v for k, v in results.items() if k != "cases"})


if __name__ == "__main__":
    main()
