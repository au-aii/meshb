"""Generate paired FEM teachers for #43. Run as python -m scripts.spatial_observation_data."""
import json
from pathlib import Path
from time import perf_counter

import gmsh
import numpy as np

from scripts.intervention_pilot import ACTIONS, SIDES, normal, plate_mesh, solve_material

OUT = Path(__file__).resolve().parents[1] / "runs/spatial_observation"
LAYOUTS = ("uniform", "left", "right")
TRAIN = tuple(range(100, 132))
TEST = tuple(range(500000, 500012))
FEATURES = ("left_peak_MPa", "right_peak_MPa", "left_strain", "right_strain",
            "free_displacement_mm", "pad_force_N")


def budget_mesh(centers, radius):
    size = 1.5
    below = None
    for _ in range(8):
        points, triangles = plate_mesh(centers, radius, size)
        if abs(len(triangles) - 5000) <= 250:
            return points, triangles
        if len(triangles) < 5000 and (below is None or len(triangles) > len(below[1])):
            below = points, triangles
        size *= np.sqrt(len(triangles) / 5000)
    if below is None:
        raise ValueError("No mesh below budget")
    # An integer change in the circular boundary segmentation can skip the whole band.
    points, triangles = below
    edges = points[triangles[:, 1:]] - points[triangles[:, :1]]
    twice_area = edges[:, 0, 0]*edges[:, 1, 1] - edges[:, 0, 1]*edges[:, 1, 0]
    count = (5000 - len(triangles)) // 2
    chosen = np.argsort(twice_area, kind="stable")[-count:]
    keep = np.ones(len(triangles), dtype=bool)
    keep[chosen] = False
    corners = triangles[chosen]
    mids = np.arange(len(points), len(points) + len(chosen))
    split = [np.column_stack((corners[:, i], corners[:, (i+1) % 3], mids)) for i in range(3)]
    return np.vstack([points, points[corners].mean(axis=1)]), np.vstack([triangles[keep], *split])


def pull_toward_hole(points, center, radius):
    offset = points - center
    dist = np.linalg.norm(offset, axis=1)
    layer = np.clip((dist - radius) / 8, 0, 1)
    shift = 0.55 * 8 * layer * (1 - layer)**2
    return points - offset * (shift / np.maximum(dist, 1.e-12))[:, None]


def solve(mesh, centers, radius, observing, *, future_action="future"):
    actions = {k: ACTIONS[k] for k in (("center", "probe", "future") if observing else ("future",))}
    actions["future"] = ACTIONS[future_action]
    rows = []
    for side in SIDES:
        fields = solve_material(*mesh, centers, radius, side, actions=actions, measure_fields=True)
        future = fields["future"]
        row = dict(response=[*future["peak_MPa"], *future["hole_strain"], future["free_mm"],
                             float(np.linalg.norm(future["force_N"]))])
        if observing:
            row.update(center=normal(fields["center"]), probe=normal(fields["probe"]))
        rows.append(row)
    return rows


def case(seed):
    rng = np.random.default_rng(seed)
    x, y, radius = rng.uniform([28, 32, 5.5], [31, 35, 6.5])
    centers = np.array([[x, y], [100-x, y]])
    start = perf_counter()
    points, triangles = budget_mesh(centers, radius)
    layouts = [solve((points, triangles), centers, radius, True)]
    for center in centers:
        moved = pull_toward_hole(points, center, radius)
        layouts.append(solve((moved, triangles), centers, radius, False))
    bank_s = perf_counter() - start
    start = perf_counter()
    reference_mesh = plate_mesh(centers, radius, .72)
    truth = solve(reference_mesh, centers, radius, True)
    ref_s = perf_counter() - start
    obs_center = np.mean([t["center"] for t in truth]) * rng.uniform(.99, 1.01)
    probe_noise = rng.uniform(.99, 1.01)
    row = dict(seed=seed, xy_radius=[x, y, radius], elements=len(triangles),
               reference_elements=len(reference_mesh[1]), centers_observed_N=float(obs_center),
               probes_observed_N=[t["probe"]*probe_noise for t in truth],
               reference=truth, layouts=layouts, bank_seconds=bank_s, reference_seconds=ref_s)
    if seed in TEST[:4]:
        start = perf_counter()
        refined = plate_mesh(centers, radius, .55)
        row.update(finer=solve(refined, centers, radius, False), finer_elements=len(refined[1]),
                   finer_seconds=perf_counter()-start)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        cases = []
        for seed in (*TRAIN, *TEST):
            cases.append(case(seed))
            print(seed, cases[-1]["elements"], flush=True)
    finally:
        gmsh.finalize()
    (OUT/"fem.json").write_text(json.dumps(dict(features=FEATURES, layouts=LAYOUTS, cases=cases),
                                          allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
