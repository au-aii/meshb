"""Generate the four material hypotheses, independent measurements, and target strains for #45."""
import json
from pathlib import Path
from time import perf_counter

import gmsh
import numpy as np
import scipy

from scripts.intervention_pilot import ACTIONS, normal, plate_mesh, solve_material
from scripts.spatial_observation_data import budget_mesh

OUT = Path(__file__).resolve().parents[1] / "runs/active_probe"
TRAIN = tuple(range(200, 232))
TEST = tuple(range(500100, 500124))
STATES = ("homogeneous", "L", "R", "LR")
PUSH = {"center": ACTIONS["center"], "left": ACTIONS["probe"], "right": (71, 0, -1),
        "future": ACTIONS["future"]}


def simulate(mesh, centers, radius):
    force, strain = [], []
    for state in STATES:
        fields = solve_material(*mesh, centers, radius, state, actions=PUSH)
        force.append([normal(fields[k]) for k in ("center", "left", "right")])
        strain.append(fields["future"]["hole_strain"])
    return dict(force=force, strain=strain, elements=len(mesh[1]))


def case(seed):
    x, yl, yr, radius = np.random.default_rng(seed).uniform([27, 22, 22, 5.5], [32, 35, 35, 6.5])
    centers = np.array([[x, yl], [100-x, yr]])
    record = dict(seed=seed, geometry=[x, yl, yr, radius])
    for key in ("coarse", "fine", "finer") if seed in TEST[:4] else ("coarse", "fine"):
        start = perf_counter()
        mesh = budget_mesh(centers, radius) if key == "coarse" else plate_mesh(
            centers, radius, .72 if key == "fine" else .55)
        record[key] = simulate(mesh, centers, radius)
        record[key]["seconds"] = perf_counter()-start
    return record


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        rows = []
        for seed in TRAIN + TEST:
            rows.append(case(seed))
            print(seed, rows[-1]["coarse"]["elements"], flush=True)
    finally:
        gmsh.finalize()
    data = dict(states=STATES, force_columns=["center", "left", "right"], strain_columns=["left", "right"],
                versions=dict(gmsh=gmsh.__version__, numpy=np.__version__, scipy=scipy.__version__), shapes=rows)
    (OUT/"fem.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    main()
