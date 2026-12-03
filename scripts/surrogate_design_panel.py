"""S1: frozen independent design geometry and reference computation for issue 29."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.stats import qmc
from meshb.geometry import Circle, Problem
from meshb3d.geometry import Problem3D
from scripts.design_benchmark3d import Candidate
from scripts.linear_data3d import digest, exclusive_output
from scripts.nonlinear_study3d import references, save_json
from scripts.holdout3d import physics, NumericalFailure

OUT = ROOT / "runs/surrogate_design_s1"
DEGREES = (-13, -34)


def parts():
    unit = qmc.Sobol(d=6, scramble=True, seed=290412).random_base2(2)
    coords = qmc.scale(unit, [.62, .30, .09, 1.27, .59, .09], [.82, .40, .145, 1.47, .69, .145])
    return [Candidate(520290+i, (tuple(x[:3]), tuple(x[3:]))) for i, x in enumerate(coords)]


def problem(part):
    plane, tilt = np.deg2rad(DEGREES)
    plate = Problem(holes=[Circle(*xyz) for xyz in part.holes], load_angle=float(plane), seed=part.seed)
    return Problem3D(plate, tilt=float(tilt), seed=part.seed)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def geometry_key(raw):
    return tuple(sorted((c["cx"], c["cy"], c["r"]) for c in raw["layout"]["holes"]))


def check_new_geometry():
    old = list(read(ROOT/"runs/holdout_f1/queries.json").values())
    trained = read(ROOT/"runs/surrogate_s0_verified/models.json")
    old.extend(val["problem"] for val in trained["data"].values())
    from scripts.design_benchmark3d import series
    used = {geometry_key(raw) for raw in old}
    used.update(tuple(sorted(part.holes)) for i in range(3) for part in series(i))
    panel = {tuple(sorted(part.holes)) for part in parts()}
    if len(panel) != 4 or panel & used:
        raise ValueError("Physical geometry appeared in a previous training, evaluation or D1 panel")


def run_reference(part, out):
    dest = out/"refs"/str(part.seed)
    prob = problem(part)
    with exclusive_output(dest):
        config = dict(problem=json.loads(prob.to_json()), protocol=digest(OUT/"protocol.md"),
                      source=digest(Path(__file__)))
        path = dest/"reference.json"
        record = read(path) if path.exists() else dict(config=config, solves={})
        if config != record["config"]:
            raise ValueError("Archived reference configuration has changed")
        if record.get("complete"):
            return
        start = perf_counter()
        try:
            np.random.seed(0)
            physics(references, prob, record, path)
            record["valid"] = record["decision"]["passed"]
        except NumericalFailure as exc:
            record.update(valid=False, failure=str(exc))
        record.update(complete=True, wall_seconds=perf_counter()-start)
        save_json(path, record)
        print(f"{part.seed} reference valid={record['valid']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seed", type=int, choices=[p.seed for p in parts()])
    args = parser.parse_args()
    if not args.references:
        parser.print_help()
    else:
        check_new_geometry()
        for part in parts():
            if args.seed is None or args.seed == part.seed:
                run_reference(part, args.out)
