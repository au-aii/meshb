"""Fit angular harmonics to coarse FEM sizing rules and evaluate unseen directions."""

import argparse
import hashlib
import json
import math
import os
import platform
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import rod_mesh
import rod_study as rod


OUT = rod.ROOT / "runs/rod_learned"
TRAIN = (0, 30, 60, 90, 120, 150)
TEST = (22.5, 67.5)
METHODS = ("uniform", "adaptive", "learned", "linear_adaptive")
SEED = 0


def features(angles):
    radians = 2 * np.deg2rad(angles)
    return np.column_stack((np.ones_like(radians), np.cos(radians), np.sin(radians)))


@dataclass
class Lattice:
    axes: tuple

    @classmethod
    def from_coarse_mesh(cls, p, t):
        # Match the teacher's interpolation lattice so angular fitting does not
        # introduce an additional spatial downsampling step.
        xyz = p[t]
        volumes = abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])) / 6
        span = np.ptp(p, axis=0)
        pitch = max(0.5 * np.cbrt(6 * np.median(volumes)), max(span) / 96)
        cells = np.maximum(1, np.ceil(span / pitch).astype(int))
        return cls(tuple(np.linspace(lo, hi, n + 1) for lo, hi, n
                         in zip(p.min(axis=0), p.max(axis=0), cells)))

    def sample(self, rule):
        return np.fromiter((rule(*point) for point in product(*self.axes)), dtype=float)

    def interpolator(self, values):
        shape = tuple(map(len, self.axes))
        grid = values.reshape(shape)
        nx, ny, nz = (n-1 for n in shape)
        x0, y0, z0 = (float(a[0]) for a in self.axes)
        sx, sy, sz = ((len(a)-1) / float(a[-1]-a[0]) for a in self.axes)

        def size(x, y, z):
            gx = min(nx, max(0., (x-x0)*sx))
            gy = min(ny, max(0., (y-y0)*sy))
            gz = min(nz, max(0., (z-z0)*sz))
            i, j, k = min(int(gx), nx-1), min(int(gy), ny-1), min(int(gz), nz-1)
            a, b, c = gx-i, gy-j, gz-k
            left = (1-b)*((1-c)*grid[i,j,k] + c*grid[i,j,k+1])
            left += b*((1-c)*grid[i,j+1,k] + c*grid[i,j+1,k+1])
            right = (1-b)*((1-c)*grid[i+1,j,k] + c*grid[i+1,j,k+1])
            right += b*((1-c)*grid[i+1,j+1,k] + c*grid[i+1,j+1,k+1])
            return float((1-a)*left + a*right)

        return size


def fit(targets):
    coeff, _, rank, _ = np.linalg.lstsq(features(TRAIN), targets, rcond=None)
    if rank != 3 or not np.isfinite(coeff).all():
        raise ValueError("Invalid angular regression")
    return coeff


def predict(model, angle):
    lattice, coeff = model
    values = (features([angle]) @ coeff)[0]
    return lattice.interpolator(np.clip(values, 0.6, 1.3))


def seeded_solve(p, t, angle, return_u=False):
    # The frozen AMG solver uses NumPy's legacy RNG for its initial vector.
    np.random.seed(SEED)
    return rod.solve(p, t, angle, return_u)


def coarse_mesh():
    return rod.mesh(rod.CAD, 4.0, "uniform")


def mesh_hash(p, t):
    digest = hashlib.sha256()
    for arr in (p, t):
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def train():
    start = perf_counter()
    (p, t), mesh_s = rod.timed(coarse_mesh)
    lattice = Lattice.from_coarse_mesh(p, t)
    targets, rows = [], []
    for angle in TRAIN:
        (_, u), solve_s = rod.timed(seeded_solve, p, t, angle, True)
        rule, build_s = rod.timed(rod.build_size_rule, p, t, u)
        sample, sample_s = rod.timed(lattice.sample, rule)
        targets.append(sample)
        rows.append(dict(angle=angle, solve_s=solve_s, rule_s=build_s, sample_s=sample_s))
    targets = np.stack(targets)
    teacher_done = perf_counter()
    coeff = fit(targets)
    fit_done = perf_counter()
    info = dict(elements=len(t), nodes=len(p), mesh_sha256=mesh_hash(p, t),
                coarse_mesh_s=mesh_s, teachers=rows, teacher_generation_s=teacher_done-start,
                fit_s=fit_done-teacher_done, prep_s=fit_done-start,
                lattice_shape=list(map(len, lattice.axes)),
                bounds_mm=[[float(a[0]), float(a[-1])] for a in lattice.axes],
                train_rmse_unclipped=np.sqrt(np.mean((features(TRAIN) @ coeff - targets)**2, axis=1)).tolist(),
                coefficients_sha256=hashlib.sha256(coeff.tobytes()).hexdigest())
    return (lattice, coeff), info


def prepare_linear():
    start = perf_counter()
    (p, t), mesh_s = rod.timed(coarse_mesh)
    (_, ux), x_s = rod.timed(seeded_solve, p, t, 0, True)
    (_, uy), y_s = rod.timed(seeded_solve, p, t, 90, True)
    end = perf_counter()
    info = dict(elements=len(t), nodes=len(p), mesh_sha256=mesh_hash(p, t),
                coarse_mesh_s=mesh_s, solve_0_s=x_s, solve_90_s=y_s, prep_s=end-start)
    return (p, t, ux, uy), info


def linear_rule(basis, angle):
    p, t, ux, uy = basis
    theta = np.deg2rad(angle)
    return rod.build_size_rule(p, t, np.cos(theta)*ux + np.sin(theta)*uy)


def numeric_trials(trials):
    rows = []
    for trial in trials:
        row = {k: trial[k] for k in ("h", "seconds", "elements") if k in trial}
        if "error" in trial:
            row["error"] = "gmsh_plc_error"
        rows.append(row)
    return rows


def query(angle, budget, method, model=None, basis=None):
    start = perf_counter()
    row = dict(angle=angle, budget=budget, method=method, stage="sizing")
    coarse = None
    try:
        rule = "uniform"
        if method == "adaptive":
            (p, t), row["coarse_mesh_s"] = rod.timed(coarse_mesh)
            coarse = (p, t)
            row["coarse_elements"] = len(t)
            (_, u), row["coarse_solve_s"] = rod.timed(seeded_solve, p, t, angle, True)
            rule, row["rule_s"] = rod.timed(rod.build_size_rule, p, t, u)
        elif method == "linear_adaptive":
            rule, row["rule_s"] = rod.timed(linear_rule, basis, angle)
        elif method == "learned":
            rule, row["prediction_s"] = rod.timed(predict, model, angle)
        elif method != "uniform":
            raise ValueError("Unknown sizing method")
        row["stage"] = "budget_mesh"
        (p, t, trials), row["calibration_s"] = rod.timed(rod.budget_mesh, rule, budget)
        if abs(len(t)-budget) > .05*budget:
            raise ValueError("Element budget exceeded")
        row.update(elements=len(t), nodes=len(p), stage="final_fem")
        metrics, row["final_solve_s"] = rod.timed(seeded_solve, p, t, angle)
        row.update(online_s=perf_counter()-start, status="ok", metrics=metrics,
                   mesh_trials=numeric_trials(trials))
        if coarse is not None:
            row["coarse_mesh_sha256"] = mesh_hash(*coarse)
    except Exception as exc:
        row.update(status="failed", error_type=type(exc).__name__, elapsed_s=perf_counter()-start)
    return row


def payback(extra_prep, saving):
    if saving < 0 or (saving == 0 and extra_prep > 0):
        return None
    return max(1, math.ceil(extra_prep/saving)) if saving > 0 else 1


def assess(cases, refs, prep):
    index = {(r["angle"], r["method"]): r for r in cases}
    ref = {r["angle"]: r for r in refs}
    rows, differences = [], []
    for angle in TEST:
        scores = {}
        for method in METHODS:
            row = index[angle, method]
            if row["status"] != "ok" or ref[angle]["status"] != "ok":
                continue
            errors = {q: 100*abs(row["metrics"][q]/ref[angle]["metrics"][q]-1) for q in rod.MEASURES}
            scores[method] = max(errors.values())
            rows.append(dict(angle=angle, method=method, errors_pct=errors, worst_pct=scores[method]))
        if len(scores) == len(METHODS):
            differences.append(dict(angle=angle, uniform_gain_pp=scores["uniform"]-scores["learned"],
                                    learned_minus_adaptive_pp=scores["learned"]-scores["adaptive"],
                                    learned_minus_linear_pp=scores["learned"]-scores["linear_adaptive"]))
    summary = dict(scores=rows, paired_differences=differences, adopted=False, status="incomplete")
    if len(differences) != len(TEST):
        return summary
    times = {m: mean(index[a, m]["online_s"] for a in TEST) for m in METHODS}
    worst = {m: max(r["worst_pct"] for r in rows if r["method"] == m) for m in METHODS}
    recovery = {}
    for m in ("uniform", "adaptive", "linear_adaptive"):
        saving = times[m]-times["learned"]
        extra = prep["learned"]-prep[m]
        recovery[m] = dict(extra_prep_s=extra, mean_saving_per_query_s=saving,
                           queries=payback(extra, saving))
    criteria = dict(uniform_gain=all(d["uniform_gain_pp"] >= 1 for d in differences),
                    adaptive_accuracy=all(d["learned_minus_adaptive_pp"] <= .5 for d in differences),
                    faster_than_adaptive=times["learned"] < times["adaptive"],
                    faster_than_linear=times["learned"] < times["linear_adaptive"])
    summary.update(status="complete", adopted=all(criteria.values()), criteria=criteria,
                   mean_online_s=times, worst_over_angles_pct=worst,
                   worst_over_angles_learned_minus_baseline_pp={m: worst["learned"]-worst[m] for m in recovery},
                   payback=recovery)
    return summary


def provenance():
    scripts = Path(__file__).resolve().parent
    names = ("rod_mesh.py", "rod_solver.py", "rod_adapt.py", "rod_study.py", Path(__file__).name)
    paths = {name: scripts/name for name in names}
    for path in (rod.CAD, OUT/"protocol.md"):
        paths[path.relative_to(rod.ROOT).as_posix()] = path
    return dict(files_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for name, path in paths.items()},
                python=platform.python_version(), os=platform.system(), threads=1,
                numpy_seed=SEED, gmsh_seed=SEED, training_angles=TRAIN, test_angles=TEST,
                versions={n: version(n) for n in ("numpy", "scipy", "scikit-fem", "gmsh", "pyamg")})


def experiment(data):
    np.random.seed(SEED)
    data["stage"] = "training"
    model, data["learned_preparation"] = train()
    data["stage"] = "linear_preparation"
    basis, data["linear_preparation"] = prepare_linear()
    expected_hash = data["learned_preparation"]["mesh_sha256"]
    if data["linear_preparation"]["mesh_sha256"] != expected_hash:
        raise ValueError("Coarse mesh differs between workflows")
    prep = dict(uniform=0., adaptive=0., learned=data["learned_preparation"]["prep_s"],
                linear_adaptive=data["linear_preparation"]["prep_s"])
    data.update(prep_s=prep, cases=[], references=[], stage="held_out")
    for angle, order in zip(TEST, (METHODS, METHODS[::-1])):
        for method in order:
            print(f"{angle} deg, 12000, {method}", flush=True)
            row = query(angle, 12000, method, model, basis)
            if method == "adaptive" and row.get("coarse_mesh_sha256", expected_hash) != expected_hash:
                row.update(status="failed", stage="coarse_mesh_identity")
            data["cases"].append(row)
    for angle in TEST:
        print(f"{angle} deg, 100000, new uniform reference", flush=True)
        data["references"].append(query(angle, 100000, "uniform"))
    data["assessment"] = assess(data["cases"], data["references"], prep)
    data["stage"] = data["assessment"]["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the preregistered CAD experiment")
    if not parser.parse_args().run:
        parser.print_help()
        return
    data = dict(provenance=provenance())
    with (OUT/"results.json").open("x", encoding="utf-8") as out:
        original_seed = rod_mesh._OPTIONS["Mesh.RandomSeed"]
        try:
            rod_mesh._OPTIONS["Mesh.RandomSeed"] = SEED
            experiment(data)
        except Exception as exc:
            data.update(error_type=type(exc).__name__, assessment=dict(status="incomplete", adopted=False))
        finally:
            rod_mesh._OPTIONS["Mesh.RandomSeed"] = original_seed
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
            out.write("\n")
    if data["assessment"]["status"] != "complete":
        raise SystemExit("Incomplete experiment; see results.json")
    print("Adopted:", data["assessment"]["adopted"])


if __name__ == "__main__":
    main()
