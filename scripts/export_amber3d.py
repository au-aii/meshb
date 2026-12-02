"""Export meshb teacher meshes and geometry-only inference inputs for the AMBER runtime."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gmsh
import numpy as np

from meshb3d.geometry import Problem3D
from meshb3d.mesher import mesh_problem3d
from meshb3d.sizing import mesh_at_budget3d
from scripts.linear_data3d import digest, exclusive_output
from scripts.benchmark_solver3d import save_json
from scripts.transfer_model3d import load_cases


def export_case(folder, case, training):
    prob = case["prob"]
    with exclusive_output(folder):
        path = folder / "input.json"
        config = dict(problem=json.loads(prob.to_json()), role="training" if training else "query",
                      source=digest(Path(__file__)), label=case.get("label_hash"), initial_edge=.18)
        if path.exists():
            row = json.loads(path.read_text())
            if row["config"] != config or any(digest(folder / k) != h for k, h in row["files"].items()):
                raise ValueError("Changed AMBER inputs: " + str(folder))
            return
        np.random.seed(0)
        start = time.perf_counter()
        p, t = mesh_problem3d(prob, lambda x, y, z: config["initial_edge"])
        np.savez_compressed(folder / "initial.npz", points=p, cells=t)
        gmsh.write(str((folder / "part.step").resolve()))
        geometry_seconds = time.perf_counter() - start
        files = ["initial.npz", "part.step"]
        if training:
            np.random.seed(0)
            p, t = mesh_at_budget3d(prob, case["labels"]["improved"], 5000)
            np.savez_compressed(folder / "expert.npz", points=p, cells=t)
            files.append("expert.npz")
        save_json(path, dict(config=config, geometry_export_seconds=geometry_seconds, files={k: digest(folder / k) for k in files}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("runs/nonlinear_transfer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, nargs="*")
    parser.add_argument("--round-dir", type=Path)
    parser.add_argument("--queries", type=Path, help="JSON mapping case ID to geometry/load only")
    args = parser.parse_args()
    train = load_cases(args.data, args.train or [], training=True, round_dir=args.round_dir)
    for key, case in train.items():
        if case["valid"]:
            export_case(args.out / "train" / key, case, True)
    if args.queries:
        items = json.loads(args.queries.read_text())
        for key, raw in items.items():
            prob = Problem3D.from_dict(raw)
            if key.split("_")[0] != str(prob.seed) or not all(part.isdigit() for part in key.split("_")):
                raise ValueError("Invalid query ID")
            if (args.train and prob.seed in args.train) or (args.out / "train" / key).exists():
                raise ValueError("Training/query overlap")
            export_case(args.out / "query" / key, dict(prob=prob), False)

