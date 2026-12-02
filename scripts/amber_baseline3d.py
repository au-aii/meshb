"""Run the public AMBER implementation in its isolated environment on exported meshb cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["WANDB_MODE"] = "disabled"
UPSTREAM = "92ec0e40a94a10632b77b2c4718daec0828ed3d1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def run(args):
    src = args.upstream.resolve()
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM or subprocess.run(["git", "-C", str(src), "diff", "--quiet", "HEAD", "--", "src", "config"]).returncode:
        raise ValueError("Unexpected upstream source")
    sys.path.insert(0, str(src))
    from hydra import compose, initialize_config_dir
    import lightning as L
    import numpy as np
    import torch
    from src.algorithm import create_algorithm
    from src.algorithm.dataloader import get_dataloader
    from src.algorithm.dataloader.amber_data import AmberData
    from src.algorithm.dataloader.source_data import SourceData
    from src.tasks.dataset_preparator import DatasetPreparator
    from src.tasks.domains.extended_mesh_tet1 import ExtendedMeshTet1
    from src.tasks.domains.gmsh_util import geom_fn_from_file
    from src.tasks.domains.mesh_wrapper import MeshWrapper
    from src.tasks.features.feature_provider import FeatureProvider

    class Loads(FeatureProvider):
        def __init__(self, problem):
            super().__init__(observation_features={"vertex": ["fixed", "loaded", "tx", "ty", "tz", "rim1", "rim2"], "element": []})
            self.problem = problem

        def _get_vertex_features(self, wrapped_mesh, observation_feature_names):
            x, y, _ = wrapped_mesh.mesh.p
            layout = self.problem["layout"]
            a, b = layout["load_angle"], self.problem["tilt"]
            tr = (np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b))
            holes = [np.hypot(x-h["cx"], y-h["cy"])-h["r"] for h in layout["holes"]]
            return np.column_stack([np.isclose(x, 0), np.isclose(x, 2),
                                    *(np.full_like(x, v) for v in tr), *holes])

    def mesh_from(path, geometry):
        with np.load(path, allow_pickle=False) as arrays:
            mesh = ExtendedMeshTet1(np.ascontiguousarray(arrays["points"].T), np.ascontiguousarray(arrays["cells"].T))
        mesh.geom_fn = geometry
        return MeshWrapper(mesh)

    def read_input(folder, role):
        row = json.loads((folder/"input.json").read_text())
        expected = {"initial.npz","part.step"} | ({"expert.npz"} if role == "training" else set())
        if (set(row["files"]) != expected or row["config"]["role"] != role
                or any(sha(folder/k) != h for k,h in row["files"].items())):
            raise ValueError("Incorrect mesh inputs: " + str(folder))
        geometry = geom_fn_from_file(str((folder/"part.step").resolve()))
        initial = mesh_from(folder/"initial.npz", geometry)
        expert = mesh_from(folder/"expert.npz", geometry) if role == "training" else None
        return SourceData(expert, initial, Loads(row["config"]["problem"])), initial

    class Preparator(DatasetPreparator):
        def _prepare_source_and_mesh(self, data_idx, dataset_mode):
            # The logger needs one sample with a label. It comes from training and never selects a checkpoint.
            return read_input(training[data_idx if dataset_mode == "train" else 0], "training")

    training = sorted(p.parent for p in (args.data/"train").glob("*/input.json"))
    if not training:
        raise ValueError("No training problems")
    L.seed_everything(args.seed, workers=True)
    torch.set_num_threads(2)
    overrides = ["hydra/sweeper=basic", "task=beam", "algorithm=amber", "exp_name=meshb",
                 "algorithm.plotting.sample_idxs=[]", "logger.wandb.enabled=false",
                 "algorithm.dataloader.batch_size=42000", f"algorithm.dataloader.steps_per_epoch={args.steps}",
                 f"algorithm.dataloader.new_samples_per_epoch={min(4,args.steps)}",
                 f"task.num_data_points.train={len(training)}", "task.num_data_points.val=1"]
    overrides += [f"task.features.vertex.{axis}_position=true" for axis in "xyz"]
    with initialize_config_dir(config_dir=str(src/"config"), version_base=None):
        cfg = compose(config_name="training_config", overrides=overrides)
    prep = Preparator(cfg.algorithm, cfg.task)
    ds = prep.get_dataset("train")
    model = create_algorithm(cfg.algorithm, ds)
    output = args.out / ("seed" + str(args.seed))
    output.mkdir(parents=True, exist_ok=True)
    weights, manifest = output/"model.pt", output/"training.json"
    settings = dict(commit=commit, adapter=sha(Path(__file__)), training={p.name:sha(p/"input.json") for p in training},
                    seed=args.seed, epochs=args.epochs, steps=args.steps, device=args.device, torch=str(torch.__version__),
                    overrides=overrides)
    if manifest.exists():
        report = json.loads(manifest.read_text())
        if report["settings"] != settings or sha(weights) != report["model_hash"]:
            raise ValueError("Changed AMBER model or inputs")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    else:
        train_dl = get_dataloader(cfg.algorithm, ds, is_train=True)
        metric_dl = get_dataloader(cfg.algorithm, prep.get_dataset("val"), is_train=False)
        trainer = L.Trainer(accelerator=args.device, devices=1, logger=False, enable_checkpointing=False,
                            enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=1,
                            check_val_every_n_epoch=args.epochs+1, max_epochs=args.epochs)
        start = time.perf_counter()
        trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=metric_dl)
        elapsed = time.perf_counter()-start
        torch.save(model.cpu().state_dict(), weights)
        report = dict(settings=settings, model_hash=sha(weights), training_seconds=elapsed,
                      optimizer_steps=trainer.global_step, online_examples=len(ds.data)-len(training))
        if report["optimizer_steps"] != args.epochs*args.steps or report["online_examples"] == 0:
            raise ValueError("Incomplete optimization or no successful AMBER replay")
        save(manifest, report)
    model.to("cuda" if args.device == "gpu" else "cpu").eval()
    training_ids = {key.name.split("_")[0] for key in training}
    for folder in sorted(p.parent for p in (args.data/"query").glob("*/input.json")):
        if folder.name.split("_")[0] in training_ids:
            raise ValueError("Training/query overlap")
        pred_file, record_file = output/(folder.name+".npz"), output/(folder.name+".json")
        input_hash = sha(folder/"input.json")
        if record_file.exists():
            old = json.loads(record_file.read_text())
            if old["input_hash"] != input_hash or old["model_hash"] != report["model_hash"]:
                raise ValueError("Stale evaluation")
            if old["valid"] and sha(pred_file) != old["mesh_hash"]:
                raise ValueError("Changed prediction mesh")
            continue
        start = time.perf_counter()
        source, initial = read_input(folder, "query")
        data = AmberData(mesh=initial, source_data=source, **prep._data_init_kwargs)
        record = dict(input_hash=input_hash, model_hash=report["model_hash"], elements=[], valid=False)
        try:
            for depth in range(model.inference_steps):
                # The public observation getter constructs expert labels, which are unavailable for queries.
                data.observation = data._get_observation_graph()
                damping = 1.
                final = depth == model.inference_steps-1
                for attempt in range(5 if final else 1):
                    model.sizing_field_damping.last_step_damping = damping
                    predicted = model._inference_step(data)
                    if not predicted.refinement_okay:
                        raise ValueError("AMBER failed to remesh")
                    mesh = predicted.output_mesh
                    count = mesh.nelements
                    record["elements"].append([depth, attempt, count])
                    if not final or abs(count-5000)<=250:
                        break
                    damping *= (count/5000)**(1/3)
                if final and abs(count-5000)>250:
                    raise ValueError("Missed final element budget")
                data = AmberData.from_reference(reference=data, new_mesh=mesh)
            np.savez_compressed(pred_file, points=mesh.mesh.p.T, cells=mesh.mesh.t.T)
            record.update(valid=True, mesh_hash=sha(pred_file))
        except (ValueError, RuntimeError) as exc:
            record["failure"] = str(exc)
        record["seconds"] = time.perf_counter()-start
        save(record_file, record)
        print(folder.name, record, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int, choices=range(3))
    p.add_argument("--device", choices=("cpu","gpu"), default="gpu")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps", type=int, default=32)
    run(p.parse_args())

