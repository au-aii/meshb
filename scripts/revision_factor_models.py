"""Create both paired banks and generate blinded R1 predictions for all models."""
import hashlib
from pathlib import Path

from revision_factor_physics import TRAIN, TEST, activate, arguments, config, file_hash, read

FIXED = "arc0.8_local1.15_bend0.3"


def make_bank(source):
    import numpy as np
    from scripts.bend_teacher3d import bend_fields
    from scripts.transfer_model3d import load_cases
    from scripts.transfer_data3d import select_label

    data = source / "runs" / "nonlinear_transfer"
    bank = load_cases(data, TRAIN, training=True)
    inventory = {}
    for key, item in bank.items():
        if not item["valid"]:
            raise ValueError(f"Invalid training condition {key}")
        folder = data / key
        row = read(folder / "data.json")
        ref = read(folder / "reference.json")
        baseline = row["baseline"][row["strong"]]
        high = ref["solves"][str(ref["ref_levels"][-1])]
        choice = select_label(baseline, row["candidates"], high)
        if choice != row["best"] or len(row["candidates"]) != 12:
            raise ValueError(f"Training label selection differs for {key}")
        labels = item["labels"]
        proposals = dict(bend_fields(item["prob"], labels["amr"], baseline["peak_xyz"]))
        expected = labels["amr"] if choice == "baseline" else proposals[choice]
        if not np.array_equal(expected, labels["improved"]):
            raise ValueError(f"Archived training field differs for {key}")
        labels["fixed"] = proposals[FIXED]
        labels["selected"] = labels["improved"]
        inventory[key] = dict(choice=choice, amr=row["strong"], label_bundle=item["label_hash"],
                              manifest=file_hash(folder / "data.json"),
                              fields={k: hashlib.sha256(labels[k].tobytes()).hexdigest()
                                      for k in ("fixed", "selected")})
    return bank, inventory


def predict_all(source, out, device_name):
    import numpy as np
    import torch
    from scripts.benchmark_solver3d import save_json
    from scripts.holdout3d import target_problem
    from scripts.transfer_model3d import ConditionalMeshModel, fit, predict
    from scripts.linear_data3d import exclusive_output

    registration = read(out / "registration.json")
    if registration["files"] != config(source, out)["files"] or registration["protocol"] != file_hash(out / "protocol.md"):
        raise ValueError("Frozen physics or registration changed")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device_name)
    bank, inventory = make_bank(source)
    targets = {f"{s}_{d}": dict(seed=s, prob=target_problem(s, d, False)) for s in TEST for d in (0, 1)}
    for label in ("fixed", "selected"):
        for seed in (None, 0, 1, 2):
            arm = f"{label}_distance" if seed is None else f"{label}_trained_{seed}"
            with exclusive_output(out / "models" / arm):
                dest = out / "models" / arm / "model.json"
                cfg = dict(arm=arm, seed=seed, registration=file_hash(out / "registration.json"),
                           source=file_hash(Path(__file__)), training=inventory, device=device_name,
                           torch=str(torch.__version__))
                model = ConditionalMeshModel().to(device)
                if dest.exists():
                    record = read(dest)
                    if cfg != record["config"]:
                        raise ValueError(f"Changed trained model configuration for {arm}")
                    with torch.no_grad():
                        model.metric.copy_(torch.tensor(record["raw_metric"], device=device))
                else:
                    if seed is None:
                        with torch.no_grad():
                            model.metric.fill_(np.log(np.expm1(1.0)))
                    else:
                        model, _ = fit(bank, label, seed, device)
                    record = dict(config=cfg, raw_metric=model.metric.detach().cpu().tolist(),
                                  coefficients=torch.nn.functional.softplus(model.metric).detach().cpu().tolist(),
                                  predictions={})
                    save_json(dest, record)
                for key, target in targets.items():
                    path = dest.with_name(key + ".npy")
                    prior = record["predictions"].get(key)
                    if path.exists() and prior:
                        if file_hash(path) != prior["sha256"]:
                            raise ValueError(f"Changed prediction {arm}/{key}")
                        continue
                    field = predict(model, bank, target, label, device)
                    np.save(path, field, allow_pickle=False)
                    new = dict(sha256=file_hash(path), problem=target["prob"].to_json())
                    if prior and prior != new:
                        raise ValueError(f"Regenerated prediction differs for {arm}/{key}")
                    record["predictions"][key] = new
                    save_json(dest, record)
                print(arm, "frozen", flush=True)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    activate(args.source)
    predict_all(args.source, args.out, args.device)
