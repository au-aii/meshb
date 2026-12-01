"""Mechanism check: read only the receiving region and intervene on its incoming observation."""
import json
from time import perf_counter

import gmsh
import numpy as np
import torch

from scripts.spatial_observation import fit_encoder, fit_readout, interval, relative, samples, targets, tensor
from scripts.spatial_observation_data import OUT, TRAIN, case


def right_state(model, x, message_x):
    own = model.region(x[:, 1])
    incoming = model.region(message_x[:, 0])
    return model.exchange(torch.cat((own, incoming), dim=-1)).double().numpy()


def main():
    torch.set_num_threads(1)
    start = perf_counter()
    train = json.loads((OUT/"fem.json").read_text())["cases"][:len(TRAIN)]
    if tuple(c["seed"] for c in train) != TRAIN:
        raise ValueError("Unexpected training geometry IDs")
    x, truth, bank, _, _ = samples(train)
    scores = np.array([targets(b, t).mean(axis=1) for b, t in zip(bank, truth)])
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        test = [case(i) for i in range(500024, 500036)]
    finally:
        gmsh.finalize()
    test_x, test_truth, _, _, _ = samples(test)
    rows = np.arange(len(test_x)).reshape(-1, 2, 2)
    center_rows, probe_rows = rows[:, 0].ravel(), rows[:, 1].ravel()
    target = test_truth[probe_rows, 3]
    trials, differences = [], []
    for seed in (0, 1, 2):
        model, (xm, xs, _, _, ym, ys), _ = fit_encoder(True, .25, seed, x, scores, truth)
        with torch.no_grad():
            xt = tensor((x-xm)/xs)
            h = right_state(model, xt, xt)
            weights, intercept = fit_readout(h, (truth[:, 3]-ym[3])/ys[3])
            test_inputs = tensor((test_x-xm)/xs)
            center, observed = test_inputs[center_rows], test_inputs[probe_rows]
            def predict(own, message):
                return (right_state(model, own, message) @ weights + intercept)*ys[3]+ym[3]
            before, restored, updated = predict(center, center), predict(observed, center), predict(observed, observed)
        if not np.array_equal(before, restored):
            raise ValueError("The remote observation has a second input path")
        pre_error, post_error = relative(restored, target), relative(updated, target)
        differences.append((pre_error - post_error).reshape(-1, 2).mean(axis=1))
        trials.append(dict(seed=seed, center=before.tolist(), restored=restored.tolist(), updated=updated.tolist(),
                           restored_error=float(pre_error.mean()), updated_error=float(post_error.mean())))
    result = dict(test_geometry_seeds=[c["seed"] for c in test], target_right_strain=target.tolist(),
                  trials=trials, gain=interval(np.mean(differences, axis=0)),
                  restored_error=float(np.mean([s["restored_error"] for s in trials])),
                  updated_error=float(np.mean([s["updated_error"] for s in trials])), seconds=perf_counter()-start)
    (OUT/"message.json").write_text(json.dumps(result, indent=1, allow_nan=False)+"\n")
    print({k: result[k] for k in ("restored_error", "updated_error", "gain", "seconds")})


if __name__ == "__main__":
    main()
