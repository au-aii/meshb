"""Train and evaluate the registered 2 x 2 experiment on the #43 FEM cache."""
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from scripts.spatial_observation_data import FEATURES, LAYOUTS, OUT, TEST, TRAIN


def relative(estimate, truth):
    return np.abs(estimate - truth) / np.abs(truth)


def targets(choices, truth):
    peak = relative(choices[..., :2].max(axis=-1), truth[:2].max())
    displacement = relative(choices[..., 4], truth[4])
    return np.stack((peak, displacement), axis=-1)


def samples(cases):
    x, truth, bank, finer, physics = [], [], [], [], []
    for case in cases:
        cx, cy, radius = case["xy_radius"]
        uniform = case["layouts"][0]
        coarse = np.array([u["response"] for u in uniform])
        for probe in (False, True):
            for side in range(2):
                observed = case["probes_observed_N"][side]
                x.append([[cx, cy, radius, case["centers_observed_N"], observed*probe, float(probe)],
                          [100-cx, cy, radius, case["centers_observed_N"], 0, 0]])
                truth.append(case["reference"][side]["response"])
                bank.append([layout[side]["response"] for layout in case["layouts"]])
                finer.append(case["finer"][side]["response"] if "finer" in case else [np.nan]*6)
                selection = np.argmin([abs(u["probe"]-observed) for u in uniform])
                physics.append(coarse[selection] if probe else coarse.mean(axis=0))
    return tuple(np.asarray(rows) for rows in (x, truth, bank, finer, physics))


class Predictor(nn.Module):
    def __init__(self, local):
        super().__init__()
        self.local = local
        if local:
            self.region = nn.Sequential(nn.Linear(6, 20), nn.Tanh(), nn.Linear(20, 12), nn.Tanh())
            self.exchange = nn.Sequential(nn.Linear(24, 20), nn.Tanh(), nn.Linear(20, 12), nn.Tanh())
        else:
            self.whole = nn.Sequential(nn.Linear(12, 30), nn.Tanh(), nn.Linear(30, 24), nn.Tanh())
        self.mesh = nn.Linear(24, 3)
        self.response = nn.Linear(24, 6)

    def encode(self, x):
        if self.local:
            h = self.region(x)
            h = self.exchange(torch.cat((h, h.flip(1)), dim=-1))
            return h.flatten(1)
        return self.whole(x.flatten(1))


def scaling(a, axes):
    return a.mean(axis=axes), np.maximum(a.std(axis=axes), 1.e-10)


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def fit_readout(train, y):
    mean = train.mean(axis=0)
    h = train - mean
    # Same regularized linear probe on all four frozen encoders.
    weights = np.linalg.solve(h.T @ h + np.eye(h.shape[1]), h.T @ (y-y.mean(axis=0)))
    return weights, y.mean(axis=0) - mean @ weights


def fit_encoder(local, aux, seed, x, scores, truth):
    torch.manual_seed(seed)
    xm, xs = scaling(x, (0, 1))
    sm, ss = scaling(scores, 0)
    ym, ys = scaling(truth, 0)
    xt = tensor((x-xm)/xs)
    st = tensor((scores-sm)/ss)
    yt = tensor((truth-ym)/ys)
    m = Predictor(local)
    optimizer = torch.optim.Adam(m.parameters(), lr=.005)
    curve = []
    for epoch in range(300):
        h = m.encode(xt)
        mesh_loss = nn.functional.mse_loss(m.mesh(h), st)
        physics_loss = nn.functional.mse_loss(m.response(h), yt)
        loss = mesh_loss + aux*physics_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch in (0, 24, 49, 99, 199, 299):
            curve.append([epoch+1, mesh_loss.item(), physics_loss.item()])
    return m, (xm, xs, sm, ss, ym, ys), curve


def train_one(local, aux, seed, x, scores, truth, n):
    start = perf_counter()
    m, scales, curve = fit_encoder(local, aux, seed, x[:n], scores[:n], truth[:n])
    xm, xs, sm, ss, ym, ys = scales
    xt = tensor((x-xm)/xs)
    with torch.no_grad():
        hidden_train = m.encode(xt[:n]).double().numpy()
        # The readout coefficients are fitted only to training geometries.
        weights, intercept = fit_readout(hidden_train, (truth[:n]-ym)/ys)
        training_s = perf_counter() - start
        start = perf_counter()
        hidden = m.encode(xt[n:])
        layouts = np.argmin(m.mesh(hidden).numpy()*ss + sm, axis=1)
        predicted = (hidden.double().numpy() @ weights + intercept)*ys + ym
        inference_s = perf_counter() - start
    meta = dict(parameters=sum(p.numel() for p in m.parameters()), seconds=training_s,
                batch_inference_seconds=inference_s, train_curve=curve)
    return layouts, predicted, meta


def shape_means(array):
    # Input order is shape, probe condition, reinforcement side, then optional metric.
    return array.reshape((len(TEST), 2, 2) + array.shape[1:]).mean(axis=2)


def interval(difference):
    rng = np.random.default_rng(4300)
    means = difference[rng.integers(0, len(difference), size=(10000, len(difference)))].mean(axis=1)
    return dict(mean=float(difference.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def selected_metrics(layout, bank, truth):
    selected = bank[np.arange(len(layout)), layout]
    errors = np.array([targets(s, t) for s, t in zip(selected, truth)])
    hit = selected[:, :2].argmax(axis=1) == truth[:, :2].argmax(axis=1)
    return np.column_stack([errors.mean(axis=1), errors, hit])


def run(cases):
    if [c["seed"] for c in cases] != list(TRAIN + TEST):
        raise ValueError("Invalid shape split or order")
    if any(abs(c["elements"]-5000) > 250 for c in cases):
        raise ValueError("Element budget mismatch")
    x, truth, bank, finer, physics = samples(cases)
    scores = np.array([targets(b, t).mean(axis=-1) for b, t in zip(bank, truth)])
    n = 4*len(TRAIN)
    t, b = truth[n:], bank[n:]
    fixed = int(np.argmin(scores[:n].mean(axis=0)))
    bases = dict(uniform=np.zeros(len(t), dtype=int), best_fixed=np.full(len(t), fixed),
                 hindsight=scores[n:].argmin(axis=1))
    meshes = {k: shape_means(selected_metrics(v, b, t)).mean(axis=0).tolist() for k, v in bases.items()}
    results, per_shape, metadata = {}, {}, {}
    for local in (False, True):
        for aux in (0, .25):
            key = ("local" if local else "global") + ("_joint" if aux else "_mesh")
            mesh, response, trials = [], [], []
            for seed in (0, 1, 2):
                selection, pred, meta = train_one(local, aux, seed, x, scores, truth, n)
                mesh.append(shape_means(selected_metrics(selection, b, t)))
                response.append(shape_means(relative(pred, t)))
                trials.append(dict(seed=seed, selections=selection.tolist(), predicted=pred.tolist(), **meta))
            mesh = np.mean(mesh, axis=0)
            response = np.mean(response, axis=0)
            results[key] = dict(mesh=mesh.mean(axis=0).tolist(), response=response.mean(axis=0).tolist())
            per_shape[key] = dict(mesh=mesh, response=response)
            metadata[key] = trials
    def values(key, metric, column, obs=1):
        return per_shape[key][metric][:, obs, column]

    aux_gain = np.mean([values(k+"_mesh", "mesh", 0)-values(k+"_joint", "mesh", 0)
                        for k in ("global", "local")], axis=0)
    local_gain = np.mean([values("global_"+k, "response", 3)-values("local_"+k, "response", 3)
                          for k in ("mesh", "joint")], axis=0)
    probe_gain = {k: interval(values(k, "response", 3, 0)-values(k, "response", 3)) for k in results}
    fine_n = 4 * 4
    if not np.isfinite(finer[n:n+fine_n]).all():
        raise ValueError("Missing fine-reference sensitivity subset")
    finest = finer[n:n+fine_n]
    fine_scores = np.array([targets(opts, f).mean(axis=1) for opts, f in zip(b[:fine_n], finest)])
    sensitivity = dict(response_relative_drift=relative(t[:fine_n], finest).mean(axis=0).tolist(),
                       best_layout_agreement=float(np.mean(fine_scores.argmin(axis=1) == scores[n:n+fine_n].argmin(axis=1))),
                       joint_gain_by_reference={})
    for label, ref in (("registered", t[:fine_n]), ("finer", finest)):
        differences = []
        for arch in ("global", "local"):
            for a, j in zip(metadata[arch+"_mesh"], metadata[arch+"_joint"]):
                def subset_score(trial):
                    idx = np.array(trial["selections"][:fine_n])
                    return selected_metrics(idx, b[:fine_n], ref)[:, 0].reshape(4, 2, 2)[:, 1]
                differences.append(subset_score(a)-subset_score(j))
        sensitivity["joint_gain_by_reference"][label] = float(np.mean(differences))
    return dict(units="Relative errors and accuracies as fractions; gains positive when improved.",
                mesh_columns=["mean_peak_displacement_error", "peak_error", "displacement_error", "critical_hole_accuracy"],
                response_columns=FEATURES, observation_order=["center_only", "center_and_left"],
                baseline_mesh=meshes, best_fixed=LAYOUTS[fixed],
                inverse_fem_response=shape_means(relative(physics[n:], t)).mean(axis=0).tolist(),
                arms=results, auxiliary_mesh_gain=interval(aux_gain), local_remote_strain_gain=interval(local_gain),
                probe_remote_strain_gain=probe_gain, reference_sensitivity=sensitivity, trials=metadata)


def main():
    torch.set_num_threads(1)
    cases = json.loads((OUT/"fem.json").read_text(encoding="utf-8"))["cases"]
    results = run(cases)
    results.update(training_seeds=[0, 1, 2], test_geometry_seeds=TEST,
                   torch_version=torch.__version__, numpy_version=np.__version__,
                   total_bank_seconds=sum(c["bank_seconds"] for c in cases),
                   total_reference_seconds=sum(c["reference_seconds"] for c in cases),
                   finer_check_seconds=sum(c.get("finer_seconds", 0) for c in cases))
    (OUT/"results.json").write_text(json.dumps(results, indent=1, allow_nan=False)+"\n", encoding="utf-8")
    for k in ("auxiliary_mesh_gain", "local_remote_strain_gain", "probe_remote_strain_gain", "reference_sensitivity"):
        print(k, results[k])


if __name__ == "__main__":
    main()
