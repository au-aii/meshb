"""Select one observation before reading its force; compare policies on held-out geometries."""
import json
from time import perf_counter

import numpy as np
from scipy.special import softmax

from scripts.active_probe_fem import OUT, STATES, TEST, TRAIN

SCALE_SD = .12
SENSOR_SD = .025
INITIAL_VAR = SCALE_SD**2 + SENSOR_SD**2
SHRINK = SCALE_SD**2 / INITIAL_VAR
NEXT_SD = SENSOR_SD*np.sqrt(1 + SHRINK)


def fit_calibration(train):
    factors = {}
    for name in ("force", "strain"):
        ratios = [np.log(np.array(c["fine"][name])/c["coarse"][name]) for c in train]
        factors[name] = np.exp(np.median(np.concatenate(ratios), axis=0))
    return factors


def measured_logs(reference, seed, state, repetition):
    rng = np.random.default_rng([45, seed, state, repetition])
    return (np.log(reference["force"][state]) + rng.normal(0, SCALE_SD)
            + rng.normal(0, SENSOR_SD, 3))


def point_estimate(probabilities, strains):
    # The weighted median minimizes posterior expected absolute *relative* error.
    order = np.argsort(strains)
    weights = (probabilities/strains)[..., order]
    threshold = weights.sum(axis=-1, keepdims=True)/2
    index = (weights.cumsum(axis=-1) < threshold).sum(axis=-1)
    return strains[order[index]]


def initial(log_forces, center):
    residual = center - log_forces[:, 0]
    prior = softmax(-.5*residual**2/INITIAL_VAR)
    # Conditioning on the first force updates the common material-scale multiplier.
    mean = log_forces[:, 1:] + SHRINK*residual[:, None]
    return prior, mean


def posterior(prior, means, observed):
    residuals = (np.asarray(observed)[..., None] - means)/NEXT_SD
    return softmax(np.log(prior) - .5*residuals**2, axis=-1)


def expected_risk(prior, means, strains, points=1025):
    # Integrating the lower envelope avoids jumps of the discrete optimal prediction.
    z = np.linspace(means.min()-10*NEXT_SD, means.max()+10*NEXT_SD, points)
    delta = (z[:, None]-means)/NEXT_SD
    joint = prior*np.exp(-.5*delta**2)/(NEXT_SD*np.sqrt(2*np.pi))
    loss = abs(strains[:, None]-strains)/strains[:, None]
    return float(np.trapezoid((joint @ loss).min(axis=1), z))


def policy_inputs(geometry, center, query):
    return np.array([*geometry, center, float(query)])


def polynomial(z):
    i, j = np.triu_indices(z.shape[-1])
    return np.concatenate((z, z[..., i]*z[..., j]), axis=-1)


class LearnedPolicy:
    def __init__(self, x, label):
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 1.e-10)
        features = polynomial((x-self.mean)/self.scale)
        self.offset = features.mean(axis=0)
        self.spread = np.maximum(features.std(axis=0), 1.e-10)
        features = (features-self.offset)/self.spread
        self.intercept = label.mean()
        self.weights = np.linalg.solve(features.T @ features + 10*np.eye(features.shape[1]),
                                       features.T @ (label-self.intercept))

    def side(self, x):
        feat = (polynomial((x-self.mean)/self.scale)-self.offset)/self.spread
        # Target is left error minus right error.
        return int(self.intercept + feat @ self.weights > 0)


def evaluate(shape, calibration, policy=None, reference="fine", points=1025):
    ref = shape[reference]
    log_forces = np.log(shape["coarse"]["force"]*calibration["force"])
    predictions = shape["coarse"]["strain"]*calibration["strain"]
    rows = []
    for state in range(len(STATES)):
        for rep in (0, 1, 2):
            sensors = measured_logs(ref, shape["seed"], state, rep)
            prior, means = initial(log_forces, sensors[0])
            for query in (0, 1):
                strains = predictions[:, query]
                x = policy_inputs(shape["geometry"], sensors[0], query)
                risks = [expected_risk(prior, m, strains, points) for m in means.T]
                physics_side = int(np.argmin(risks))
                learned_side = policy.side(x) if policy is not None else None
                # Actions are fixed above. Each counterfactual branch receives only its own reading.
                estimates = [float(point_estimate(posterior(prior, means[:, a], sensors[1+a]), strains))
                             for a in (0, 1)]
                rows.append(dict(shape=shape["seed"], state=state, rep=rep, query=query, inputs=x.tolist(),
                                 physics_side=physics_side, learned_side=learned_side, modeled_risks=risks,
                                 center_estimate=float(point_estimate(prior, strains)), estimates=estimates,
                                 truth=ref["strain"][state][query]))
    return rows


def errors(rows):
    truth = np.array([r["truth"] for r in rows])
    two = np.array([r["estimates"] for r in rows])
    return abs(two-truth[:, None])/truth[:, None]


def interval(gains):
    rng = np.random.default_rng(4500)
    resamples = rng.choice(gains, (10000, len(gains))).mean(axis=1)
    return dict(mean=float(gains.mean()), ci95=np.quantile(resamples, [.025, .975]).tolist())


def summarize(rows, fixed):
    loss = errors(rows)
    sides = {"always_left": np.zeros(len(rows), dtype=int), "always_right": np.ones(len(rows), dtype=int),
             "train_best_fixed": np.full(len(rows), fixed),
             "query_side": np.array([r["query"] for r in rows]),
             "physics": np.array([r["physics_side"] for r in rows]),
             "learned": np.array([r["learned_side"] for r in rows]),
             "hindsight": loss.argmin(axis=1)}
    by_method = {k: loss[np.arange(len(rows)), choice] for k, choice in sides.items()}
    by_method["random_expected"] = loss.mean(axis=1)
    by_method["center_only"] = np.array([abs(r["center_estimate"]/r["truth"]-1) for r in rows])
    shape = np.array([r["shape"] for r in rows])
    state = np.array([r["state"] for r in rows])
    query = sides["query_side"]
    out = {}
    for key, values in by_method.items():
        rec = dict(mean=float(values.mean()), single_reinforcement=float(values[(state==1)|(state==2)].mean()))
        if key in sides:
            rec["right_by_query"] = [float(sides[key][query==q].mean()) for q in (0, 1)]
        out[key] = rec
    paired = {}
    for key in ("physics", "learned"):
        differences = {}
        for baseline in ("center_only", "train_best_fixed", "query_side"):
            gain = by_method[baseline] - by_method[key]
            differences[baseline] = interval(np.array([gain[shape==s].mean() for s in np.unique(shape)]))
        fix, query_gain = differences["train_best_fixed"], differences["query_side"]
        differences["passes"] = bool(fix["mean"] >= .01 and min(fix["ci95"][0], query_gain["ci95"][0]) > 0)
        paired[key] = differences
    return dict(policy_errors=out, paired_gains=paired)


def main():
    start = perf_counter()
    shapes = json.loads((OUT/"fem.json").read_text())["shapes"]
    if tuple(c["seed"] for c in shapes) != TRAIN + TEST:
        raise ValueError("Unexpected geometry IDs")
    train, test = shapes[:len(TRAIN)], shapes[len(TRAIN):]
    calibration = fit_calibration(train)
    examples = [r for c in train for r in evaluate(c, calibration)]
    loss = errors(examples)
    fixed = int(np.argmin(loss.mean(axis=0)))
    policy = LearnedPolicy(np.array([r["inputs"] for r in examples]), loss[:, 0]-loss[:, 1])
    fit_seconds = perf_counter()-start
    start = perf_counter()
    rows = [r for c in test for r in evaluate(c, calibration, policy)]
    result = summarize(rows, fixed)
    evaluation_seconds = perf_counter()-start
    finer = [r for c in test[:4] for r in evaluate(c, calibration, policy, "finer")]
    dense = [r for c in test for r in evaluate(c, calibration, policy, points=4097)]
    result.update(rows=rows, finer_check=summarize(finer, fixed), registered_first_four=summarize(rows[:len(finer)], fixed),
                  integration_check=dict(changed_choices=sum(a["physics_side"]!=b["physics_side"] for a,b in zip(rows,dense)),
                                         dense_summary=summarize(dense, fixed)),
                  train_best_fixed=["left", "right"][fixed], train_shapes=TRAIN, test_shapes=TEST,
                  calibration={k:v.tolist() for k, v in calibration.items()}, fit_seconds=fit_seconds,
                  evaluation_seconds=evaluation_seconds, fem_seconds={
                      key:sum(c[key]["seconds"] for c in shapes if key in c) for key in ("coarse", "fine", "finer")})
    (OUT/"results.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    print(result["train_best_fixed"], result["policy_errors"], result["paired_gains"], flush=True)


if __name__ == "__main__":
    main()
