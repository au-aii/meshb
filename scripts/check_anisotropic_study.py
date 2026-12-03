"""Check the archived FEM errors, checkpoints and representative mesh pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from meshb import fem
from meshb.geometry import sample_problem
from meshb.model import UNet


def check(folder):
    archive = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    seeds = sorted(model["seed"] for model in archive["models"])
    cases = archive["cases"]
    expected = {(seed, geom) for seed in seeds for geom in archive["test_seeds"]}
    assert seeds == [0, 1, 2] and len(expected) == 24
    assert len(cases) == 24 and {(c["model_seed"], c["problem_seed"]) for c in cases} == expected
    assert set(archive["test_seeds"]).isdisjoint(archive["training_seeds"])
    for model in archive["models"]:
        path = folder / model["weights"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == model["weights_sha256"]
        with np.load(path, allow_pickle=False) as data:
            unet = UNet(base=8, depth=2, outputs=3)
            unet.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
    for case in cases:
        ref = archive["references"][str(case["problem_seed"])]
        for method in ("isotropic", "anisotropic"):
            result = case[method]
            assert 1140 <= result["n_elem"] <= 1260
            np.testing.assert_allclose(result["qoi_err"], abs(result["qoi"] / ref["qoi"] - 1))
            np.testing.assert_allclose(result["energy_err"], math.sqrt(abs(result["energy"] / ref["energy"] - 1)))
            if case["model_seed"] == 0 and case["problem_seed"] == 510800:
                with np.load(folder / f"mesh_{method}.npz", allow_pickle=False) as mesh:
                    solution = fem.solve(sample_problem(510800), mesh["p"], mesh["t"])
                assert solution.n_elem == result["n_elem"]
                np.testing.assert_allclose([solution.qoi, solution.energy], [result["qoi"], result["energy"]])
    flags = []
    for seed in seeds:
        group = [row for row in cases if row["model_seed"] == seed]
        def relative_change(key):
            return sum(r["anisotropic"][key] for r in group) / sum(r["isotropic"][key] for r in group) - 1
        gain, energy = -relative_change("qoi_err"), relative_change("energy_err")
        saved = archive["assessment"]["seeds"][seed]
        np.testing.assert_allclose([gain, energy], [saved["qoi_gain"], saved["energy_change"]])
        flags.append(bool(gain >= .05 and energy <= .02))
        assert flags[-1] == saved["passes"]
        print(f"seed {seed}: peak gain {gain:+.2%}, energy change {energy:+.2%}")
    assert all(flags) == archive["assessment"]["adopted"]
    print(f"Verified 48 FEM scores, 3 portable weights, 2 mesh re-solves; acceptance {sum(flags)}/3")


def figure(folder, target):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.65), constrained_layout=True)
    for ax, method in zip(axes, ("isotropic", "anisotropic")):
        with np.load(folder / f"mesh_{method}.npz", allow_pickle=False) as data:
            p, t = data["p"], data["t"]
        ax.triplot(p[:, 0], p[:, 1], t, color="#223a4a", lw=.32)
        ax.set(aspect="equal", xlim=(-.01, 2.01), ylim=(-.01, 1.01),
               title=f"{method.capitalize()}   |   {len(t):,} triangles")
        ax.axis("off")
    fig.savefig(target, dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    check(args.folder)
    if args.figure:
        figure(args.folder, args.figure)
