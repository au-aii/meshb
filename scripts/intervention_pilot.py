"""Run the preregistered #40 paired-plate experiment: python -m scripts.intervention_pilot."""
from pathlib import Path
import json
import time

import gmsh
import matplotlib
import numpy as np
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from meshb.fem import D, _b_matrices, von_mises

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parents[1] / "runs/intervention_pilot"
DEPTH = 0.05
SIZES = (1.8, 1.05, 0.62)
ACTIONS = {"center": (50, 0, -1), "probe": (29, 0, -1),
           "future": (50, 0.6, -0.8), "mirror": (50, -0.6, -0.8)}
SIDES = ("L", "R")


def plate_mesh(centers, radius, size):
    gmsh.clear()
    gmsh.model.add("paired_plate")
    geo = gmsh.model.geo

    def point(x, y):
        return geo.addPoint(x, y, 0, size)

    # Explicit pad endpoints keep the physical contact width fixed at every resolution.
    outline = [point(0, 0), point(100, 0)]
    outline.extend(point(x, 50) for x in (100, 78, 64, 57, 43, 36, 22, 0))
    lines = [geo.addLine(a, b) for a, b in zip(outline, outline[1:] + outline[:1])]
    loops = [geo.addCurveLoop(lines)]
    for x, y in centers:
        center = point(x, y)
        ring = [point(x + radius * dx, y + radius * dy)
                for dx, dy in ((1, 0), (0, -1), (-1, 0), (0, 1))]
        arcs = [geo.addCircleArc(a, center, b) for a, b in zip(ring, ring[1:] + ring[:1])]
        loops.append(geo.addCurveLoop(arcs))
    geo.addPlaneSurface(loops)
    geo.synchronize()
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    _, node_tags = gmsh.model.mesh.getElementsByType(2)
    used = np.unique(node_tags)
    order = np.argsort(tags)
    points = xyz.reshape(-1, 3)[order[np.searchsorted(tags[order], used)], :2]
    triangles = np.searchsorted(used, node_tags).reshape(-1, 3)
    return points, triangles


def solve_material(points, triangles, centers, radius, side, *, actions=None, measure_fields=False):
    bmat, area = _b_matrices(points, triangles)
    if np.any(area <= 0):
        raise ValueError("Invalid triangle orientation")
    centroids = points[triangles].mean(axis=1)
    radii = np.linalg.norm(centroids[:, None, :] - centers, axis=2)
    modulus = np.full(len(area), 1000.)
    zones = [i for i, zone in enumerate(SIDES) if side == zone or side == "LR"]
    for i in zones:
        t = np.clip((radii[:, i] - radius) / 10, 0, 1)
        modulus *= 1 + 4 * (1 - 3*t**2 + 2*t**3)
    stiffness = (modulus * area)[:, None, None] * np.einsum("mji,jk,mkl->mil", bmat, D, bmat)
    ndof = 2 * len(points)
    dofs = (2 * triangles[:, :, None] + np.arange(2)).reshape(-1, 6)
    matrix = coo_matrix((stiffness.ravel(), (np.repeat(dofs, 6, axis=1).ravel(),
                         np.tile(dofs, (1, 6)).ravel())), shape=(ndof, ndof)).tocsc()
    bottom = np.flatnonzero(np.isclose(points[:, 1], 0))
    if actions is None:
        actions = ACTIONS if zones else {"center": ACTIONS["center"]}
    results = {}
    for name, (center, dx, dy) in actions.items():
        pad = np.flatnonzero(np.isclose(points[:, 1], 50) & (abs(points[:, 0] - center) <= 7.0000001))
        if not np.isclose(np.ptp(points[pad, 0]), 14):
            raise ValueError("Pad endpoints missing")
        constrained = ((2 * np.r_[bottom, pad])[:, None] + np.arange(2)).ravel()
        free = np.setdiff1d(np.arange(ndof), constrained)
        u = np.zeros((len(points), 2))
        u[pad] = DEPTH * np.array([dx, dy])
        disp = u.ravel()
        disp[free] = spsolve(matrix[free, :][:, free], -(matrix @ disp)[free])
        internal = (matrix @ disp).reshape(-1, 2)
        reaction = internal[pad].sum(axis=0)
        if np.linalg.norm(reaction + internal[bottom].sum(axis=0)) > 1.e-8 * np.linalg.norm(reaction):
            raise ValueError("Support and pad forces do not balance")
        ex, ey, gamma = np.einsum("mij,mj->mi", bmat, disp[dofs]).T
        magnitude = np.sqrt(ex**2 + ey**2 + 0.5*gamma**2)
        local = []
        for distances in radii.T:
            mask = (distances >= radius) & (distances <= 1.55 * radius)
            local.append(float(np.average(magnitude[mask], weights=area[mask])))
        results[name] = dict(force_N=reaction.tolist(), hole_strain=local)
        if measure_fields and name == "future":
            stress = modulus[:, None] * (np.column_stack((ex, ey, gamma)) @ D.T)
            vm = von_mises(stress)
            peaks = [float(vm[(r >= radius) & (r <= 1.55 * radius)].max()) for r in radii.T]
            # This patch is away from both the clamp and the actuated center pad.
            patch = ((centroids[:, 0] >= 70) & (centroids[:, 0] <= 80)
                     & (centroids[:, 1] >= 40) & (centroids[:, 1] <= 47))
            displacement = np.linalg.norm(u[triangles[patch]].mean(axis=1), axis=1)
            results[name].update(peak_MPa=peaks,
                                 free_mm=float(np.average(displacement, weights=area[patch])))
    return results


def norm(x):
    return float(np.linalg.norm(x))


def gap(a, b):
    return norm(np.subtract(a, b)) / ((norm(a) + norm(b)) / 2)


def normal(response):
    return abs(response["force_N"][1])


def prediction_error(pred, truth):
    return dict(force=norm(np.subtract(pred["force_N"], truth["force_N"])) / norm(truth["force_N"]),
                strains=(abs(np.subtract(pred["hole_strain"], truth["hole_strain"]))
                         / np.asarray(truth["hole_strain"])).tolist())


def judge(meshes):
    coarse, mid, fine = [row["solutions"] for row in meshes]
    hypothesis = {side: normal(coarse[side]["probe"]) for side in SIDES}
    no_probe = {key: np.mean([coarse[s]["future"][key] for s in SIDES], axis=0)
                for key in ("force_N", "hole_strain")}
    central = [normal(fine[s]["center"]) for s in SIDES]
    probe = [normal(fine[s]["probe"]) for s in SIDES]
    truth = [fine[s]["future"] for s in SIDES]
    strain_gaps = [gap(a, b) for a, b in zip(truth[0]["hole_strain"], truth[1]["hole_strain"])]
    best = int(np.argmax(strain_gaps))
    drift_strain = sum(abs(fine[s]["future"]["hole_strain"][best] - mid[s]["future"]["hole_strain"][best])
                       for s in SIDES)
    drift_probe = sum(abs(normal(fine[s]["probe"]) - normal(mid[s]["probe"])) for s in SIDES)
    future_delta = abs(truth[0]["hole_strain"][best] - truth[1]["hole_strain"][best])
    max_f_drift = max_s_drift = max_f_mirror = max_s_mirror = 0.
    scores = {}
    for side, opposite in zip(SIDES, reversed(SIDES)):
        choices = [min(SIDES, key=lambda s: abs(hypothesis[s] - normal(fine[side]["probe"]) * factor))
                   for factor in (.99, 1., 1.01)]
        scores[side] = dict(choices_low_nominal_high=choices,
                            with_probe=prediction_error(coarse[choices[1]]["future"], fine[side]["future"]),
                            no_probe=prediction_error(no_probe, fine[side]["future"]))
        for action in ("center", "probe", "future"):
            m, f = mid[side][action], fine[side][action]
            max_f_drift = max(max_f_drift, gap(m["force_N"], f["force_N"]))
            max_s_drift = max(max_s_drift, *(gap(a, b) for a, b in zip(m["hole_strain"], f["hole_strain"])))
        reflected = fine[opposite]["mirror"]
        f = fine[side]["future"]
        max_f_mirror = max(max_f_mirror, gap(f["force_N"], np.array([-1, 1]) * reflected["force_N"]))
        max_s_mirror = max(max_s_mirror,
                           *(gap(a, b) for a, b in zip(f["hole_strain"], reversed(reflected["hole_strain"]))))
    homogeneous = fine["homogeneous"]["center"]
    conditions = dict(initial=gap(*central) <= .01,
                      probe_gap=gap(*probe) > .05 and abs(probe[0] - probe[1]) > drift_probe,
                      identify=all(row["choices_low_nominal_high"] == [s]*3 for s, row in scores.items()),
                      future_gap=strain_gaps[best] > .10 and future_delta > drift_strain,
                      forecast=all(row["with_probe"]["force"] <= .05 and max(row["with_probe"]["strains"]) <= .10
                                   for row in scores.values()),
                      convergence=max_f_drift <= .02 and max_s_drift <= .05,
                      reflection=max_f_mirror <= .02 and max_s_mirror <= .05,
                      homogeneous=gap(*homogeneous["hole_strain"]) <= .05 and
                                  abs(homogeneous["force_N"][0]) <= .01 * normal(homogeneous))
    return dict(central_gap=gap(*central), probe_gap=gap(*probe), future_strain_gaps=strain_gaps,
                probe_change_N=abs(probe[0]-probe[1]), probe_mesh_drift_sum_N=drift_probe,
                future_strain_change=future_delta, strain_mesh_drift_sum=drift_strain,
                max_mesh_drift=dict(force=max_f_drift, strain=max_s_drift),
                mirror_error=dict(force=max_f_mirror, strain=max_s_mirror),
                scores=scores, conditions=conditions, passed=all(conditions.values()))


def plot(cases):
    # Display the first registered geometry, independent of the result.
    example = cases[0]
    first = example["meshes"][-1]["solutions"]
    coarse = example["meshes"][0]["solutions"]
    available = {font.name for font in font_manager.fontManager.ttflist}
    jp_font = next((name for name in ("Noto Sans CJK JP", "Yu Gothic", "Meiryo") if name in available), None)
    if jp_font:
        plt.rcParams["font.family"] = jp_font

    def label(ja, en):
        return ja if jp_font else en

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout="constrained")
    for side, style, color in (("L", "-", "#007a79"), ("R", "--", "#bd4f27")):
        side_label = "左に補強" if side == "L" else "右に補強"
        for ax, action in zip(axes[:2], ("center", "probe")):
            ax.plot([0, DEPTH], [0, normal(first[side][action])], style, lw=3, color=color,
                    label=label(side_label, f"{side} reinforcement"))
            ax.set(xlabel=label("押し込み量 (mm)", "Pad displacement (mm)"),
                   ylabel=label("鉛直反力 (N)", "Normal force (N)"))
        xpos = np.arange(2) + (-.18 if side == "L" else .18)
        axes[2].bar(xpos,
                    1.e6*np.array(first[side]["future"]["hole_strain"]), .36, color=color)
        chosen = example["evaluation"]["scores"][side]["choices_low_nominal_high"][1]
        axes[2].scatter(xpos, 1.e6*np.array(coarse[chosen]["future"]["hole_strain"]),
                        marker="x", color="#242430", zorder=3)
    axes[0].set_title(label("中央を押すと、ほぼ重なる", "Initial observation: center push"))
    axes[1].set_title(label("左寄りを押すと、違いが出る", "One probe: off-center push"))
    axes[2].set(title=label("別の操作で答え合わせ", "Held-out oblique push"),
                ylabel=label("平均ひずみの大きさ (µstrain)", "Mean strain magnitude (microstrain)"),
                xticks=[0, 1], xticklabels=[label("左穴", "Left hole"), label("右穴", "Right hole")])
    axes[2].set_xlabel(label("棒：斜め押しの参照解　×：追加観測後の予測",
                             "Bars: reference. Crosses: forecast after one probe."))
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "paired-response.png", dpi=180)
    plt.close(fig)


def main():
    start = time.perf_counter()
    cases = []
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            x, y, radius = rng.uniform([28, 32, 5.5], [31, 35, 6.5])
            centers = np.array([[x, y], [100-x, y]])
            meshes = []
            for size in SIZES:
                points, triangles = plate_mesh(centers, radius, size)
                sides = (*SIDES, "homogeneous") if size == SIZES[-1] else SIDES
                solutions = {s: solve_material(points, triangles, centers, radius, s) for s in sides}
                meshes.append(dict(size_mm=size, elements=len(triangles), solutions=solutions))
            cases.append(dict(seed=seed, centers_mm=centers.tolist(), radius_mm=radius,
                              meshes=meshes, evaluation=judge(meshes)))
    finally:
        gmsh.finalize()
    report = dict(depth_mm=DEPTH, versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                  gmsh=gmsh.__version__), cases=cases, passed_pairs=sum(c["evaluation"]["passed"] for c in cases),
                  seconds=time.perf_counter()-start)
    (OUT / "results.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    plot(cases)
    for c in cases:
        print(c["seed"], c["evaluation"]["conditions"])
    print(f"{report['passed_pairs']}/{len(cases)} pairs; {report['seconds']:.1f} s")


if __name__ == "__main__":
    main()
