"""Reconstruct a photographed plate and compare model B's mesh with a uniform FEM mesh."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

from meshb import fem, sizing
from meshb.mesher import min_angle_deg
from meshb.photo_plate import Plate, area, photo_contours


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predicted_field(x, checkpoint, archive):
    input_hash = hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
    if archive:
        with np.load(archive, allow_pickle=False) as data:
            if data["input_sha256"].item() != input_hash:
                raise ValueError("Saved prediction is for a different input. Supply a checkpoint.")
            pred = data["prediction"]
            model_hash = data["checkpoint_sha256"].item()
    else:
        import torch
        from meshb.model import UNet
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck["args"].get("drop_load"):
            raise ValueError("Use a load-conditioned checkpoint for this demo")
        model = UNet(cin=ck["cin"], base=ck["args"]["base"])
        model.load_state_dict(ck["state"])
        with torch.inference_mode():
            pred = model.eval()(torch.from_numpy(x)[None])[0].numpy()
        model_hash = sha(checkpoint)
    if pred.shape != x.shape[1:] or not np.isfinite(pred).all():
        raise ValueError("Invalid model prediction")
    return pred, input_hash, model_hash


def draw(path, image, rings, plate, sol, case):
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.0), layout="constrained")
    axes[0].imshow(image)
    for ring in rings:
        loop = np.vstack((ring, ring[:1]))
        axes[0].plot(*loop.T, lw=1.1, color="#12eff0")
    axes[0].set_title("Photograph and extracted outline")
    xy = (sol.p - plate.rings[0].min(axis=0)) * plate.mm_per_unit
    axes[1].triplot(*xy.T, sol.t, lw=.28, color="#454d54")
    for walls, color, label in [(plate.fixed, "#167dac", "clamp"), (plate.loaded, "#d25c24", "traction")]:
        segments_mm = (walls - plate.rings[0].min(axis=0)) * plate.mm_per_unit
        axes[1].add_collection(LineCollection(segments_mm, colors=color, linewidths=3, label=label))
    axes[1].legend(loc="lower center", ncols=2, fontsize=8, bbox_to_anchor=(.5,-.17))
    axes[1].set_title(f"Model B mesh ({sol.n_elem:,} triangles)")
    vm = fem.von_mises(sol.sigma) * case["traction_mpa"]
    stress = axes[2].tripcolor(*xy.T, sol.t, facecolors=vm, cmap="cividis")
    fig.colorbar(stress, ax=axes[2], shrink=.7, label="MPa")
    axes[2].set_title("Plane-stress von Mises field")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.supxlabel(case.get("photo_credit", ""), fontsize=8)
    fig.savefig(path, dpi=135)
    plt.close(fig)


def run(case_path, checkpoint, field, out):
    case = json.loads(case_path.read_text(encoding="utf-8"))
    image_path = case_path.parent / case["image"]
    for k in ("young_mpa", "traction_mpa"):
        if not np.isfinite(case[k]) or case[k] <= 0:
            raise ValueError(f"{k} must be finite and positive")
    refs = case["reference_budgets"]
    if not refs or not all(a < b for a, b in zip([case["budget"]]+refs, refs)):
        raise ValueError("Reference budgets must increase beyond the comparison budget")
    rgb, rings = photo_contours(image_path, case)
    plate = Plate.from_pixels(rings, case)
    x = plate.encode()
    pred, input_hash, model_hash = predicted_field(x, checkpoint, field)
    mask = x[0].astype(bool)
    predicted = sizing.normalize(pred.astype(float), mask)
    plan = [("model", case["budget"], predicted), ("uniform", case["budget"], np.zeros_like(predicted))]
    plan.extend((f"uniform_{n}", n, np.zeros_like(predicted)) for n in refs)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)/"run"
        dest.mkdir()
        rows = {}
        for name, budget, logh in plan:
            sol, u = plate.solve(logh, mask, budget)
            displacement = u * plate.mm_per_unit * case["traction_mpa"] / case["young_mpa"]
            stress = sol.qoi * case["traction_mpa"]
            if not np.isfinite([displacement, stress]).all() or min(displacement, stress) <= 0:
                raise ValueError("Invalid displacement or stress")
            rows[name] = dict(budget=budget, triangles=sol.n_elem, min_angle_deg=min_angle_deg(sol.p, sol.t),
                              mean_load_displacement_mm=float(displacement), hole_peak_stress_mpa=float(stress))
            if name == "model":
                draw(dest/"comparison.png", rgb, rings, plate, sol, case)
        errors = {}
        for n in refs:
            ref = rows[f"uniform_{n}"]
            errors[str(n)] = {
                name: {k: 100*abs(row[k]/ref[k] - 1) for k in ("mean_load_displacement_mm", "hole_peak_stress_mpa")}
                for name, row in rows.items() if name in ("uniform", "model")
            }
        result = dict(image_sha256=sha(image_path), case_sha256=sha(case_path), checkpoint_sha256=model_hash,
                      input_sha256=input_hash, crop_outline_vertices=[len(r) for r in rings], holes=len(rings)-1,
                      projected_width_height_mm=(np.ptp(rings[0], axis=0)*case["mm_per_pixel"]).tolist(),
                      area_mm2=float(sum(area(r) for r in plate.rings)*plate.mm_per_unit**2),
                      comparisons=rows, absolute_relative_errors_pct=errors)
        (dest/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        np.savez_compressed(dest/"prediction.npz", prediction=pred, input_sha256=input_hash, checkpoint_sha256=model_hash)
        dest.rename(out)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", type=Path, help="Trained, load-conditioned meshb 2D model.pt")
    src.add_argument("--field", type=Path, help="Replay the exact archived input using its saved prediction")
    args = ap.parse_args()
    print(json.dumps(run(args.case, args.checkpoint, args.field, args.out), indent=2))
