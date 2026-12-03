"""Transport a frozen ROD1 mesh to two thicknesses; compare against remeshing."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile

import rod_reusable_mesh as reuse
from rod_reusable_mesh import learned, np, quadratic, rod, rod_mesh, sweep


OUT = rod.ROOT / "runs/rod_thickness"
FACTORS = (0.8, 1.2)
BUDGET = 12000


def target_cad(directory, factor):
    """Scale the exact CAD solid before meshing the uniform, rebuilt and reference arms."""
    gmsh = rod_mesh.gmsh
    source = directory / "source.brep"
    transformed = directory / "target.brep"
    archive = directory / "target.FCStd"
    with ZipFile(rod.CAD) as model:
        source.write_bytes(model.read("Rod.Shape.brp"))
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("thickness")
        solid = gmsh.model.occ.importShapes(str(source))
        if len(solid) != 1 or solid[0][0] != 3:
            raise ValueError("Expected one rod solid")
        # OCC converts analytic surfaces to NURBS for a nonuniform scale.
        # Compare the volume integral using identical surface representations.
        gmsh.model.occ.convertToNURBS(solid)
        mass = gmsh.model.occ.getMass(*solid[0])
        gmsh.model.occ.dilate(solid, 0, 0, 0, 1, 1, factor)
        gmsh.model.occ.synchronize()
        np.testing.assert_allclose(gmsh.model.occ.getMass(*solid[0]), mass * factor, rtol=1e-5)
        gmsh.write(str(transformed))
    finally:
        gmsh.finalize()
    with ZipFile(archive, "w") as model:
        model.write(transformed, "Rod.Shape.brp")
    return archive


def transport(p, t, factor):
    coords = p.copy()
    coords[:, 2] *= factor
    def signed_volume6(points):
        vertices = points[t]
        return np.linalg.det(vertices[:, 1:] - vertices[:, :1])
    volumes = signed_volume6(coords)
    if not (volumes > 0).all():
        raise ValueError("Nonpositive transported cell")
    np.testing.assert_allclose(volumes, factor * signed_volume6(p), rtol=1e-8, atol=1e-12)
    return coords, t, dict(elements=len(t), nodes=len(p), min_volume_mm3=float(volumes.min()/6),
                           mesh_sha256=learned.mesh_hash(coords, t),
                           within_budget=abs(len(t) - BUDGET) <= .05 * BUDGET)


def evaluate(mesh, record):
    p, t, record["mesh"] = mesh
    system, record["assembly_factor_s"] = rod.timed(sweep.prepare, p, t)
    queries = record["queries"] = []
    for angle in reuse.ANGLES:
        row = dict(angle=angle)
        _, row["query_s"] = rod.timed(reuse.answer, t, system, angle, row)
        queries.append(row)


def target_teachers(record):
    # Use ROD1's geometric PLC retry step for the newly meshed coarse probe.
    attempts = record["coarse_mesh_attempts"] = []
    def coarse_mesh():
        h = 4.
        for _ in range(16):
            row = dict(h_mm=h)
            attempts.append(row)
            try:
                return rod.mesh(rod.CAD, h, "uniform")
            except Exception as exc:
                if "PLC Error" not in str(exc):
                    raise
                row["error"] = str(exc)
                h *= .981
        raise ValueError("No valid coarse target mesh after 16 geometric retries")
    with patch.object(learned, "coarse_mesh", coarse_mesh):
        return reuse.teachers("B")


def target_study(study, original, save):
    methods = study["methods"] = {}
    for name in ("uniform", "transport", "rebuild"):
        record = methods[name] = {}
        start = perf_counter()
        if name == "transport":
            mesh, record["mesh_or_map_s"] = rod.timed(transport, *original, study["factor"])
        else:
            rule = "uniform"
            if name == "rebuild":
                rule, record["training"] = target_teachers(record)
            mesh, record["mesh_or_map_s"] = rod.timed(reuse.calibrated, rule, BUDGET)
        evaluate(mesh, record)
        record["four_query_total_s"] = perf_counter() - start
        save()
    refs = study["references"] = {}
    refs["P1"] = {}
    evaluate(reuse.calibrated("uniform", 100000), refs["P1"])
    save()
    ref = refs["P2"] = dict(levels={}, cases=[])
    def uniform(budget):
        p, t, ref["mesh"] = reuse.calibrated("uniform", budget)
        return p, t, ref["mesh"]["calibration"]
    with patch.object(quadratic, "uniform_mesh", uniform):
        quadratic.run_level(24000, reuse.ANGLES, ref, save)


def assess(studies):
    rows = []
    budgets = []
    for study in studies:
        methods, refs = study["methods"], study["references"]
        budgets.extend(m["mesh"]["within_budget"] for m in [*methods.values(), *refs.values()])
        for name, cases, field in [("P1", refs["P1"]["queries"], "metrics"), ("P2", refs["P2"]["cases"], "p2")]:
            for i, angle in enumerate(reuse.ANGLES):
                ref = cases[i]
                if angle != ref["angle"] or any(m["queries"][i]["angle"] != angle for m in methods.values()):
                    raise ValueError("Angle mismatch")
                for metric in rod.MEASURES:
                    target = ref[field][metric]
                    if not np.isfinite(target) or target <= 0:
                        raise ValueError("Invalid reference")
                    errors = {k: 100 * abs(m["queries"][i]["metrics"][metric]/target - 1)
                              for k,m in methods.items()}
                    rows.append(dict(factor=study["factor"], reference=name, angle=angle, metric=metric,
                                     errors_pct=errors, gap_pp=errors["transport"]-errors["rebuild"]))
    failures = [r for r in rows if r["gap_pp"] > 1]
    assert len(rows) == 32
    return dict(rows=rows, failures=len(failures), all_within_budget=all(budgets),
                passes=not failures and all(budgets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT/"results.json")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    rod_mesh._OPTIONS["Mesh.RandomSeed"] = 0
    np.random.seed(0)
    provenance = reuse.provenance()
    # The parent study also fitted a six-angle regressor. Here both adaptive
    # meshes use only the two coarse FEM probes and there is no learned model.
    del provenance["training_angles"]
    provenance["coarse_probe_angles_deg"] = [0, 90]
    for path in [Path(__file__), OUT/"protocol.md"]:
        provenance["sha256"][path.relative_to(rod.ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    data = dict(provenance=provenance, shapes=[], stage="source")
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream)
    def save():
        rod.write(args.output, data)
    try:
        start = perf_counter()
        rule, training = reuse.teachers("B")
        p, t, info = reuse.calibrated(rule, BUDGET)
        data["source"] = dict(training=training, mesh=info, total_s=perf_counter()-start)
        prior = json.loads((rod.ROOT/"runs/rod_reuse/results.json").read_text(encoding="utf-8"))
        if info["mesh_sha256"] != prior["methods"]["B"]["mesh"]["mesh_sha256"]:
            raise ValueError("Source mesh differs from the frozen #50 receipt")
        save()
        for factor in FACTORS:
            study = dict(factor=factor)
            data["shapes"].append(study)
            data["stage"] = f"thickness {factor}"
            print(data["stage"], flush=True)
            with TemporaryDirectory() as directory:
                cad, study["common_cad_transform_s"] = rod.timed(target_cad, Path(directory), factor)
                with patch.object(rod, "CAD", cad):
                    target_study(study, (p, t), save)
        data["assessment"] = assess(data["shapes"])
        data["stage"] = "complete"
    except Exception as exc:
        data["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
