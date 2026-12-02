"""Fetch the two pinned DeepJEB++ examples and print the source-field audit as JSON.

python scripts/deepjeb_pp_source.py --out /outside/repo/deepjeb-pp-cache
Add --verify-only to use an existing cache without network access.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import tarfile
from urllib.request import Request, urlopen

import numpy as np

from deepjeb_download import missing_files, save_checked

MANIFEST = Path(__file__).resolve().parents[1] / "runs/deepjeb_pp/source.json"


def fetch_archive(name, archive, out, base, verify_only):
    records = {entry["path"]: entry for entry in archive["files"]}
    missing = missing_files(records.values(), out, verify_only)
    if not missing:
        return
    cap = archive["prefix_bytes"]
    req = Request(f"{base}{name}.tar.gz?prefix={cap}", headers={"Range": f"bytes=0-{cap - 1}"})
    with urlopen(req, timeout=180) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith("bytes 0-"):
            raise OSError(f"Server ignored bounded prefix for {name}")
        with tarfile.open(fileobj=io.BufferedReader(response, 1 << 20), mode="r|gz",
                          bufsize=1 << 19) as tar:
            for member in tar:
                if member.name in missing and member.isfile():
                    record = records[member.name]
                    if member.size != record["bytes"]:
                        raise ValueError(f"Size mismatch for {member.name}")
                    with tar.extractfile(member) as source:
                        save_checked(source, out / record["path"], record)
                    missing.remove(member.name)
                    if not missing:
                        return
    raise ValueError(f"Files absent from archive prefix: {sorted(missing)}")


def load_audit(fld, points, bolt, lug, load, label):
    vm = fld[f"{load}_vm"]
    u = fld[f"{load}_U"]
    if (u.shape != points.shape or vm.shape != (len(points),) or
            not np.isfinite(u).all() or not np.isfinite(vm).all() or (vm < 0).any()):
        raise ValueError(f"Unexpected field in {load}")
    if np.any(u[bolt] != 0):
        raise ValueError(f"Nonzero interface displacement in {load}")
    peak = int(np.argmax(vm))
    mag = np.linalg.norm(u, axis=1)
    return {
        "surface_peak_vm_mpa": float(vm[peak]), "surface_peak_node": peak,
        "surface_peak_xyz_mm": points[peak].tolist(), "peak_is_bolt": bool(peak in bolt),
        "peak_is_lug": bool(peak in lug), "surface_p95_vm_mpa": float(np.percentile(vm, 95)),
        "surface_max_u_mm": float(mag.max()), "surface_max_fixed_u_mm": float(mag[bolt].max()),
        "npz_volume_p95_vm_mpa": float(fld[f"{load}_p95vm"]),
        "npz_volume_max_u_mm": float(fld[f"{load}_maxu"]),
        "csv_max_vm_mpa": float(label[f"{load}_maxvm"]),
        "csv_p95_vm_mpa": float(label[f"{load}_p95vm"]),
        "csv_max_u_mm": float(label[f"{load}_maxu"]),
    }


def inspect_case(out, case, split, labels):
    with (out / f"1_surface_meshes/{case}.obj").open(encoding="ascii") as obj:
        native = np.array([[float(s) for s in line.split()[1:4]]
                           for line in obj if line.startswith("v ")])
    with np.load(out / f"2_boundary_conditions/{case}.npz") as bc, \
            np.load(out / f"3_fea_fields/{case}.npz") as fld:
        points, faces = fld["surface_points"], fld["surface_faces"]
        bolt, lug, holes = bc["bolt_idx"], bc["lug_idx"], bc["bolt_holes"]
        for ids in (faces.ravel(), bolt, lug):
            if ids.min() < 0 or ids.max() >= len(points):
                raise ValueError(f"Out-of-frame indices for {case}")
        if (int(bc["n_surface"]) != len(points) or faces.shape[1] != 3 or
                len(np.intersect1d(bolt, lug)) or len(holes) != len(bolt) or
                set(holes) != {0, 1, 2, 3}):
            raise ValueError(f"Unexpected surface or BC arrays for {case}")
        result = {
            "pair": split["pair_key"], "split_pairgrouped": split["split_pairgrouped"],
            "split_random": split["split_random"], "native_obj_vertices": len(native),
            "native_obj_raw_extent": np.ptp(native, axis=0).tolist(),
            "field_surface_extent_mm": np.ptp(points, axis=0).tolist(),
            "field_surface_vertices": len(points), "field_surface_triangles": len(faces),
            "clamped_nodes_by_hole": np.bincount(holes, minlength=4).tolist(),
            "loaded_nodes": len(lug), "bc_frame": str(bc["frame"]),
            "field_keys": fld.files,
        }
        if split["split_pairgrouped"] == "train":
            result["loads"] = {k: load_audit(fld, points, bolt, lug, k, labels[case])
                               for k in ("ver", "hor")}
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out, base = args.out.resolve(), data["source"]
    for record in data["standalone_files"]:
        if missing_files([record], out, args.verify_only):
            with urlopen(base + record["path"], timeout=60) as response:
                save_checked(response, out / record["path"], record)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fetch_archive, name, item, out, base, args.verify_only)
                for name, item in data["archives"].items()]
        for job in jobs:
            job.result()
    with (out / "reproducibility/data_splits.csv").open(newline="") as src:
        splits = {row["case"]: row for row in csv.DictReader(src)}
    with (out / "deepjebpp_labels.csv").open(newline="") as src:
        labels = {row["case"]: row for row in csv.DictReader(src)}
    audit = {case: inspect_case(out, case, splits[case], labels) for case in data["cases"]}
    print(json.dumps(audit, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
