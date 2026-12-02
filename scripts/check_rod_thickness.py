"""Recompute the rod thickness decision from the archived physical measurements."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS = ("displacement_mm", "web_p95_mpa")
ANGLES = (7.5, 37.5, 52.5, 82.5)


def verify(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    legacy = json.loads((ROOT/"runs/rod_reuse/results.json").read_text(encoding="utf-8"))
    if data["stage"] != "complete":
        raise ValueError(f"Incomplete receipt: {path}")
    source_hash = data["source"]["mesh"]["mesh_sha256"]
    assert source_hash == legacy["methods"]["B"]["mesh"]["mesh_sha256"]
    archived = {(r["factor"], r["reference"], r["angle"], r["metric"]): r
                for r in data["assessment"]["rows"]}
    assert len(archived) == len(data["assessment"]["rows"]) == 32
    assert [s["factor"] for s in data["shapes"]] == [0.8, 1.2]
    baseline = legacy["references"]["P2"]["cases"][0]["p1"]
    errors = {}
    eligible = True
    for shape in data["shapes"]:
        factor = shape["factor"]
        methods, refs = shape["methods"], shape["references"]
        for record, budget in [(m, 12000) for m in methods.values()] + [(refs["P1"], 100000), (refs["P2"], 24000)]:
            ok = abs(record["mesh"]["elements"] - budget) <= .05 * budget
            assert ok == record["mesh"]["within_budget"]
            eligible = eligible and ok
        for record in [data["source"]["training"], methods["rebuild"]["training"]]:
            assert [row["angle"] for row in record["teachers"]] == [0, 90]
        for key in ("volume_mm3", "small_bore_area_mm2", "big_bore_area_mm2"):
            ratio = refs["P2"]["cases"][0]["p1"][key] / baseline[key]
            assert math.isclose(ratio, factor, rel_tol=.001), (factor, key, ratio)
        for name, cases, field in [("P1", refs["P1"]["queries"], "metrics"), ("P2", refs["P2"]["cases"], "p2")]:
            assert [c["angle"] for c in cases] == list(ANGLES)
            for i, ref in enumerate(cases):
                for metric in METRICS:
                    key = (factor, name, ref["angle"], metric)
                    target = ref[field][metric]
                    assert math.isfinite(target) and target > 0
                    individual = {}
                    for method, record in methods.items():
                        q = record["queries"][i]
                        assert q["angle"] == ref["angle"]
                        individual[method] = 100 * abs(q["metrics"][metric] - target) / target
                        assert math.isclose(individual[method], archived[key]["errors_pct"][method], abs_tol=1e-9)
                    errors[key] = individual["transport"] - individual["rebuild"]
                    assert math.isclose(errors[key], archived[key]["gap_pp"], abs_tol=1e-9)
    failed = sum(value > 1 for value in errors.values())
    assert len(errors) == 32 and failed == data["assessment"]["failures"]
    assert eligible == data["assessment"]["all_within_budget"]
    assert (eligible and not failed) == data["assessment"]["passes"]
    print(f"{path.name}: {32-failed}/32 within 1 pp; budget={eligible}; max gap={max(errors.values()):.6f} pp")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", nargs="*", type=Path, default=[ROOT/"runs/rod_thickness/results.json"])
    receipts = parser.parse_args().receipts
    first = verify(receipts[0])
    for path in receipts[1:]:
        rerun = verify(path)
        delta = max(abs(first[k] - rerun[k]) for k in first)
        print(f"Maximum change across runs: {delta:.8g} pp")
