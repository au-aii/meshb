"""Reconstruct the D1c paper table using the archived measurements, with no FEM dependencies."""
import argparse
import json
import math
from pathlib import Path
import statistics


RUNS = Path(__file__).resolve().parents[1]/"runs"
NAMES = {"learned": "One-shot", "geometry": "Geometry", "amr10": "Stress-weighted AMR"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_trial(method, seed, trial):
    measured = trial["measurement"]
    if trial["method"] != method or measured["seed"] != seed or measured["seconds"] <= 0:
        raise ValueError("Wrong method, seed or timing")
    if not measured["valid"]:
        return "numerical_failure"
    passes = []
    for name in ("low", "high"):
        ok = True
        if set(measured["loads"]) != {"0", "1"}:
            raise ValueError("Missing design load")
        for direction, run in measured["loads"].items():
            if len(run["steps"]) != (7 if method=="amr10" else 1) or run["final"] != run["steps"][-1]:
                raise ValueError("Incomplete frozen solve")
            if any(abs(step["elements"]-160000)>8000 for step in run["steps"]):
                raise ValueError("Element budget missed")
            ref = read(RUNS/"design_d1"/"refs"/f"{seed}_{direction}"/"certification.json")
            if not ref["valid"]:
                raise ValueError("Uncertified reference")
            ref = ref[name]
            final = run["final"]
            ok &= (abs(final["peak"]/ref["peak"]-1) <= .10
                   and math.dist(final["tip"], ref["tip"])/math.hypot(*ref["tip"]) <= .10
                   and abs(final["energy"]/ref["energy"]-1) <= .02)
        if bool(ok) != trial["check"][name+"_pass"]:
            raise ValueError("Reference decision mismatch")
        passes.append(ok)
    if all(passes):
        return "reached"
    return "reference_sensitive" if any(passes) else "budget_ceiling"


def table():
    prior = read(RUNS/"design_d1b"/"results.json")
    new = read(RUNS/"design_d1c"/"results.json")
    prep = read(RUNS/"design_d1"/"results.json")["preparation"]["serial_sum_seconds"]
    if prep != new["preparation_worker_seconds"] or prep != prior["prep_worker_seconds"]:
        raise ValueError("Preparation cost mismatch")
    lines = ["# Equal accuracy on the same six designs after one further budget",
             "", "D1 and D1b kept their registered ceilings. D1c was registered after those results and offered 160,000 tetrahedra once to all unresolved rows with certified references. Each design has two loads. Both references must satisfy 10% peak-stress, 10% displacement and 2% energy error.",
             "", "| Design | Method | Through 80k | Through 160k | First successful budget | Cumulative warm seconds |",
             "|---:|---|---|---|---:|---:|"]
    savings = {"geometry": [], "amr10": []}
    for idx in range(3):
        keys = sorted(prior["cases"][f"{idx}_learned"])
        if len(keys) != 2:
            raise ValueError("Missing design")
        for key in keys:
            learned = prior["cases"][f"{idx}_learned"][key]
            for method, name in NAMES.items():
                group = f"{idx}_{method}"
                older = prior["cases"][group][key]
                current = new["cases"][group][key]
                status, seconds, budget = older["status"], older["warm_seconds"], older["budget"]
                if status in ("budget_ceiling", "reference_sensitive"):
                    trial = read(RUNS/"design_d1c"/f"{method}_{key}.json")
                    status = verify_trial(method, int(key), trial)
                    seconds += trial["measurement"]["seconds"]
                    budget = 160000 if status == "reached" else None
                if (status, seconds, budget) != (current["status"], current["warm_seconds"], current["budget"]):
                    raise ValueError("Cumulative timing or status mismatch")
                if method in savings and status == learned["status"] == "reached":
                    savings[method].append(seconds-learned["warm_seconds"])
                lines.append(f"| {key} | {name} | {older['status']} | {status} | {budget or '—'} | {seconds:.2f} |")
    lines.extend(["", f"Preparation cost: {prep:,.2f} worker-seconds ({prep/3600:.3f} worker-hours).",
                  "", "| Comparator | Matched designs | Mean seconds saved per design | Break-even designs |",
                  "|---|---:|---:|---:|"])
    for method, diff in savings.items():
        mean = statistics.mean(diff) if diff else None
        count = math.ceil(prep/mean) if len(diff)==6 and mean and mean>0 else None
        row = new["recovery"][method]
        if row["matched"] != len(diff) or row["mean_seconds"] != mean or row["payback"] != count:
            raise ValueError("Break-even calculation mismatch")
        formatted = f"{mean:.2f}" if mean is not None else "—"
        lines.append(f"| {NAMES[method]} | {len(diff)}/6 | {formatted} | {count or '—'} |")
    lines.extend(["", "Warm time includes every unsuccessful lower-budget attempt. A dash means the six-pair recovery criterion was not met. Any recovery count is an estimate for repeated two-load analyses with this design mix, implementation, and hardware."])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write the independently verified table to the archive")
    if parser.parse_args().write:
        (RUNS/"design_d1c"/"table.md").write_text(table(), encoding="utf-8")
    else:
        print(table())
