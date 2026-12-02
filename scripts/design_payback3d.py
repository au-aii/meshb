"""D1c: one further rung on every still-unmatched D1b design with certified references."""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extend_design_accuracy3d import compare, measure_pair, summarize, verify_attempt
from scripts.design_benchmark3d import final_gate, read_json, series
from scripts.linear_data3d import digest, exclusive_output
from scripts.nonlinear_study3d import save_json

ROOT = Path(__file__).resolve().parents[1] / "runs"
D1, D1B, OUT = (ROOT / name for name in ("design_d1", "design_d1b", "design_d1c"))
BUDGET = 160000


def cases():
    previous = read_json(D1B/"results.json")
    if summarize(D1, D1B) != previous:
        raise ValueError("The registered D1b results did not reproduce")
    pending = []
    for method in ("geometry", "amr10", "learned"):
        for idx in range(3):
            for part in series(idx)[:2]:
                old = previous["cases"][f"{idx}_{method}"][str(part.seed)]
                if old["status"] in ("budget_ceiling", "reference_sensitive"):
                    refs = [read_json(D1/"refs"/f"{part.seed}_{k}"/"certification.json") for k in (0, 1)]
                    if not all(r["valid"] for r in refs):
                        raise ValueError("Uncertified reference")
                    pending.append((method, part, refs))
    if [(m,p.seed) for m,p,_ in pending] != [("geometry",701000),("amr10",700000)]:
        raise ValueError("The source differs from the registered cohort")
    return previous, pending


def fingerprint(study):
    return dict(gate=final_gate(study), d1=digest(D1/"results.json"), d1b=digest(D1B/"results.json"),
                source=digest(Path(__file__)), budget=BUDGET, host=os.environ.get("COMPUTERNAME"))


def load_attempt(path, config, part, references):
    saved = read_json(path)
    if saved["config"] != config:
        raise ValueError("Stale or foreign D1c attempt")
    verify_attempt(saved, part, BUDGET, references)
    return saved


def run_worker(study, method, started):
    _, pending = cases()
    _, part, refs = next(item for item in pending if item[0] == method)
    cfg = fingerprint(study)
    target = OUT/f"{method}_{part.seed}.json"
    if target.exists():
        load_attempt(target, cfg, part, refs)
        return
    startup = time.perf_counter()-started
    print(f"Starting both loads: {method}, {part.seed}, {BUDGET} tetrahedra", flush=True)
    measurement = measure_pair(part, method, BUDGET, None)
    start = time.perf_counter()
    score = compare(measurement, refs)
    saved = dict(config=cfg, method=method, measurement=measurement, check=score,
                 scoring_seconds=time.perf_counter()-start, startup_seconds=startup)
    verify_attempt(saved, part, BUDGET, refs)
    save_json(target, saved)
    print(f"Saved {target.name}: {score}", flush=True)


def report(study):
    old, pending = cases()
    cfg = fingerprint(study)
    records = old["cases"]
    for method, part, refs in pending:
        saved = load_attempt(OUT/f"{method}_{part.seed}.json", cfg, part, refs)
        idx = (part.seed-700000)//1000
        row = records[f"{idx}_{method}"][str(part.seed)]
        row["d1b_status"] = row["status"]
        row["warm_seconds"] += saved["measurement"]["seconds"]
        check = saved["check"]
        if not check["valid"]:
            row["status"] = "numerical_failure"
        elif check["high_pass"] and check["low_pass"]:
            row.update(status="reached", budget=BUDGET)
        elif check["high_pass"] != check["low_pass"]:
            row["status"] = "reference_sensitive"
        else:
            row["status"] = "budget_ceiling"
    results = {}
    prep = old["prep_worker_seconds"]
    for method in ("geometry", "amr10"):
        differences = {}
        for idx in range(3):
            for key, baseline in records[f"{idx}_{method}"].items():
                learned = records[f"{idx}_learned"][key]
                if baseline["status"] == learned["status"] == "reached":
                    differences[key] = baseline["warm_seconds"]-learned["warm_seconds"]
        saving = statistics.mean(differences.values()) if differences else None
        results[method] = dict(matched=len(differences), paired_savings=differences, mean_seconds=saving,
                               payback=math.ceil(prep/saving) if len(differences)==6 and saving>0 else None)
    return dict(config=cfg, cases=records, recovery=results, preparation_worker_seconds=prep,
                original_d1b_recovery=old["recovery"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--worker", choices=("geometry", "amr10"), help=argparse.SUPPRESS)
    parser.add_argument("--started", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(args.study, args.worker, args.started)
    else:
        with exclusive_output(OUT/"single_timing_process"):
            if not args.report_only:
                _, pending = cases()
                for method, _, _ in pending:
                    subprocess.run([sys.executable, __file__, "--study", str(args.study.resolve()),
                                    "--worker", method, "--started", str(time.perf_counter())], check=True)
            result = report(args.study)
            save_json(OUT/"results.json", result)
            print(result["recovery"], flush=True)
