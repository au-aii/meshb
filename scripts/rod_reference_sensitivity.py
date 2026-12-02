"""Rescore the frozen 60-degree ROD1 fields using both independent references."""

import json
from pathlib import Path


RUNS = Path(__file__).resolve().parents[1] / "runs"


def read_case(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    p1 = read_case(RUNS / "rod1_final/60_100000_uniform.json")
    p2_series = read_case(RUNS / "rod_p2/results.json")
    p2, = (row for row in p2_series["cases"] if row["angle"] == 60 and row["budget"] == 24000)
    print("reference   tets  method      displacement error (%)   web P95 error (%)")
    for label, reference in (("P1", p1["metrics"]), ("P2", p2["p2"])):
        for budget in (12000, 24000):
            for method in ("uniform", "adaptive"):
                case = read_case(RUNS / f"rod1_final/60_{budget}_{method}.json")
                errors = [100 * abs(case["metrics"][key] / reference[key] - 1)
                          for key in ("displacement_mm", "web_p95_mpa")]
                print(f"{label:>9} {case['elements']:6}  {method:9} {errors[0]:22.3f} {errors[1]:19.3f}")


if __name__ == "__main__":
    main()
