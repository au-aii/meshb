"""Publish the registered D1 design decisions and individual accuracy trials."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.certify_design3d import report
from scripts.design_benchmark3d import METHODS, TIMES, final_gate, read_json


NAMES = {"geometry": "Geometry", "amr10": "Stress AMR", "learned": "One-shot"}
COLORS = {"geometry": "#5b6f78", "amr10": "#be5a40", "learned": "#00786e"}
STATES = {"feasible": ("#bce0d6", "F"), "violated": ("#efc0ad", "V"),
          "uncertain": ("#f3dd96", "?"), "no_recommendation": ("#e1e4e6", "-")}


def accuracy_rows(result):
    for series in range(3):
        for method in METHODS:
            rows = result["matched_accuracy"][f"{series}_{method}"]
            for seed in sorted(rows, key=int):
                yield series, seed, method, rows[seed]


def make_markdown(result):
    lines = ["# Fixed-time nonlinear design experiment", "",
             "The mass is dimensionless. A recommendation is marked feasible only when it satisfies the stress cap under both loads and both fine reference levels.", "",
             "| Sequence | Deadline (s) | Method | Evaluated | Recommended ID | Mass | Independent outcome |",
             "| ---: | ---: | --- | ---: | ---: | ---: | --- |"]
    for series in range(3):
        for deadline in TIMES:
            for method in METHODS:
                entry = result["decisions"][f"{series}_{method}"][str(deadline)]
                mass = f"{entry['mass']:.6f}" if entry["mass"] is not None else "--"
                lines.append(f"| {series + 1} | {deadline} | {NAMES[method]} | {entry['n_evaluated']} | {entry['seed'] or '--'} | {mass} | {entry['status']} |")
    lines.extend(["", "## Time to common accuracy", "",
                  "Cumulative time includes all mesh budgets tried. A budget-ceiling time is time spent without reaching the target. Startup is included in the cold time shown for successful trials. Missing time markers in the figure indicate an uncertified reference. The table retains these rows.", "",
                  "| Sequence | Design ID | Method | Outcome | First successful budget | Warm seconds spent | Cold seconds to target |",
                  "| ---: | ---: | --- | --- | ---: | ---: | ---: |"])
    for series, seed, method, row in accuracy_rows(result):
        at = row["levels"][-1]["budget"] if row["status"] == "reached" else "--"
        warm = f"{row['warm_seconds']:.2f}" if "warm_seconds" in row else "--"
        cold = f"{row['with_setup_seconds']:.2f}" if "with_setup_seconds" in row else "--"
        lines.append(f"| {series + 1} | {seed} | {NAMES[method]} | {row['status']} | {at} | {warm} | {cold} |")
    prep = result["preparation"]
    lines.extend(["", "## Preparation and recovery", "",
                  f"Summed measured preparation work was {prep['serial_sum_seconds'] / 3600:.3f} worker-hours.", "",
                  "| Compared with | Matched designs | Mean warm seconds saved | Break-even designs |",
                  "| --- | ---: | ---: | ---: |"])
    for method, row in result["recovery"].items():
        saving = f"{row['mean_saving']:.2f}" if row["mean_saving"] is not None else "--"
        count = row["payback"] if row["payback"] is not None else "--"
        lines.append(f"| {NAMES[method]} | {row['n_matched']}/{row['n_requested']} | {saving} | {count} |")
    return "\n".join(lines) + "\n"


def make_supplement_markdown(result):
    lines = [
        "# Common accuracy through the supplementary 80,000-element ceiling", "",
        "Each row is one plate under both loads. Warm seconds include unsuccessful lower budgets. "
        "For an unreached target the time describes work spent up to the ceiling.", "",
        "| Design | Method | Status at 20,000 | Final status | First successful budget | Cumulative warm seconds |",
        "| ---: | --- | --- | --- | ---: | ---: |",
    ]
    for idx in range(3):
        for method in METHODS:
            for seed, row in sorted(result["cases"][f"{idx}_{method}"].items()):
                budget = row["budget"] if row["budget"] is not None else "--"
                seconds = row["warm_seconds"]
                warm = f"{seconds:.2f}" if seconds is not None else "--"
                lines.append(f"| {seed} | {NAMES[method]} | {row['original_status']} | {row['status']} | {budget} | {warm} |")
    lines.extend(["", f"Recorded offline preparation: {result['prep_worker_seconds'] / 3600:.3f} worker-hours.", "",
                  "| Compared with | Both methods reached | Mean paired warm saving (s) | Break-even design count |",
                  "| --- | ---: | ---: | ---: |"])
    for method, row in result["recovery"].items():
        mean_saving = row["mean_saving"]
        saving = f"{mean_saving:.2f}" if mean_saving is not None else "--"
        count = row["payback"] if row["payback"] is not None else "--"
        lines.append(f"| {NAMES[method]} | {row['n_matched']}/{row['n_requested']} | {saving} | {count} |")
    lines.extend(["", "Mean saving uses only successful pairs. Break-even requires all six pairs and a positive mean saving."])
    return "\n".join(lines) + "\n"


def make_figure(result, output):
    fig, (decisions, times) = plt.subplots(1, 2, figsize=(12, 5.9), layout="constrained",
                                            gridspec_kw={"width_ratios": [1, 1.25]})
    labels = []
    for series in range(3):
        for idx, method in enumerate(METHODS):
            y = 3 * series + idx
            labels.append(f"{series + 1}   {NAMES[method]}")
            for x, deadline in enumerate(TIMES):
                row = result["decisions"][f"{series}_{method}"][str(deadline)]
                color, symbol = STATES[row["status"]]
                decisions.add_patch(Rectangle((x-.47,y-.46), .94, .92, color=color))
                decisions.text(x, y, symbol, ha="center", va="center", color="#263b40", weight="bold")
    decisions.set(xticks=range(3), xticklabels=[str(t) for t in TIMES], yticks=range(9), yticklabels=labels,
                  xlim=(-.5,2.5), ylim=(8.5,-.5), xlabel="Decision deadline (s)", title="Independently checked recommendation")
    decisions.legend(handles=[Patch(color=c,label=title) for title,(c,_) in zip(
        ["Feasible","Violated","Uncertain","No choice"],STATES.values())], ncol=2, loc="upper center",
        bbox_to_anchor=(.5,-.14), frameon=False, fontsize=8)
    seeds = sorted({int(seed) for _,seed,_,_ in accuracy_rows(result)})
    for _, seed, method, row in accuracy_rows(result):
        if "warm_seconds" not in row:
            continue
        x = seeds.index(int(seed)) + (METHODS.index(method)-1)*.2
        reached = row["status"] == "reached"
        times.plot(x, row["warm_seconds"], marker="o" if reached else "x", ms=7, color=COLORS[method], linestyle="none")
    times.set(xticks=range(len(seeds)), xticklabels=[str(s) for s in seeds], yscale="log",
              xlabel="Independent design ID", ylabel="Cumulative warm time (s, logarithmic scale)",
              title="Time spent on the common accuracy target")
    times.tick_params(axis="x", labelrotation=33)
    times.grid(axis="y", color="#dae1e2", linewidth=.6)
    handles = [plt.Line2D([],[],color=c,linewidth=3,label=NAMES[m]) for m,c in COLORS.items()]
    handles += [plt.Line2D([],[],color="#263b40",marker=marker,linestyle="none",label=label)
                for marker,label in [("o","Target reached"),("x","Spent, target unconfirmed")]]
    times.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.5,-.19), frameon=False, fontsize=8)
    for ax in (decisions, times):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/design_d1"))
    parser.add_argument("--supplement", type=Path, help="Completed D1b directory to verify and report from its saved trials.")
    args = parser.parse_args()
    saved = read_json(args.out/"results.json")
    regenerated = report(args.study, args.out, final_gate(args.study))
    if json.dumps(regenerated, sort_keys=True) != json.dumps(saved, sort_keys=True):
        raise ValueError("Design decisions differ from the original timings and reference records")
    supplementary = None
    if args.supplement is not None:
        from scripts.extend_design_accuracy3d import summarize

        supplementary = summarize(args.out, args.supplement)
        if supplementary != read_json(args.supplement/"results.json"):
            raise ValueError("Supplementary totals differ from the saved trials")
    (args.out/"table.md").write_text(make_markdown(saved), encoding="utf-8")
    make_figure(saved, args.out/"design_results.png")
    if supplementary is not None:
        (args.supplement/"table.md").write_text(make_supplement_markdown(supplementary), encoding="utf-8")
