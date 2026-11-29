"""Generate final evidence tables from all preregistered cases, explicitly retaining missing cases."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.holdout3d import GROUPS,calculate,interval
from scripts.linear_data3d import digest
from scripts.benchmark_solver3d import save_json
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(root,amber):
    report=calculate(root)
    if report!=read(root/"results.json"):
        raise ValueError("Stored final report does not match the original measurements")
    other=read(amber/"results.json")
    if (other["stage"]!="final" or other["freeze_hash"]!=digest(root/"freeze.json")
            or len(other["cases"])!=144):
        raise ValueError("AMBER results are not the paired final cohort")
    groups={}
    for band,seeds in GROUPS.items():
        for d in (0,1):
            key=band+("_angle_in" if d==0 else "_angle_out")
            group=report["cohorts"][key]
            rows={}
            for shape in seeds:
                case=f"{shape}_{d}"
                record=group["cases"][case]
                if not record["valid"]:
                    rows[case]=dict(valid=False,reason=record["reason"])
                    continue
                state=read(root/"models"/"fem"/case/"result.json")
                scores=state["solves"]
                by_method={}
                def fold(values):
                    return {metric:float(np.mean([v[metric] for v in values])) for metric in ("peak","tip","energy")}
                for name in ("uniform","geometry","amr0","amr3","amr10"):
                    by_method[name]=dict(scores[name]["errors"])
                by_method["strong_amr"]=dict(scores[record["strong"]]["errors"])
                for teacher in ("amr","improved"):
                    by_method["student_"+teacher]=fold([scores[f"{teacher}_{s}"]["errors"] for s in range(3)])
                external=[other["cases"][f"{case}_s{s}"] for s in range(3)]
                if all(v["valid"] for v in external):
                    by_method["amber"]=fold([v["errors"] for v in external])
                budgets={}
                for n in ("uniform","geometry","amr0","amr3","amr10","strong_amr","student_amr","student_improved"):
                    names=[record["strong"]] if n=="strong_amr" else [n]
                    if n.startswith("student_"):
                        names=[f"{n[8:]}_{s}" for s in range(3)]
                    budgets[n]=dict(elements=float(np.mean([scores[v]["elements"] for v in names])),
                                    dofs=float(np.mean([scores[v]["dofs"] for v in names])))
                if "amber" in by_method:
                    budgets["amber"]=dict(elements=float(np.mean([v["solve"]["elements"] for v in external])),
                                          dofs=float(np.mean([v["solve"]["dofs"] for v in external])))
                rows[case]=dict(valid=True,means=by_method,budgets=budgets,reference_drift=state["reference_change"],
                    threshold=state["threshold"],element_range=[min(v["elements"] for v in scores.values()),
                    max(v["elements"] for v in scores.values())],amr_choice=record["strong"],
                    amber_failures=[s for s,v in enumerate(external) if not v["valid"]])
            methods={}
            for name in ("uniform","geometry","amr0","amr3","amr10","strong_amr","student_amr","student_improved","amber"):
                values=[v["means"][name] for v in rows.values() if name in v.get("means",{})]
                sizes=[v["budgets"][name] for v in rows.values() if name in v.get("budgets",{})]
                methods[name]=dict(n=len(values),mean_elements=float(np.mean([s["elements"] for s in sizes])) if sizes else None,
                                   mean_dofs=float(np.mean([s["dofs"] for s in sizes])) if sizes else None,errors={m:interval([e[m] for e in values]) for m in ("peak","tip","energy")} if values else {})
            valid=[v for v in rows.values() if v["valid"]]
            deltas=[v["means"]["amber"]["peak"]-v["means"]["student_improved"]["peak"] for v in valid if "amber" in v["means"]]
            external=other["paired_by_shape_and_load"][f"{band}_{d}"]
            rebuilt=interval(deltas) if deltas else None
            recorded=external["amber_minus_proposed_peak"]
            if (external["n_paired"]!=len(deltas) or external["n_requested"]!=len(seeds)
                    or (rebuilt is None)!=(recorded is None)
                    or (rebuilt is not None and not np.allclose(rebuilt,recorded,rtol=0,atol=1e-12))):
                raise ValueError("Published AMBER contrast does not match the paired case scores")
            groups[key]=dict(status="undecided" if group["valid"]!=group["n_shapes"] else ("pass" if group["passed"] else "fail"),
                valid=group["valid"],requested=group["n_shapes"],methods=methods,paired=group["means_with_ci"],
                seed_gains=group["seed_gain"],strong_choice_counts={i:sum(c["amr_choice"]==i for c in valid) for i in ("amr3","amr10")},
                amber_contrast=dict(n_paired=len(deltas),n_requested=len(seeds),amber_minus_proposed_peak=rebuilt),cases=rows)
    return dict(passed=report["passed"],config=dict(freeze=digest(root/"freeze.json"),
                results=digest(root/"results.json"),external=digest(amber/"results.json")),groups=groups)


def markdown(summary):
    def fmt(x):
        return f"{100*x:.2f}" if x is not None else "—"
    def ci(x):
        return f"{fmt(x[0])} [{fmt(x[1])}, {fmt(x[2])}]" if x else "—"
    lines=["# Final nonlinear transfer measurements","",
           "Means and two-sided 95% percentile intervals resample physical plates within each group. "
           "The three fitted models are averaged within a plate. Differences are percentage points.","",
           "| Shape / load band | Valid plates | Strong AMR peak error (%) | One-shot peak error (%) | AMR minus one-shot (pp), 95% CI | Margin above reference threshold (pp), 95% CI | Decision |",
           "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name,g in summary["groups"].items():
        a=g["methods"]["strong_amr"]["errors"].get("peak")
        b=g["methods"]["student_improved"]["errors"].get("peak")
        lines.append(f"| {name} | {g['valid']}/{g['requested']} | {fmt(a[0] if a else None)} | {fmt(b[0] if b else None)} | {ci(g['paired'].get('gain'))} | {ci(g['paired'].get('margin'))} | {g['status']} |")
    lines+=["","| Shape / load band | AMR-label minus scored-label error (pp) | Displacement penalty (pp) | Energy penalty (pp) | Wrong-load minus correct-load error (pp) | AMBER minus one-shot (pp), 95% CI | AMBER paired plates |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,g in summary["groups"].items():
        metrics=[g["paired"].get(k) for k in ("label_gain","tip_penalty","energy_penalty","swap_gain")]
        a=g["amber_contrast"]
        lines.append(f"| {name} | "+" | ".join(fmt(v[0] if v else None) for v in metrics)+f" | {ci(a['amber_minus_proposed_peak'])} | {a['n_paired']}/{a['n_requested']} |")
    lines+=["","Mean budgets across paired plates. Model seeds are averaged within each plate.","",
            "| Group | Method | Plates | Tetrahedra | Displacement DOFs |","| --- | --- | ---: | ---: | ---: |"]
    for group, entry in summary["groups"].items():
        for name, row in entry["methods"].items():
            def count(value):
                return f"{value:,.1f}" if value is not None else "n/a"
            lines.append(f"| {group} | {name} | {row['n']} | {count(row['mean_elements'])} | {count(row['mean_dofs'])} |")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs/holdout_f1"))
    p.add_argument("--amber",type=Path,default=Path("runs/amber_fit_s2"))
    args=p.parse_args()
    result=summarize(args.root,args.amber)
    save_json(args.root/"paper_summary.json",result)
    (args.root/"table.md").write_text(markdown(result),encoding="utf-8")

