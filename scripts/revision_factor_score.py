"""Independently solve the eight frozen fields per R1 load, then re-score the 2x2 study."""
import json
import time

from revision_factor_physics import TEST, activate, arguments, config, file_hash, read

CELLS = ("fixed_distance", "fixed_trained", "selected_distance", "selected_trained")
METRICS = ("peak", "tip", "energy")


def variants(cell):
    return [cell] if cell.endswith("distance") else [f"{cell}_{i}" for i in range(3)]


def frozen_for(out, arm, key, prob):
    model = out / "models" / arm / "model.json"
    rec = read(model)
    pred = rec["predictions"][key]
    field = model.with_name(key + ".npy")
    if (rec["config"]["registration"] != file_hash(out / "registration.json")
            or pred["problem"] != prob.to_json() or file_hash(field) != pred["sha256"]):
        raise ValueError(f"Frozen model or input differs: {arm}/{key}")
    return field, pred["sha256"]


def fields(out):
    import numpy as np
    from scripts.benchmark_solver3d import save_json
    from scripts.holdout3d import target_problem, physics, NumericalFailure
    from scripts.linear_data3d import exclusive_output
    from scripts.nonlinear_study3d import BUDGET, measure, summarize
    for s in TEST:
        for d in (0, 1):
            key = f"{s}_{d}"
            prob = target_problem(s, d, False)
            with exclusive_output(out / "solves" / key):
                path = out / "solves" / key / "fields.json"
                cfg = dict(registration=file_hash(out / "registration.json"), problem=prob.to_json())
                state = read(path) if path.exists() else dict(config=cfg, solves={})
                if cfg != state["config"]:
                    raise ValueError("Registered predictions or inputs changed")
                for arm in [name for cell in CELLS for name in variants(cell)]:
                    field, digest = frozen_for(out, arm, key, prob)
                    if arm in state["solves"]:
                        if state["solves"][arm]["field_hash"] != digest:
                            raise ValueError("Field differs from the evaluated prediction")
                        continue
                    try:
                        np.random.seed(0)
                        start = time.perf_counter()
                        sol = physics(measure, prob, np.load(field, allow_pickle=False))
                        row = physics(summarize, sol, time.perf_counter() - start)
                        if abs(row["elements"] - BUDGET) > .05 * BUDGET:
                            raise NumericalFailure("outside 5000 ±5%")
                        result = dict(valid=True, **row)
                    except NumericalFailure as exc:
                        result = dict(valid=False, reason=str(exc))
                    state["solves"][arm] = dict(field_hash=digest, **result)
                    save_json(path, state)
                print(key, "all fields evaluated", flush=True)


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def case(out, s, d):
    from scripts.holdout3d import target_problem
    from scripts.nonlinear_study3d import errors, convergence, BUDGET
    from scripts.summarize_headroom3d import reference_matches
    key = f"{s}_{d}"
    prob = target_problem(s, d, False)
    folder = out / "data" / key
    status = read(folder / "status.json")
    field_state = read(out / "solves" / key / "fields.json")
    if field_state["config"] != dict(registration=file_hash(out / "registration.json"), problem=prob.to_json()):
        raise ValueError("Scores do not match the registered query")
    for cell in CELLS:
        for arm in variants(cell):
            model = read(out / "models" / arm / "model.json")
            if (model["config"]["registration"] != file_hash(out / "registration.json")
                    or model["predictions"][key]["problem"] != prob.to_json()
                    or field_state["solves"][arm]["field_hash"] != model["predictions"][key]["sha256"]):
                raise ValueError(f"Scored field or input differs: {key}/{arm}")
    if not status["valid"]:
        refpath = folder / "reference.json"
        ref = read(refpath) if refpath.exists() else {}
        return dict(valid=False, reason=status["reason"], levels=ref.get("ref_levels"),
                    reference_change=ref.get("decision"))
    data = read(folder / "data.json")
    if not data["valid"] or not reference_matches(folder / "reference.json", data["reference_hash"]):
        raise ValueError("Certified reference has changed")
    ref = read(folder / "reference.json")
    low, high = [ref["solves"][str(n)] for n in ref["ref_levels"]]
    if convergence(low, high) != ref["decision"] or data["config"]["problem"] != ref["problem"]:
        raise ValueError("Reference identity or convergence mismatch")
    if data["config"]["problem"] != json.loads(prob.to_json()):
        raise ValueError("Reference for a different target")
    amrs = {n: data["baseline"][n] for n in ("amr3", "amr10")}
    if any(abs(v["elements"] - BUDGET) > .05 * BUDGET for v in amrs.values()):
        return dict(valid=False, reason="AMR outside 5000 ±5%")
    best = min(amrs, key=lambda arm: errors(amrs[arm], high)["peak"])
    base = errors(amrs[best], high)
    coarse = min(errors(t, low)["peak"] for t in amrs.values())
    threshold = max(.02, 2 * ref["decision"]["peak"])
    cells = {}
    for cell in CELLS:
        rows = [field_state["solves"][arm] for arm in variants(cell)]
        failed = [r["reason"] for r in rows if not r["valid"]]
        if failed:
            cells[cell] = dict(valid=False, passed=False, reasons=failed)
            continue
        if any(abs(r["elements"] - BUDGET) > .05 * BUDGET for r in rows):
            raise ValueError("Budget mismatch in a valid result")
        individual = []
        for row in rows:
            e = errors(row, high)
            elo = errors(row, low)
            individual.append(dict(**e, elements=row["elements"], gain=base["peak"] - e["peak"],
                tip_penalty=e["tip"] - base["tip"], energy_penalty=e["energy"] - base["energy"],
                coarse_gain=coarse - elo["peak"], coarse_errors=elo))
        avg = {m: mean(individual, m) for m in individual[0] if m != "coarse_errors"}
        checks = dict(peak_margin=avg["gain"] > threshold, coarse_peak=avg["coarse_gain"] > 0,
                      tip=avg["tip_penalty"] <= .01, energy=avg["energy_penalty"] <= .01)
        cells[cell] = dict(valid=True, passed=all(checks.values()), reasons=[k for k, ok in checks.items() if not ok],
                           values=avg, by_seed=individual)
    return dict(valid=True, levels=ref["ref_levels"], reference_change=ref["decision"], threshold=threshold,
                amr=best, amr_errors=base, amr_elements=amrs[best]["elements"], cells=cells)


def summary(out):
    from scripts.benchmark_solver3d import save_json
    cases = {f"{s}_{d}": case(out, s, d) for s in TEST for d in (0, 1)}
    by_cell = {}
    for cell in CELLS:
        plates = {}
        for s in TEST:
            rows = [cases[f"{s}_{d}"] for d in (0, 1)]
            reasons = {str(i): (r["cells"][cell]["reasons"] if r["valid"] else [r["reason"]])
                       for i, r in enumerate(rows)}
            valid = all(r["valid"] and r["cells"][cell]["valid"] for r in rows)
            values = ({k: mean([r["cells"][cell]["values"] for r in rows], k)
                       for k in rows[0]["cells"][cell]["values"]} if valid else {})
            plates[str(s)] = dict(valid=valid, passed=not any(reasons.values()), reasons=reasons, values=values)
        valid = [p["values"] for p in plates.values() if p["valid"]]
        by_cell[cell] = dict(n_joint=sum(p["passed"] for p in plates.values()), eligible_for_means=len(valid),
                             means={k: mean(valid, k) for k in valid[0]} if valid else {}, plates=plates)
    comparisons = {
        "teacher_at_distance": (-1, 0, 1, 0), "teacher_at_trained": (0, -1, 0, 1),
        "metric_at_fixed": (-1, 1, 0, 0), "metric_at_selected": (0, 0, -1, 1),
        "teacher_main": (-.5, -.5, .5, .5), "metric_main": (-.5, .5, -.5, .5),
        "interaction": (1, -1, -1, 1)}
    contrasts = {}
    for name, coefficients in comparisons.items():
        terms = [(by_cell[k]["plates"], a) for k, a in zip(CELLS, coefficients) if a]
        plates = {}
        for s in map(str, TEST):
            vals = {"joint": sum(a * int(p[s]["passed"]) for p, a in terms)}
            if all(p[s]["valid"] for p, _ in terms):
                vals.update({k: sum(a * p[s]["values"][k] for p, a in terms) for k in METRICS})
            plates[s] = vals
        complete = [r for r in plates.values() if "peak" in r]
        contrasts[name] = dict(joint_count=sum(v["joint"] for v in plates.values()), n_paired=len(complete),
                               mean_error_difference={k: mean(complete, k) for k in METRICS} if complete else {},
                               paired_plate_differences=plates)
    dest = out / "results.json"
    result = dict(registration=file_hash(out / "registration.json"), n_plates=len(TEST),
                  n_loads=len(cases), cases=cases, cells=by_cell, contrasts=contrasts)
    save_json(dest, result)
    table(out, result)
    print("Joint passes", {k: v["n_joint"] for k, v in by_cell.items()}, flush=True)


def table(out, result):
    labels = dict(fixed_distance="固定候補・固定距離", fixed_trained="固定候補・学習距離",
                  selected_distance="採点選択・固定距離", selected_trained="採点選択・学習距離")
    labels.update(teacher_at_distance="採点選択の効果（固定距離）", teacher_at_trained="採点選択の効果（学習距離）",
                  metric_at_fixed="距離学習の効果（固定候補）", metric_at_selected="距離学習の効果（採点選択）",
                  teacher_main="採点選択の主効果", metric_main="距離学習の主効果", interaction="交互作用")
    text = ["# R1　訓練範囲内の新しい6形状での4条件比較", "",
            "各板に、訓練角度範囲内・範囲外の荷重を1件ずつ加えた。学習距離は3学習シードの誤差を荷重内で平均した。"
            "応力・たわみ・エネルギーは最細参照に対する相対誤差（%）。",
            "", "| 教師・距離 | 両荷重合格（枚） | 平均に含む枚数 | 応力 | たわみ | エネルギー | AMRからの応力改善（ポイント） | 平均要素数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def decimal(values, k, multiplier=100):
        return f"{multiplier * values[k]:.3f}" if k in values else "—"
    for k, r in result["cells"].items():
        v = r["means"]
        values = [decimal(v, m) for m in (*METRICS, "gain")] + [decimal(v, "elements", 1)]
        text.append(f"| {labels[k]} | {r['n_joint']}/6 | {r['eligible_for_means']} | " + " | ".join(values) + " |")
    text.append("")
    for cell in ("fixed_trained", "selected_trained"):
        counts = []
        for seed in range(3):
            count = 0
            for s in TEST:
                passed = []
                for d in (0, 1):
                    row = result["cases"][f"{s}_{d}"]
                    if not row["valid"] or not row["cells"][cell]["valid"]:
                        passed.append(False)
                        continue
                    v = row["cells"][cell]["by_seed"][seed]
                    passed.append(v["gain"] > row["threshold"] and v["coarse_gain"] > 0
                                  and v["tip_penalty"] <= .01 and v["energy_penalty"] <= .01)
                count += all(passed)
            counts.append(str(count))
        text.append(f"補足として各学習シードに個別に同じ基準を適用すると、{labels[cell]}はシード0、1、2の順に"
                    + "、".join(counts) + "枚が両荷重で合格した。")
    text.extend(["", "対応差は、候補を採点して選んだ場合から固定候補を、距離を学習した場合から固定距離を引いた値。"
                 "誤差はポイントで、負値が改善を表す。", "",
                 "| 対応差 | 両荷重合格の枚数差 | 比較できた枚数 | 応力 | たわみ | エネルギー |",
                 "|---|---:|---:|---:|---:|---:|"])
    for k, r in result["contrasts"].items():
        values = [decimal(r["mean_error_difference"], m) for m in METRICS]
        text.append(f"| {labels[k]} | {r['joint_count']:+g} | {r['n_paired']} | " + " | ".join(values) + " |")
    text.extend(["", "各欄は板の両荷重で合格したかを示す。未達の場合は荷重0または1と該当基準を記す。", "",
                 "| 板 | " + " | ".join(labels[k] for k in CELLS) + " |", "|---|---|---|---|---|"])
    reason_names = dict(peak_margin="応力改善幅", coarse_peak="粗い参照での応力改善", tip="たわみ", energy="エネルギー")
    for s in TEST:
        values = []
        for cell in CELLS:
            p = result["cells"][cell]["plates"][str(s)]
            reasons = [f"荷重{d} " + "・".join(reason_names.get(x, x) for x in reason)
                       for d, reason in p["reasons"].items() if reason]
            values.append("合格" if p["passed"] else "、".join(reasons))
        text.append(f"| {s} | " + " | ".join(values) + " |")
    text.extend(["", "荷重ごとの参照解の細分化差と判定は [results.json](results.json) に、物理量の原数値は "
                 "[参照・AMR記録](data) と [予測メッシュのFEM記録](solves) にある。", ""])
    (out / "table.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("phase", choices=("solve", "summary"))
    args = parser.parse_args()
    activate(args.source)
    if read(args.out / "registration.json")["files"] != config(args.source, args.out)["files"]:
        raise ValueError("Evaluation source changed")
    (fields if args.phase == "solve" else summary)(args.out)
