"""Verify numerical receipts and report the two paired plate experiments."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import revision_location as exp
from scripts.benchmark_solver3d import save_json


def score(candidate, reference):
    distance = float(np.linalg.norm(np.subtract(candidate["xyz"], reference["xyz"])))
    sign_error = candidate["peak"] / reference["peak"] - 1
    hole = candidate["hole"] == reference["hole"]
    face = candidate["face"] == reference["face"]
    return dict(candidate=candidate, abs_stress_error=abs(candidate["peak"] - reference["peak"]),
                signed_relative_error=sign_error, abs_relative_error=abs(sign_error),
                distance=distance, distance_over_thickness=distance / exp.T, correct_hole=hole,
                correct_face=face, joint=bool(hole and face and distance <= .1 * exp.T and abs(sign_error) <= .1))


def check_shear():
    prob = exp.specimen(exp.DEV, 0)
    p, t = exp.mesh_at_budget3d(prob, exp.heuristic_field3d(prob), 1000)
    shear = .125
    exact = shear * np.sqrt(3 + shear ** 2) / (2 * (1 + .3))
    for mesh in (exp.linear_geometry(p, t), exp.p2_geometry(prob, 1000)):
        u = np.zeros_like(mesh.xyz)
        u[:, 0] = shear * mesh.xyz[:, 1]
        actual = exp.centroid_stress(prob, mesh, u)["peak"]
        if not np.isclose(actual, exact, rtol=1e-12, atol=1e-14):
            raise ValueError(f"Element-centroid stress failed the constant-shear test: {actual} vs {exact}")


def checked(path, problem, budget):
    raw = exp.read(path)
    if raw["problem"] != problem or raw["protocol"] != exp.protocol_hash():
        raise ValueError(f"Provenance mismatch in {path}")
    row = raw["result"]
    if abs(row["elements"] - budget) > .05 * budget or row["stats"]["relative_residual"] >= 1e-8:
        raise ValueError(f"Budget or solver residual outside tolerance: {path}")
    for which in ("nodal", "centroid"):
        peak = row[which]
        top = max(peak["by_hole"], key=lambda h: peak["by_hole"][h]["peak"])
        if top != peak["hole"] or peak["peak"] != peak["by_hole"][top]["peak"]:
            raise ValueError(f"Inconsistent spatial peak: {path}")
    return row


def report(out):
    dev = exp.read(out / "development.json")
    freeze = exp.read(exp.FROZEN / "runs" / "holdout_f1" / "freeze.json")
    by_case, by_plate = {}, {}
    for seed in exp.TEST:
        rows = []
        for load, angle_index in enumerate(dev["indices"]):
            key = f"{seed}_{load}"
            folder = out / key
            problem = json.loads(exp.specimen(seed, angle_index).to_json())
            if dev["inputs"][str(seed)][load] != problem:
                raise ValueError("Confirmatory geometry or angle changed")
            dec = exp.read(folder / "reference.json")
            levels = dec["levels"]
            if levels not in [list(pair) for pair in zip(exp.LEVELS, exp.LEVELS[1:])]:
                raise ValueError("Reference levels are not consecutive")
            trajectory = {}
            for n in exp.LEVELS[:exp.LEVELS.index(levels[-1]) + 1]:
                result = checked(folder / f"p2_{n}.json", problem, n)
                trajectory[str(n)] = {k:result[k] for k in ("elements", "peak", "peak_xyz", "energy", "nodal", "centroid")}
            low, high = [trajectory[str(n)] for n in levels]
            expected = exp.reference_decision(low, high)
            if expected != {k:dec[k] for k in expected} or (not dec["certified"] and levels[-1] != exp.LEVELS[-1]):
                raise ValueError("Premature or inconsistent reference stopping decision")
            earlier = list(trajectory.values())[:-1]
            if any(exp.reference_decision(a, b)["certified"] for a, b in zip(earlier, earlier[1:])):
                raise ValueError("Reference continued after preregistered stopping")
            candidates = {}
            for s in range(3):
                name = f"improved_{s}"
                row = checked(folder / f"{name}.json", problem, 5000)
                if row["model_hash"] != freeze["models"][name] or len(row["field_hash"]) != 64:
                    raise ValueError("Candidate is not the specified frozen model")
                candidates[str(s)] = dict(elements=row["elements"], field_hash=row["field_hash"],
                                          nodal=score(row["nodal"], high["nodal"]),
                                          centroid=score(row["centroid"], high["centroid"]))
            by_case[key] = dict(problem=problem, angles=exp.ANGLES[angle_index], decision=dec,
                                reference=trajectory, candidates=candidates)
            rows.append((dec, high, candidates))
        certified = all(dec["certified"] for dec, _, _ in rows)
        def switch(method):
            return rows[0][1][method]["hole"] != rows[1][1][method]["hole"]
        by_plate[str(seed)] = dict(reference_certified=certified, reference_hole_switch=switch("nodal"),
            certified_switch=certified and switch("nodal"), centroid_highest_level_switch=switch("centroid"),
            by_seed={str(s):dict(both_holes=all(c[str(s)]["nodal"]["correct_hole"] for _, _, c in rows),
                                 both_joint=all(c[str(s)]["nodal"]["joint"] for _, _, c in rows)) for s in range(3)})
    by_load = {}
    for load in (0, 1):
        cases = [by_case[f"{plate}_{load}"] for plate in exp.TEST]
        valid = [case for case in cases if case["decision"]["certified"]]
        checks = {}
        for quantity in ("nodal", "centroid"):
            samples = [item[quantity] for case in valid for item in case["candidates"].values()]
            errors = [s["signed_relative_error"] for s in samples]
            checks[quantity] = dict(n_predictions=len(samples), correct_hole=sum(s["correct_hole"] for s in samples),
                                    same_half=sum(s["correct_face"] for s in samples), joint=sum(s["joint"] for s in samples),
                                    signed_error_range=[min(errors), max(errors)] if errors else None)
        by_load[str(load)] = dict(angles=cases[0]["angles"], n_certified_plates=len(valid), **checks)
    return dict(protocol_sha256=exp.protocol_hash(), frozen_fem_sha256=exp.PHYSICS, study="L1",
                denominator_plates=len(exp.TEST), by_plate=by_plate, by_case=by_case, by_load=by_load)


def markdown(result):
    text = ["# 荷重方向を変えたときの危険位置", "",
            "小さい穴 L を固定端側、大きい穴 R を上側縁近くに置いた。右穴は学習時の半径上限0.145を超える。"
            "2枚の確認板では、各板の形状・境界・荷重の大きさを固定し、右端荷重の傾斜だけを変えた。結果はこの形状・荷重の外挿試験に限る。", "",
            "比較する応力は有限変形後の Cauchy 応力から求めた von Mises 応力で、位置は変形前の座標で示した。距離は予測位置から最細参照位置までの3次元直線距離を厚さ0.4で割った値。両穴の優勢度は (第1ピーク−第2ピーク)/第1ピーク。厚さ半分の上・下は z=0.2 で区切った。", "",
            "| 板 | 傾斜 | P2 予算 | 参照合格 | 優勢穴・半分 | 穴間差 | 参照ピーク | 2水準の応力差 | 2水準の距離/厚さ | 重心抽出の優勢穴・半分 |",
            "|---|---:|---|---|---|---:|---:|---:|---:|---|"]
    def place(x):
        return x["hole"] + (" 上" if x["face"] == "upper" else " 下")
    for key, case in result["by_case"].items():
        dec = case["decision"]
        high = case["reference"][str(dec["levels"][-1])]
        r = high["nodal"]
        text.append(f"| {key.split('_')[0]} | {case['angles'][1]}° | {' → '.join(map(str,dec['levels']))} | "
                    f"{'合格' if dec['certified'] else '未確定'} | {place(r)} | {r['gap']:.1%} | "
                    f"{r['peak']:.6f} | {dec['peak']:.2%} | {dec['location']/exp.T:.3f} | {place(high['centroid'])} |")
    text += ["", "| 板 | 傾斜 | シード | P1 要素数 | 予測位置 | 最大応力 | 参照からの相対差 | 距離/厚さ | 同時合格 |",
             "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for key, case in result["by_case"].items():
        for seed, item in case["candidates"].items():
            n = item["nodal"]
            text.append(f"| {key.split('_')[0]} | {case['angles'][1]}° | {seed} | {item['elements']} | "
                        f"{place(n['candidate'])} | {n['candidate']['peak']:.6f} | {n['signed_relative_error']:+.1%} | "
                        f"{n['distance_over_thickness']:.3f} | {'達成' if n['joint'] else '未達'} |")
    plates = list(result["by_plate"].values())
    text += ["", f"登録2枚のうち、両荷重の参照が合格して穴の切替を確認したのは {sum(r['certified_switch'] for r in plates)}/2 枚。",
             "同時合格には、正しい穴と厚さ半分、3次元距離 ≤0.10板厚、最大応力誤差 ≤10% のすべてを要求した。"]
    for seed in range(3):
        ss = [plate["by_seed"][str(seed)] for plate in plates if plate["reference_certified"]]
        text.append(f"シード{seed}では、参照が両荷重とも合格した板のうち、両荷重で穴を当てたのは "
                    f"{sum(x['both_holes'] for x in ss)}/{len(ss)} 枚、両荷重で同時合格したのは "
                    f"{sum(x['both_joint'] for x in ss)}/{len(ss)} 枚。")
    text += ["", "## 応力抽出を変えた場合", "",
             "要素の重心で個々の変位勾配から Cauchy 応力を算出した。各行の3件は学習シード0, 1, 2。"
             "参照の認定条件は節点平均応力に対して適用した。重心値は感度確認に限る。", "",
             "| 板 | 傾斜 | 重心参照位置 | 重心参照ピーク | 重心参照に対する3シードの相対差 | 3シードの予測穴 |",
             "|---|---:|---|---:|---|---|"]
    for key, case in result["by_case"].items():
        high = case["reference"][str(case["decision"]["levels"][-1])]["centroid"]
        preds = [item["centroid"] for item in case["candidates"].values()]
        text.append(f"| {key.split('_')[0]} | {case['angles'][1]}° | {place(high)} | {high['peak']:.6f} | "
                    + " / ".join(f"{n['signed_relative_error']:+.1%}" for n in preds)
                    + " | " + " / ".join(n["candidate"]["hole"] for n in preds) + " |")
    text.append("")
    for load in result["by_load"].values():
        n, c = load["nodal"], load["centroid"]
        text.append(f"傾斜{load['angles'][1]}°の認定済み{load['n_certified_plates']}枚×3シードについて、"
                    f"危険穴の一致は節点平均で{n['correct_hole']}/{n['n_predictions']}件、"
                    f"同じ変位解の要素重心で{c['correct_hole']}/{c['n_predictions']}件。")
    text += ["", "各荷重・各シードの両穴の数値、基準座標、および認定に使った全水準は results.json に収録した。",
             "", "## 再現", "",
             "85b960a の作業コピーを環境変数 MESHB_FROZEN_SOURCE に指定し、元実験の CUDA・PyTorch 環境から実行する。"
             "実験コードはこの原稿側の scripts/ にある。新しい保存先を --out で指定できる。以下は PowerShell の例。", "",
             "```powershell", "$dest = 'runs/replay_location'", "python -B scripts/revision_location.py development --out $dest",
             "python -B scripts/revision_location.py candidates --out $dest", "foreach ($plate in 920410,920411) {",
             "    foreach ($load in 0,1) {", "        python -B scripts/revision_location.py reference --seed $plate --load $load --out $dest",
             "    }", "}", "python -B scripts/revision_location_report.py --out $dest",
             "python -B scripts/revision_location_report.py --out $dest --check", "```"]
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=exp.OUT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = report(args.out)
    path, table = args.out / "results.json", args.out / "table.md"
    if args.check:
        check_shear()
        if exp.read(path) != json.loads(json.dumps(result)) or table.read_text(encoding="utf-8") != markdown(result):
            sys.exit("Computed report differs from the archived output")
        print("Verified all registered plates, candidates, reference levels, decisions, tables and exact shear check.")
    else:
        save_json(path, result)
        table.write_text(markdown(result), encoding="utf-8")
