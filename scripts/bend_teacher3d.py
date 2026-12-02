"""Compare equal-cost nonlinear teacher searches on the frozen N3 cohort."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.nonlinear_study3d import (ANGLES, BUDGET, GX, GY, GZ, measure, errors, summarize,
                                      save_json, specimen, convergence)
from scripts.linear_data3d import digest, exclusive_output
from scripts.teacher_headroom3d import all_candidates, study_case
from scripts.summarize_headroom3d import reference_matches
from meshb3d.geometry import T, W
import numpy as np

SEEDS = (1103, 1104)
DEFAULT_OUT = Path("runs/nonlinear_n3")
AMR = ("amr0", "amr3", "amr10")


def bend_fields(prob, starting, peak_xyz):
    x, y, z = peak_xyz
    hole = min(prob.cuts, key=lambda c: abs(np.hypot(x-c.cx, y-c.cy)-c.r))
    dx, dy = x-hole.cx, y-hole.cy
    radius = np.hypot(dx, dy)
    if radius < 1e-12:
        raise ValueError("No direction from hole centre to AMR peak")
    px, py = hole.cx + hole.r*dx/radius, hole.cy + hole.r*dy/radius
    distance2 = (GX-px)**2 + (GY-py)**2
    near_surface = GZ/T if z >= T/2 else 1-GZ/T
    bending = (1-GX/W)**2 * (.35 + .65*(2*GZ/T-1)**2)
    for width in (.8, 1.6):
        local = np.exp(-distance2/(width*hole.r)**2) * (.25+.75*near_surface)
        for depth in (.45, .8, 1.15):
            for global_depth in (.3, .65):
                name = f"arc{width:g}_local{depth:g}_bend{global_depth:g}"
                yield name, starting-depth*local-global_depth*bending


def evaluate_candidates(baselines, candidates, failed, low, high, reference_change):
    strong = min(("amr3","amr10"), key=lambda k: errors(baselines[k], high)["peak"])
    base = errors(baselines[strong], high)
    scored = {name: errors(value, high) for name, value in candidates.items()}
    eligible = [k for k, value in scored.items()
                if all(value[m]-base[m] <= .01 for m in ("energy","tip"))]
    best = min(eligible, key=lambda k: scored[k]["peak"]) if eligible else strong
    chosen = scored.get(best, base)
    coarse = min(errors(baselines[k],low)["peak"] for k in ("amr3","amr10"))
    chosen_row = candidates[best] if best in candidates else baselines[strong]
    coarse_gain = coarse-errors(chosen_row,low)["peak"]
    gain = base["peak"]-chosen["peak"]
    threshold = max(.02, 2*reference_change)
    return dict(strong=strong, best=best, strong_errors=base, teacher_errors=chosen,
                gain=gain, threshold=threshold, coarse_gain=coarse_gain,
                matched_elements=[baselines[strong]["elements"], chosen_row["elements"]],
                n_scored=len(candidates), failures=failed,
                passed=len(candidates)==12 and not failed and gain>threshold and coarse_gain>0)


def load_reference(folder):
    ref = json.loads((folder/"reference.json").read_text())
    if ref.get("failures"):
        return ref, None
    if "ref_levels" not in ref or (not ref["decision"]["passed"] and ref["ref_levels"][-1]<50000):
        raise RuntimeError("Reference calculation still in progress")
    low, high = (ref["solves"][str(n)] for n in ref["ref_levels"])
    if convergence(low,high) != ref["decision"]:
        raise ValueError("Saved reference decision differs from field measurements")
    return ref, (low,high) if ref["decision"]["passed"] else None


def verify_case(config, seed, direction, expected_problem):
    if (config.get("seed")!=seed or config.get("direction")!=direction
            or config.get("problem")!=expected_problem):
        raise ValueError(f"Case does not match registered seed or load: {seed}_{direction}")


def score_case(out, seed, direction):
    folder = out/f"{seed}_{direction}"
    ref, pair = load_reference(folder)
    prob = specimen(seed, ANGLES[direction])
    if ref["problem"] != json.loads(prob.to_json()):
        raise ValueError("Unexpected reference specimen")
    proposal = folder/"bend_teacher.json"
    if pair is None:
        save_json(proposal, dict(reference_sha256=digest(folder/"reference.json"),
                                 config=dict(seed=seed,direction=direction,problem=ref["problem"]),
                                 decision=dict(passed=False,reason="Reference failed certification")))
        return
    with exclusive_output(folder/"teacher_lock"):
        study_case(folder, seed, direction, "score")
    parent_file = folder/"teacher.json"
    old = json.loads(parent_file.read_text())
    verify_case(old["config"],seed,direction,ref["problem"])
    config = dict(seed=seed, direction=direction, problem=ref["problem"], reference=digest(folder/"reference.json"),
                  legacy=digest(parent_file), runner=digest(Path(__file__)))
    state = json.loads(proposal.read_text()) if proposal.exists() else dict(config=config, solves={}, failures={})
    if state.get("config") != config or old["reference_sha256"] != config["reference"]:
        raise ValueError("N3 source, AMR, or reference changed")
    if any(k not in old["solves"] for k in AMR):
        state["decision"] = dict(passed=False, reason="Incomplete AMR comparison")
        save_json(proposal,state)
        return
    low, high = pair
    strong = min(("amr3","amr10"),key=lambda k: errors(old["solves"][k],high)["peak"])
    row = old["solves"][strong]
    starting_file = folder/strong/"field6.npy"
    if digest(starting_file) != row["field_hash"]:
        raise ValueError("Changed AMR field")
    start = np.load(starting_file, allow_pickle=False)
    for name, field in bend_fields(prob, start, row["peak_xyz"]):
        if name in state["solves"] or name in state["failures"]:
            continue
        try:
            np.random.seed(0)
            begin = time.perf_counter()
            sol = measure(prob,field)
            result = summarize(sol,time.perf_counter()-begin)
            if abs(result["elements"]-BUDGET) > .05*BUDGET:
                raise ValueError("Outside N3 element budget")
            result["field_sha256"] = hashlib.sha256(field.tobytes()).hexdigest()
            state["solves"][name] = result
        except Exception as exc:
            state["failures"][name] = str(exc)
        save_json(proposal,state)
    state["errors"] = {k: errors(v,high) for k,v in state["solves"].items()}
    state["decision"] = evaluate_candidates(old["solves"],state["solves"],state["failures"],
                                             low,high,ref["decision"]["peak"])
    save_json(proposal,state)
    print(folder.name,state["decision"],flush=True)


def validate_method(rows, failures, names):
    if set(rows).intersection(failures) or set(rows).union(failures) != set(names):
        raise ValueError("Candidate cohort differs from protocol")
    if any(abs(v["elements"]-BUDGET)>.05*BUDGET for v in rows.values()):
        raise ValueError("Out-of-budget solve")


def aggregate(out):
    cases = {}
    for seed in SEEDS:
        for direction in range(len(ANGLES)):
            key=f"{seed}_{direction}"
            folder=out/key
            ref,pair = load_reference(folder)
            state=json.loads((folder/"bend_teacher.json").read_text())
            prob=specimen(seed,ANGLES[direction])
            expected=json.loads(prob.to_json())
            if ref["problem"] != expected:
                raise ValueError("Reference specimen mismatch: "+key)
            verify_case(state["config"],seed,direction,expected)
            record=cases[key]=dict(reference=ref.get("decision"),ref_levels=ref.get("ref_levels"))
            if pair is None:
                if not reference_matches(folder/"reference.json",state["reference_sha256"]):
                    raise ValueError("Failed reference signature mismatch: "+key)
                record.update(passed=False,reason="Uncertified reference")
                continue
            old=json.loads((folder/"teacher.json").read_text())
            verify_case(old["config"],seed,direction,expected)
            # Git clones can differ in JSON newline style.
            for path, expected in (("reference.json",state["config"]["reference"]),
                                   ("teacher.json",state["config"]["legacy"])):
                if not reference_matches(folder/path,expected):
                    raise ValueError("Evidence changed: "+key+"/"+path)
            if any(k not in old["solves"] for k in AMR):
                record.update(passed=False,reason="Missing comparator")
                continue
            low,high=pair
            baseline={k:old["solves"][k] for k in AMR}
            validate_method(baseline,{},AMR)
            blank=np.zeros_like(GX)
            strong=min(("amr3","amr10"),key=lambda k: errors(baseline[k],high)["peak"])
            for label,data,fields in (("legacy",old,all_candidates(prob,blank)),
                    ("improved",state,bend_fields(prob,blank,baseline[strong]["peak_xyz"]))):
                selected={k:v for k,v in data["solves"].items() if k not in AMR}
                validate_method(selected,data["failures"],[k for k,_ in fields])
                result=evaluate_candidates(baseline,selected,data["failures"],low,high,ref["decision"]["peak"])
                if label=="improved" and result!=state["decision"]:
                    raise ValueError("Decision did not reproduce: "+key)
                record[label]=result
            record["passed"]=record["improved"]["passed"]
    count=sum(v["passed"] for v in cases.values())
    return dict(phase="N3 development teacher comparison",n_cases=len(cases),n_shapes=2,
                required_passes=3,n_passed=count,passed=count>=3,cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("score","summary"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--direction",type=int,choices=range(len(ANGLES)))
    args=parser.parse_args()
    if args.phase=="summary":
        result=aggregate(args.out)
        save_json(args.out/"results.json",result)
        print(f"{result['n_passed']}/{result['n_cases']} passed")
        raise SystemExit(0 if result["passed"] else 2)
    if args.seed is None or args.direction is None:
        parser.error("score requires --seed and --direction")
    with exclusive_output(args.out/f"{args.seed}_{args.direction}"/"bend_lock"):
        score_case(args.out,args.seed,args.direction)
