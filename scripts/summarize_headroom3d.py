"""Recompute the #19 development gate from all four frozen reference and teacher records."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.nonlinear_study3d import TRIALS, ANGLES, errors, save_json


def reference_matches(path, expected):
    # Git may convert tracked JSON between LF and CRLF on checkout.
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return any(hashlib.sha256(content).hexdigest() == expected
               for content in (lf, lf.replace(b"\n", b"\r\n")))


def summarize(out):
    cases={}
    for seed in TRIALS:
        for idx in range(len(ANGLES)):
            key=f"{seed}_{idx}"
            folder=out/key
            ref_path=folder/"reference.json"
            ref=json.loads(ref_path.read_text())
            state=json.loads((folder/"teacher.json").read_text())
            if not reference_matches(ref_path, state.get("reference_sha256")):
                raise ValueError(f"Reference mismatch: {key}")
            if not ref["decision"]["passed"] or state["failures"]:
                cases[key]=dict(passed=False,reference=ref["decision"],failures=state["failures"])
                continue
            sols=state["solves"]
            required={"amr0","amr3","amr10","geometry","blend_geometry","distal","distal_holes","surface-1","surface1"}
            required.update(f"zone{i}_{s}" for i in range(3) for s in (.4,.8))
            if set(sols)!=required or any(abs(v["elements"]-5000)>250 for v in sols.values()):
                raise ValueError(f"Missing method or invalid budget: {key}")
            low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
            strong=min(("amr3","amr10"),key=lambda m:errors(sols[m],high)["peak"])
            best=state["decision"]["best"]
            base=errors(sols[strong],high)
            chosen=errors(sols[best],high)
            gain=base["peak"]-chosen["peak"]
            low_gain=min(errors(sols[m],low)["peak"] for m in ("amr3","amr10"))-errors(sols[best],low)["peak"]
            threshold=max(.02,2*ref["decision"]["peak"])
            passed=(gain>threshold and low_gain>0 and all(chosen[k]-base[k]<=.01 for k in ("energy","tip")))
            if passed!=state["decision"]["passed"]:
                raise ValueError(f"Gate disagrees with saved decision: {key}")
            cases[key]=dict(passed=passed,strong=strong,best=best,matched_elements=[sols[strong]["elements"],sols[best]["elements"]],
                            peak_gain=gain,threshold=threshold,coarse_reference_gain=low_gain,
                            strong_errors=base,teacher_errors=chosen,reference=ref["decision"],failures=state["failures"])
    successes=sum(row["passed"] for row in cases.values())
    return dict(phase="development teacher headroom",n_cases=len(cases),n_geometries=2,n_passed=successes,
                required_passes=3,passed=successes>=3,cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/nonlinear_n2"))
    args=parser.parse_args()
    study=summarize(args.out)
    save_json(args.out/"results.json",study)
    print(f"{study['n_passed']}/{study['n_cases']} development cases passed")
    raise SystemExit(0 if study["passed"] else 2)

