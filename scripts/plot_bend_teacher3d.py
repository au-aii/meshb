"""Plot the N3 headroom and the global-error tradeoff from the saved development records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root):
    summary = json.loads((root/"results.json").read_text())
    fig, (scores, trade) = plt.subplots(1,2,figsize=(10.2,4.65),layout="constrained")
    cases=list(summary["cases"].items())
    for i,(key,case) in enumerate(cases):
        if "improved" not in case:
            scores.text(.4,i,"Uncertified / missing",va="center")
            continue
        old,new=case["legacy"],case["improved"]
        base=100*new["strong_errors"]["peak"]
        vals=[base,100*old["teacher_errors"]["peak"],100*new["teacher_errors"]["peak"]]
        scores.plot([min(vals),max(vals)],[i,i],color="#c6cecd",zorder=0)
        for v,marker,color,label in zip(vals,["o","s","D"],["#46474a","#b88331","#007b78"],
                                       ["Stress AMR","Previous teacher","New teacher"]):
            scores.scatter(v,i,marker=marker,color=color,s=48,label=label if i==0 else None)
        state=json.loads((root/key/"bend_teacher.json").read_text())
        origin=new["strong_errors"]
        for name,e in state["errors"].items():
            gain=100*(origin["peak"]-e["peak"])
            penalty=100*max(e["tip"]-origin["tip"],e["energy"]-origin["energy"])
            trade.scatter(gain,penalty,s=46 if name==new["best"] else 18,
                          marker="D" if name==new["best"] else "o",
                          color="#007b78" if name==new["best"] else "#84989a",
                          alpha=1 if name==new["best"] else .5)
    scores.set_yticks(range(len(cases)),[f"Plate {k[:4]}, load {int(k[-1])+1}" for k,_ in cases])
    scores.invert_yaxis()
    scores.set_xlabel("Peak stress error (%)")
    scores.legend(loc="lower center",bbox_to_anchor=(.5,-.36),ncol=2,frameon=False,fontsize=8)
    trade.axhline(1,color="#ab4a37",lw=1,label="Global error guard")
    trade.axvline(0,color="#bbb",lw=1)
    trade.set(xlabel="Peak error reduction (percentage points)",
              ylabel="Larger of tip / energy error increases (pp)")
    trade.legend(loc="lower center",bbox_to_anchor=(.5,-.36),frameon=False,fontsize=8)
    for ax,title in zip((scores,trade),("Best eligible candidate per load","All new candidates; diamonds mark selections")):
        ax.set_title(title,fontsize=10)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle(f"Nonlinear development plates: {summary['n_passed']} of 4 passed")
    fig.savefig(root/"teacher_comparison.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/nonlinear_n3"))
    plot(parser.parse_args().out)
