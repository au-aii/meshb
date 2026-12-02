"""Recreate the development teacher comparison from the frozen aggregate."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("runs/nonlinear_n2/results.json"))
    args=parser.parse_args()
    data=json.loads(args.results.read_text(encoding="utf-8"))
    rows=list(data["cases"].items())
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.3),layout="constrained",sharey=True)
    for i,(name,row) in enumerate(rows):
        if "strong_errors" not in row:
            axes[0].text(1,i,"Reference or solve failed",va="center")
            continue
        x,y=100*row["strong_errors"]["peak"],100*row["teacher_errors"]["peak"]
        axes[0].plot([x,y],[i,i],color="#aaaaaa",zorder=1)
        axes[0].scatter(x,i,color="#3c4147",s=48,label="Stress-tuned AMR" if i==0 else None)
        axes[0].scatter(y,i,color="#007c83",marker="D",s=36,label="Scored teacher" if i==0 else None)
        axes[1].barh(i,100*row["peak_gain"],height=.42,color="#007c83" if row["passed"] else "#9ba3aa")
        axes[1].plot(100*row["threshold"],i,"|",markersize=19,color="#a53d24",mew=2)
    axes[0].set_yticks(range(len(rows)),[f"Plate {int(k.split('_')[0])-1100}, load {int(k[-1])+1}" for k,_ in rows])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Peak-stress relative error (%)")
    axes[1].set_xlabel("Error reduction (percentage points)")
    axes[0].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.23),ncol=2)
    axes[1].plot([],[],"|",color="#a53d24",mew=2,markersize=12,label="Required reduction")
    axes[1].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.23))
    for ax in axes:
        ax.grid(axis="x",alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    fig.suptitle(f"Nonlinear development study: {data['n_passed']} of {data['n_cases']} cases passed",fontsize=13)
    fig.savefig(args.results.with_name("teacher_headroom.png"),dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
