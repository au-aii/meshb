"""Plot cost only for S1 policies that reached the joint target on all four designs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    audit=json.loads((folder/"results.json").read_text(encoding="utf-8"))
    sweep=json.loads((folder/"accuracy_results.json").read_text(encoding="utf-8"))
    per_panel=sweep["complete_panel_seconds"]
    if len(per_panel)<2:
        raise ValueError("Fewer than two policies reached the same target on all four designs")
    labels={"ridge":"Direct ridge","learned":"meshb + FEM","geometry":"Geometry + FEM","amr10":"Stress AMR"}
    fig,ax=plt.subplots(figsize=(7.4,4.0),layout="constrained")
    for i,(name,seconds) in enumerate(per_panel.items()):
        prep=audit["preparation_task_s"][name]
        y=[(prep+n*seconds)/3600 for n in (0,100)]
        ax.plot([0,100],y,label=labels[name],linestyle=("-","--","-.",":")[i],linewidth=2.5)
        ax.plot(1,(prep+seconds)/3600,marker="o",color=ax.lines[-1].get_color(),markersize=5)
    ax.set(xlabel="Number of four-design panels (repeat-use scenario)",ylabel="Accumulated task duration (hours)",
           xlim=(0,100),ylim=(0,None),title="Cost at the same accuracy on all four new designs")
    ax.grid(axis="y",alpha=.22)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(folder/"cost_at_accuracy.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"runs/surrogate_design_s1")
    plot(cli.parse_args().out)
