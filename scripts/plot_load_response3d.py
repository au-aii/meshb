"""Plot the independent P2 peak and tip response for the preregistered first development plate."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Rectangle
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/nonlinear_n2"))
    args=parser.parse_args()
    refs=[json.loads((args.out/f"1101_{i}"/"reference.json").read_text()) for i in (0,1)]
    if not all(r["decision"]["passed"] for r in refs):
        raise ValueError("Both reference checks must pass before plotting")
    rows=[r["solves"][str(r["ref_levels"][-1])] for r in refs]
    fig,(top,side)=plt.subplots(2,1,figsize=(7,4.2),gridspec_kw={"height_ratios":[1.7,1]},layout="constrained")
    top.add_patch(Rectangle((0,0),2,1,facecolor="#e4ebec",edgecolor="#47565b"))
    for hole in refs[0]["problem"]["layout"]["holes"]:
        top.add_patch(Circle((hole["cx"],hole["cy"]),hole["r"],facecolor="white",edgecolor="#47565b"))
    top.plot([0,0],[0,1],color="#233a40",lw=4)
    top.set(aspect="equal",xlim=(-.03,2.03),ylim=(-.03,1.03),ylabel="Width, y")
    side.add_patch(Rectangle((0,0),2,.4,facecolor="#e4ebec",edgecolor="#47565b"))
    side.set(xlim=(-.03,2.03),ylim=(-.03,.43),ylabel="Thickness, z",xlabel="Length, x (reference configuration)")
    for i,(row,color) in enumerate(zip(rows,("#006f73","#aa4825"))):
        x,y,z=row["peak_xyz"]
        marker=("o","x")[i]
        top.scatter(x,y,s=70,c=color,marker=marker,zorder=3)
        side.scatter(x,z,s=64,c=color,marker=marker,zorder=3)
        side.annotate(f"Load {i+1}: z={z:.3f}",(x,z),xytext=(20,3 if i==0 else -6),
                      textcoords="offset points",color=color,fontsize=9,va="center")
    top.set_title("Location of peak stress on one plate under two loads",fontsize=12)
    top.set_xticks([])
    side.set_yticks([0,.2,.4])
    for ax in (top,side):
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(args.out/"load_response.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
