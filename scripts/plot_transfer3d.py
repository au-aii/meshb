"""Reproduce the teacher surface-mesh illustration and the four paired S1 development errors."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.transfer_data3d import ROOT
from scripts.linear_data3d import digest
from meshb3d.geometry import Problem3D,T
from meshb3d.sizing import mesh_at_budget3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def teacher_mesh(data, out):
    folder=data/"1103_0"
    item=json.loads((folder/"data.json").read_text())
    if digest(folder/"labels.npz")!=item["labels_hash"]:
        raise ValueError("Changed teacher fields")
    prob=Problem3D.from_dict(item["config"]["problem"])
    baseline=item["baseline"][item["strong"]]
    selected=item["candidates"][item["best"]]
    face=T if baseline["peak_xyz"][2]>T/2 else 0.
    fig,axes=plt.subplots(2,2,figsize=(9,5),gridspec_kw={"width_ratios":[2.3,1]},layout="constrained")
    with np.load(folder/"labels.npz",allow_pickle=False) as fields:
        for row,(label,title,record) in enumerate((("amr","Stress-weighted AMR",baseline),("improved","FEM-scored teacher",selected))):
            np.random.seed(0)
            p,t=mesh_at_budget3d(prob,fields[label],5000)
            if len(t)!=record["elements"]:
                raise ValueError("Mesh replay differs from the registered solve")
            faces=np.concatenate([t[:,idx] for idx in ([0,1,2],[0,1,3],[0,2,3],[1,2,3])])
            surface=faces[np.isclose(p[faces,2],face).all(axis=1)]
            if not len(surface):
                raise ValueError("Missing plate exterior face")
            for ax in axes[row]:
                ax.triplot(p[:,0],p[:,1],surface,color="#2b5559",linewidth=.48)
                ax.set_aspect("equal")
                ax.axis("off")
            axes[row,0].set_title(f"{title}    |    {len(t):,} tetrahedra",loc="left",fontsize=11)
            x,y=baseline["peak_xyz"][:2]
            axes[row,1].set_xlim(x-.15,x+.15)
            axes[row,1].set_ylim(y-.14,y+.14)
            axes[row,1].set_title("Same rim region",fontsize=10)
            axes[row,0].add_patch(plt.Rectangle((x-.15,y-.14),.30,.28,fill=False,color="#cd602f",lw=1.6))
    fig.savefig(out/"teacher_surface_mesh.png",dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def transfer_errors(modeldir, out):
    report=json.loads((modeldir/"results.json").read_text())
    fig,ax=plt.subplots(figsize=(8.7,3.9),layout="constrained")
    colors=("#858f91","#9c633a","#007a72")
    cases=list(report["cases"].items())
    for x,(key,row) in enumerate(cases):
        if not row["valid"]:
            continue
        e=row["errors"]
        a=100*e[row["strong"]]["peak"]
        ax.scatter(x-.23,a,color=colors[0],marker="s",s=53,label="Stress-weighted AMR" if x==0 else None,zorder=3)
        for offset,arm,color,title in ((0,"amr",colors[1],"Student / AMR teacher"),(.23,"improved",colors[2],"Student / scored teacher")):
            values=100*np.array([e[f"{arm}_{s}"]["peak"] for s in range(3)])
            ax.vlines(x+offset,values.min(),values.max(),color=color,lw=1.7)
            ax.scatter(x+offset+np.array([-.035,0,.035]),values,s=24,color=color,label=title if x==0 else None,zorder=3)
    ax.set_xticks(range(len(cases)),[f"Plate {int(k.split('_')[0])-100099}, load {int(k.split('_')[1])+1}" for k,_ in cases])
    ax.set_ylabel("Peak stress relative error (%)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y",color="#dce4e4",lw=.7)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.21),ncol=3,frameon=False,fontsize=9)
    fig.savefig(out/"development_errors.png",dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT)
    parser.add_argument("--models",type=Path,default=Path("runs/transfer_s1"))
    parser.add_argument("--out",type=Path,default=Path("runs/transfer_s1"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    teacher_mesh(args.data,args.out)
    transfer_errors(args.models,args.out)

