"""Draw the preregistered first plate and four paired final groups from frozen evidence."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.nonlinear_study3d import AMPLITUDE,p2_geometry,solve_hyperelastic
from scripts.linear_data3d import digest
from scripts.summarize_headroom3d import reference_matches
from meshb3d.fem import von_mises3d
from meshb3d.geometry import Problem3D,T
from meshb3d.sizing import mesh_at_budget3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from skfem import ElementTetP2


def load(path):
    return json.loads(path.read_text())


def exterior(p,t,z):
    corners=ElementTetP2().doflocs
    def midpoint(i,j):
        return np.flatnonzero(np.isclose(corners,(corners[i]+corners[j])/2).all(axis=1)).item()
    faces=[]
    for i,j,k in ((0,1,2),(0,1,3),(0,2,3),(1,2,3)):
        cells=t[np.isclose(p[t[:,[i,j,k]],2],z).all(axis=1)]
        if t.shape[1]==4:
            faces.append(cells[:,[i,j,k]])
        else:
            a,b,c=midpoint(i,j),midpoint(j,k),midpoint(k,i)
            faces.extend(cells[:,idx] for idx in ([i,a,c],[a,j,b],[c,b,k],[a,b,c]))
    return np.concatenate(faces)


def panel(root):
    freeze=load(root/"freeze.json")
    rows=[]
    for direction in (0,1):
        key=f"500100_{direction}"
        f=root/"data"/key
        status=load(root/"status"/key/"case.json")
        data=load(f/"data.json")
        if not status["valid"]:
            raise ValueError("The registered illustration is unresolved; do not substitute another plate")
        if not reference_matches(f/"reference.json",data["reference_hash"]):
            raise ValueError("Reference changed")
        ref=load(f/"reference.json")
        count=ref["ref_levels"][-1]
        high=ref["solves"][str(count)]
        prob=Problem3D.from_dict(data["config"]["problem"])
        np.random.seed(0)
        sol=solve_hyperelastic(prob,p2_geometry(prob,count),AMPLITUDE)
        if (not np.isclose(sol.qoi,high["peak"],rtol=1e-6) or not np.allclose(sol.peak_xyz,high["peak_xyz"],atol=1e-6)
                or len(sol.t)!=high["elements"]):
            raise ValueError("Independent replay differs from registered peak or mesh")
        z=T if sol.peak_xyz[2]>T/2 else 0.
        x=sol.p[:,:2].copy(); faces=exterior(sol.p,sol.t,z); stress=von_mises3d(sol.sigma)
        arm=root/"models"/"improved_0"
        if digest(arm/"training.json")!=freeze["predictions"]["improved_0"]:
            raise ValueError("Frozen model changed")
        field=arm/(key+".npy")
        if digest(field)!=load(arm/"training.json")["predictions"][key]["sha256"]:
            raise ValueError("Frozen field changed")
        np.random.seed(0)
        pm,tm=mesh_at_budget3d(prob,np.load(field,allow_pickle=False),5000)
        measured=load(root/"models"/"fem"/key/"result.json")["solves"]["improved_0"]
        if len(tm)!=measured["elements"]:
            raise ValueError("Predicted mesh replay mismatch")
        rows.append((x,faces,stress,sol.peak_xyz,sol.qoi,pm,exterior(pm,tm,z),z,prob,len(tm)))
    fig,axs=plt.subplots(2,2,figsize=(10,5.6),layout="constrained")
    norm=Normalize(0,max(row[4] for row in rows),clip=True)
    for d,(x,tri,stress,peak,qoi,pm,mesh,z,prob,n) in enumerate(rows):
        ref_ax,mesh_ax=axs[d]
        image=ref_ax.tripcolor(x[:,0],x[:,1],tri,stress,shading="gouraud",cmap="viridis",norm=norm,rasterized=True)
        ref_ax.scatter(*peak[:2],s=75,marker="+",color="#ff5722",linewidth=1.8)
        ref_ax.set_title(f"Load {d+1}: tilt {np.degrees(prob.tilt):+.1f}°, ROI peak {qoi:.3f}",fontsize=11)
        if not np.isclose(peak[2],z,atol=1e-8):
            ref_ax.annotate(f"Projected peak at z={peak[2]:.3f}",xy=peak[:2],xytext=(8,8),textcoords="offset points",fontsize=8)
        mesh_ax.triplot(pm[:,0],pm[:,1],mesh,lw=.34,color="#23575a")
        mesh_ax.set_title(f"One-shot mesh, seed 0: {n:,} tetrahedra",fontsize=11)
        ref_ax.set_ylabel(f"Face at z = {z:.1f}")
        for ax in axs[d]:
            ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(image,ax=axs[:,0],location="bottom",shrink=.85,label="Recovered von Mises stress (clipped to the larger ROI peak)")
    fig.savefig(root/"registered_plate.png",dpi=190,bbox_inches="tight")
    plt.close(fig)


def intervals(root,amber_path):
    report=load(root/"results.json")
    amber=load(amber_path/"results.json")
    if amber.get("stage")!="final" or amber["freeze_hash"]!=digest(root/"freeze.json"):
        raise ValueError("Incomplete external benchmark")
    groups=[("in_angle_in","Within / within"),("in_angle_out","Within / outside"),
            ("out_angle_in","Outside / within"),("out_angle_out","Outside / outside")]
    fig,axs=plt.subplots(1,2,figsize=(10.3,4.35),layout="constrained",sharey=True)
    for y,(key,title) in enumerate(groups):
        row=report["cohorts"][key]
        for j,(ax,metric) in enumerate(zip(axs,("gain","label_gain"))):
            vals=row["means_with_ci"].get(metric)
            if not vals:
                continue
            mean,lo,hi=100*np.array(vals)
            ax.hlines(y,lo,hi,color="#005e60",lw=2.2)
            ax.plot(mean,y,"o",color="#005e60",ms=7)
            ax.annotate(f"{mean:+.1f}",(mean,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        axs[0].text(-.05,y,f"{title}  ({row['valid']}/12)",transform=axs[0].get_yaxis_transform(),
                    ha="right",va="center",fontsize=10)
    for ax,title in zip(axs,("Against stress-weighted AMR","Against student with AMR labels")):
        ax.axvline(0,color="#7e8e90",lw=1,linestyle="--")
        ax.set_title(title,fontsize=12); ax.set_xlabel("Reduction in peak error (percentage points)")
        ax.set_yticks([]); ax.grid(axis="x",lw=.5,color="#dee4e4")
        ax.spines[["top","left","right"]].set_visible(False)
    axs[0].set_ylim(len(groups)-.5,-.6)
    fig.savefig(root/"paired_final_groups.png",dpi=190,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("runs/holdout_f1"))
    parser.add_argument("--amber",type=Path,default=Path("runs/amber_fit_s2"))
    parser.add_argument("--plot",choices=("plate","groups"),required=True)
    args=parser.parse_args()
    if args.plot=="plate":
        panel(args.root)
    else:
        intervals(args.root,args.amber)

