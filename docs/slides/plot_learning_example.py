"""Draw the training example from archived arrays; this script performs no FEM solve or fit."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Circle, Rectangle
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, fingerprint):
    if hashlib.sha256(path.read_bytes()).hexdigest() != fingerprint:
        raise ValueError(f"Archive fingerprint differs for {path}")
    return path


def mesh_image(mesh_file, output):
    with np.load(mesh_file) as mesh:
        points, cells = mesh["points"], mesh["cells"]
    slots = np.array([[1,2,3,0], [0,2,3,1], [0,1,3,2], [0,1,2,3]])
    faces = cells[:,slots].reshape(-1,4)
    _, ids, counts = np.unique(np.sort(faces[:,:3],axis=1), axis=0, return_index=True, return_counts=True)
    boundary = faces[ids[counts == 1]]
    triangles = points[boundary[:,:3]]
    normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    toward_cell = (normal*(points[boundary[:,3]]-triangles[:,0])).sum(axis=1)>0
    normal[toward_cell] *= -1
    normal /= np.linalg.norm(normal,axis=1)[:,None]
    eye=np.array([0.65,-1.4,1.2])
    eye/=np.linalg.norm(eye)
    right=np.cross([0,0,1],eye)
    right/=np.linalg.norm(right)
    up=np.cross(eye,right)
    visible=normal@eye > 0
    triangles,normal=triangles[visible],normal[visible]
    order=np.argsort(triangles.mean(axis=1)@eye)
    xy=triangles[order]@np.stack([right,up],axis=1)
    light=np.clip(normal[order]@np.array([-.18,-.25,.93]),0,1)[:,None]
    colors=np.array(to_rgb("#70a49e"))*(1-light)+np.array(to_rgb("#eff7f1"))*light
    fig,ax=plt.subplots(figsize=(7.7,4.7))
    ax.add_collection(PolyCollection(xy,facecolors=colors,edgecolors="#326764",linewidth=.39))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(output,dpi=170,bbox_inches="tight",pad_inches=.04,transparent=True)
    plt.close(fig)


def draw(checkout, dest):
    runs=checkout/"runs"
    dest.mkdir(parents=True,exist_ok=True)
    key="1103_0"
    case=runs/"nonlinear_transfer"/key
    manifest=read(case/"data.json")
    fold=runs/"transfer_updates/folds/1103"
    training=read(fold/"training.json")
    if any(k.startswith("1103_") for k in training["config"]["training"]):
        raise ValueError("The example plate occurs in the predictor's training library")
    record=training["predictions"][key]
    prob=manifest["config"]["problem"]
    if json.loads(record["problem"])!=prob:
        raise ValueError("Prediction geometry or load differs from the teacher")
    label_path=checked(case/"labels.npz",manifest["labels_hash"])
    with np.load(label_path) as archive:
        target=archive["improved"]
    predicted=np.load(checked(fold/(key+".npy"),record["sha256"]))
    if target.shape != (12,32,64) or target.shape!=predicted.shape:
        raise ValueError("Unexpected grid shape")
    holes=prob["layout"]["holes"]
    x,y=np.meshgrid((np.arange(64)+.5)/32,(np.arange(32)+.5)/32)
    distances=np.stack([np.hypot(x-h["cx"],y-h["cy"])-h["r"] for h in holes])
    mask=np.min(distances,axis=0)>0
    target=target-target[:,mask].mean()
    if abs(predicted[:,mask].mean())>1e-5:
        raise ValueError("Prediction was not centered over the solid")
    near=np.exp(-np.square(np.maximum(distances,0)/np.array([2*h["r"] for h in holes])[:,None,None]))
    coverage=near.max(axis=0)
    regions=np.stack([1-coverage,*near])
    regions/=regions.sum(axis=0)
    expert=runs/"amber_bank_s2/train"/key
    mesh_image(checked(expert/"expert.npz",read(expert/"input.json")["files"]["expert.npz"]),dest/"plate.png")

    def decorate(ax):
        for h in holes:
            ax.add_patch(Circle((h["cx"],h["cy"]),h["r"],facecolor="white",edgecolor="#546e70",lw=.8))
        ax.set_aspect("equal")
        ax.axis("off")

    fig,axs=plt.subplots(1,3,figsize=(13.6,3.05))
    fig.subplots_adjust(left=.012,right=.985,bottom=.24,top=.99,wspace=.07)
    ax=axs[0]
    ax.add_patch(Rectangle((0,0),2,1,facecolor="#e4eeea",edgecolor="#456965"))
    for i in np.linspace(0,1,11):
        ax.plot([-.055,0],[i-.052,i],color="#395956",lw=1.6)
    angle=prob["layout"]["load_angle"]
    ax.annotate("",xy=(2+.34*np.cos(angle),.52+.34*np.sin(angle)),xytext=(1.91,.52),
                arrowprops=dict(arrowstyle="-|>",lw=2.6,color="#b45732",mutation_scale=15))
    ax.set(xlim=(-.09,2.37),ylim=(-.07,1.07))
    decorate(ax)
    lo=min(target[0,mask].min(),predicted[0,mask].min())
    hi=max(target[0,mask].max(),predicted[0,mask].max())
    norm=Normalize(np.floor(lo*2)/2,np.ceil(hi*2)/2)
    for ax,field in zip(axs[1:],(target,predicted)):
        heat=ax.imshow(np.ma.masked_where(~mask,field[0]),origin="lower",extent=(0,2,0,1),
                       cmap="viridis",norm=norm,interpolation="nearest")
        decorate(ax)
    bar=fig.colorbar(heat,cax=fig.add_axes([.402,.15,.47,.055]),orientation="horizontal")
    bar.ax.tick_params(labelsize=12,length=3)
    bar.outline.set_visible(False)
    fig.savefig(dest/"sample.png",dpi=150,facecolor="white")
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(7,3.25))
    palette=np.array([to_rgb("#dce3de"),to_rgb("#046d70"),to_rgb("#d58750")])
    ax.imshow(np.einsum("rij,rc->ijc",regions,palette),origin="lower",extent=(0,2,0,1),interpolation="bilinear")
    decorate(ax)
    fig.savefig(dest/"zones.png",bbox_inches="tight",dpi=160,pad_inches=.01)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.45))
    layer=ax.imshow(np.ma.masked_where(~mask,1+3*coverage),origin="lower",extent=(0,2,0,1),
                    cmap="YlGnBu",vmin=1,vmax=4,interpolation="nearest")
    decorate(ax)
    bar=fig.colorbar(layer,ax=ax,orientation="horizontal",fraction=.10,pad=.11,aspect=35,ticks=[1,2,3,4])
    bar.ax.tick_params(labelsize=12,length=3)
    bar.outline.set_visible(False)
    fig.savefig(dest/"loss_weights.png",bbox_inches="tight",dpi=165,pad_inches=.05)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    draw(args.checkout,args.dest)
