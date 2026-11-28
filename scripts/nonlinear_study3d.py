"""#19 preregistered nonlinear calibration and teacher headroom on four development loads."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.benchmark_solver3d import save_json,source_hash
from scripts.reference_pilot3d import quadratic_mesh
from scripts.reference_quadratic3d import basis_gradients,gradients
from meshb.geometry import Circle, Problem
from meshb3d.geometry import H,T,Problem3D,near_features3d
from meshb3d.hyperelastic import TetGeometry,face_integrals,linear_geometry,solve_hyperelastic
from meshb3d.sizing import GX,GY,GZ,domain_mask3d,field_from_elements3d,heuristic_field3d,mesh_at_budget3d,normalize3d,uniform_field3d
import numpy as np
from skfem import ElementTetP2
from skfem.quadrature import get_quadrature_tet

BUDGET=5000
AMPLITUDE=.012
TRIALS=(1101,1102)
ANGLES=((15,25),(-15,-35))


def specimen(seed,angles):
    rng=np.random.default_rng(seed)
    cuts=[Circle(cx+rng.uniform(-.1,.1),cy+rng.uniform(-.05,.05),rng.uniform(.09,.145))
          for cx,cy in ((.72,.35),(1.37,.64))]
    a,b=np.radians(angles)
    return Problem3D(Problem(holes=cuts,load_angle=float(a),seed=seed),tilt=float(b),seed=seed)


def p2_geometry(prob,budget):
    lin,mesh,xyz=quadratic_mesh(prob,budget)
    cells=mesh.dofs.element_dofs.T
    q,w=get_quadrature_tet(5)
    dr=basis_gradients(q)
    nodal=basis_gradients(ElementTetP2().doflocs.T)
    gs=np.empty((len(cells),len(w),10,3))
    gn=np.empty((len(cells),10,10,3))
    weights=np.empty(gs.shape[:2])
    for start in range(0,len(cells),384):
        sl=slice(start,start+384)
        coords=xyz[cells[sl]]
        gs[sl],det=gradients(coords,dr)
        weights[sl]=det*w
        gn[sl]=gradients(coords,nodal)[0]
    return TetGeometry(xyz,cells,gs,weights,face_integrals(lin,xyz,mesh.dofs.edge_dofs[0]),gn)


def measure(prob,field,budget=BUDGET):
    p,t=mesh_at_budget3d(prob,field,budget)
    return solve_hyperelastic(prob,linear_geometry(p,t),AMPLITUDE)


def summarize(sol,elapsed):
    if not np.isfinite([sol.qoi,sol.energy,*sol.tip]).all() or min(sol.qoi,sol.energy)<=0:
        raise ValueError("Invalid nonlinear result")
    return dict(elements=len(sol.t),dofs=sol.u.size,peak=sol.qoi,peak_xyz=sol.peak_xyz,energy=sol.energy,
                tip=sol.tip,stats=sol.stats,mesh_and_solve_seconds=elapsed)


def convergence(a,b):
    d=dict(peak=abs(a["peak"]/b["peak"]-1),energy=abs(a["energy"]/b["energy"]-1),
           location=float(np.linalg.norm(np.subtract(a["peak_xyz"],b["peak_xyz"]))))
    d["passed"]=d["peak"]<=.02 and d["energy"]<=.002 and d["location"]<=.03
    return d


def errors(row,ref):
    return dict(peak=abs(row["peak"]/ref["peak"]-1),energy=abs(row["energy"]/ref["energy"]-1),
                tip=float(np.linalg.norm(np.subtract(row["tip"],ref["tip"]))/np.linalg.norm(ref["tip"])))


def references(prob,state,file):
    for n in (8000,20000,50000):
        if str(n) not in state["solves"]:
            start=time.perf_counter()
            geo=p2_geometry(prob,n)
            sol=solve_hyperelastic(prob,geo,AMPLITUDE)
            state["solves"][str(n)]=summarize(sol,time.perf_counter()-start)
            del geo,sol
            save_json(file,state)
            print(f"{file.parent.name} P2 n={n} peak={state['solves'][str(n)]['peak']:.6f}",flush=True)
        if n!=8000:
            prev=8000 if n==20000 else 20000
            state["decision"]=convergence(state["solves"][str(prev)],state["solves"][str(n)])
            state["ref_levels"]=[prev,n]
            save_json(file,state)
            if state["decision"]["passed"]:
                break


def get_amr(prob,weight,state,file):
    name=f"amr{weight}"
    rec=state.setdefault("amr_steps",{}).setdefault(name,[])
    dest=file.parent / name
    dest.mkdir(exist_ok=True)
    rel=uniform_field3d(prob)
    if rec:
        step=len(rec)-1
        fieldfile=dest/f"field{step}.npy"
        if hashlib.sha256(fieldfile.read_bytes()).hexdigest()!=rec[-1]["field_hash"]:
            raise ValueError("Modified AMR checkpoint")
        rel=np.load(fieldfile,allow_pickle=False)
    for step in range(len(rec),7):
        start=time.perf_counter()
        sol=measure(prob,rel)
        summary=summarize(sol,time.perf_counter()-start)
        if step<6:
            old=np.log(6*math.sqrt(2)*sol.vol)/3
            cen=sol.p[sol.t].mean(axis=1)
            target=old-.4*np.log(sol.eta+1e-30)-.2*np.log1p(weight*near_features3d(prob,*cen.T))
            rel=field_from_elements3d(prob,sol.p,sol.t,target)
        path=dest/f"field{step}.npy"
        np.save(path,rel,allow_pickle=False)
        summary["field_hash"]=hashlib.sha256(path.read_bytes()).hexdigest()
        rec.append(summary)
        save_json(file,state)
    state["solves"][name]=dict(rec[-1],total_amr_seconds=sum(v["mesh_and_solve_seconds"] for v in rec))
    save_json(file,state)
    return rel


def candidate_fields(prob,strong):
    heuristic=heuristic_field3d(prob)
    yield "geometry",heuristic
    yield "blend_geometry",.5*(strong+heuristic)
    zones=[]
    for cut in prob.cuts:
        dist=np.maximum(0,np.hypot(GX-cut.cx,GY-cut.cy)-cut.r)
        zones.append(np.exp(-(dist/(1.5*cut.r))**2))
    for i,zone in enumerate([*zones,np.maximum(*zones)]):
        for depth in (.4,.8):
            yield f"zone{i}_{depth}", strong-depth*zone
    for sign in (-1,1):
        yield f"surface{sign}",strong-.8*np.maximum(*zones)*(1+sign*(2*GZ/T-1))/2


def search(prob,state,file,ref):
    have_ref=ref["decision"]["passed"]
    low,high=(ref["solves"][str(n)] for n in ref["ref_levels"])
    if not have_ref:
        raise ValueError("Reference did not pass; exclude this case from claims")
    fields={w:get_amr(prob,w,state,file) for w in (0,3,10)}
    strong=min((3,10),key=lambda w: errors(state["solves"][f"amr{w}"],high)["peak"])
    baseline=state["solves"][f"amr{strong}"]
    eb=errors(baseline,high)
    for name,rel in candidate_fields(prob,fields[strong]):
        if name not in state["solves"]:
            start=time.perf_counter()
            sol=measure(prob,rel)
            state["solves"][name]=summarize(sol,time.perf_counter()-start)
            save_json(file,state)
    scored={name:errors(row,high) for name,row in state["solves"].items()}
    candidates=[name for name in scored if not name.startswith("amr") and
                all(scored[name][k]-eb[k]<=.01 for k in ("energy","tip"))]
    best=min(candidates,key=lambda name:scored[name]["peak"]) if candidates else f"amr{strong}"
    improvement=eb["peak"]-scored[best]["peak"]
    low_improvement=min(errors(state["solves"][f"amr{w}"],low)["peak"] for w in (3,10))-errors(state["solves"][best],low)["peak"]
    required=max(.02,2*ref["decision"]["peak"])
    state["decision"]=dict(strong_weight=strong,selected=best,errors=scored,
                           peak_improvement=improvement,required_improvement=required,
                           low_reference_improvement=low_improvement,passed=improvement>required and low_improvement>0)
    save_json(file,state)
    print(f"{file.parent.name}: {best} gain={improvement:.4f} required={required:.4f}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["reference","search"])
    parser.add_argument("--out",type=Path,default=Path("runs/nonlinear_n2"))
    parser.add_argument("--seeds",type=int,nargs="+",default=TRIALS)
    parser.add_argument("--directions",type=int,nargs="+",choices=[0,1],default=[0,1])
    args=parser.parse_args()
    sources=[Path(__file__),Path(__file__).with_name("reference_quadratic3d.py"),Path(__file__).with_name("reference_pilot3d.py")]
    config=dict(amplitude=AMPLITUDE,budget=BUDGET,source=source_hash(),
                files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
                packages={p:importlib.metadata.version(p) for p in ("numpy","pyamg","scipy","scikit-fem","gmsh")})
    for s in args.seeds:
        for direction in args.directions:
            prob=specimen(s,ANGLES[direction])
            folder=args.out/f"{s}_{direction}"
            folder.mkdir(parents=True,exist_ok=True)
            file=folder/f"{args.phase}.json"
            state=json.loads(file.read_text()) if file.exists() else dict(config=config,problem=json.loads(prob.to_json()),solves={})
            if state["config"]!=config or state["problem"]!=json.loads(prob.to_json()):
                raise ValueError("Different run sources, settings, or geometry")
            try:
                np.random.seed(0)
                if args.phase=="reference":
                    references(prob,state,file)
                else:
                    refpath=folder/"reference.json"
                    ref=json.loads(refpath.read_text())
                    if ref["config"]!=config or ref["problem"]!=state["problem"]:
                        raise ValueError("Incompatible reference")
                    rh=hashlib.sha256(refpath.read_bytes()).hexdigest()
                    if state.setdefault("reference_sha256",rh)!=rh:
                        raise ValueError("Reference changed")
                    search(prob,state,file,ref)
            except Exception as exc:
                state.setdefault("failures",[]).append(str(exc))
                save_json(file,state)
                raise


if __name__=="__main__":
    main()
