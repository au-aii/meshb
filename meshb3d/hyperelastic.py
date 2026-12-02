"""Total-Lagrangian compressible neo-Hookean elasticity with nominal surface traction."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pyamg
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import cg, spsolve
from skfem import MeshTet

from .fem import compliance_energy, shape_gradients, von_mises3d
from .geometry import W, near_features3d


@dataclass
class TetGeometry:
    xyz: np.ndarray
    cells: np.ndarray
    grads: np.ndarray
    weights: np.ndarray
    face_integrals: np.ndarray
    node_grads: np.ndarray | None = None


def face_integrals(lin, xyz, mid_edges=None):
    right = lin.facets_satisfying(lambda x: x[0] > W - 1e-8, boundaries_only=True)
    pf = lin.p.T[lin.facets[:, right].T]
    areas = np.linalg.norm(np.cross(pf[:,1]-pf[:,0],pf[:,2]-pf[:,0]),axis=1)/2
    data = np.zeros(len(xyz))
    nodes = lin.facets[:,right] if mid_edges is None else mid_edges[lin.f2e[:,right]]
    for ids in nodes:
        np.add.at(data, ids, areas/3)
    if data.sum() <= 0:
        raise ValueError("Missing loaded face")
    return data


def linear_geometry(p, t):
    lin = MeshTet(p.T.copy(),t.T.copy())
    p, t = lin.p.T, lin.t.T
    g,vol = shape_gradients(p,t)
    return TetGeometry(p,t,g[:,None],vol[:,None],face_integrals(lin,p))


def material(f, nu):
    j = np.linalg.det(f)
    if np.any(j <= 0) or not np.isfinite(j).all():
        raise ValueError("Nonpositive deformation Jacobian")
    mu = 1/(2*(1+nu))
    lam = nu/((1+nu)*(1-2*nu))
    logj = np.log(j)
    invt = np.linalg.inv(f).swapaxes(-1,-2)
    a = lam*logj-mu
    psi = mu/2*((f*f).sum(axis=(-1,-2))-3)-mu*logj+lam/2*logj**2
    return psi, mu*f+a[...,None,None]*invt, invt, a, mu, lam


def element_response(u, g, w, nu, tangent):
    f = np.eye(3)+np.einsum("bni,bqnj->bqij",u,g)
    psi,p,invt,a,mu,lam = material(f,nu)
    force = np.einsum("bqij,bqnj,bq->bni",p,g,w)
    k = None
    if tangent:
        h = np.einsum("bqij,bqnj->bqni",invt,g)
        cells,_,nodes,_=g.shape
        flat = h.reshape(cells,-1,3*nodes)
        vol = w[:,:,None]
        eye_part = np.einsum("bqni,bqmi,bq->bnm",g,g,w)
        hth = flat.swapaxes(1,2) @ (vol * flat)
        mixed = flat.swapaxes(1,2) @ ((-a[:,:,None]*vol)*flat)
        k = (mu*eye_part[:,:,None,:,None]*np.eye(3)[None,None,:,None,:]
             + lam*hth.reshape(cells,nodes,3,nodes,3)
             + mixed.reshape(cells,nodes,3,nodes,3).swapaxes(2,4)).reshape(cells,3*nodes,3*nodes)
    return (psi*w).sum(),force,k


def assemble(mesh,u,nu,tangent):
    size=u.size
    k=csr_matrix((size,size)) if tangent else None
    force=np.zeros_like(u)
    energy=0.
    batch=2048 if mesh.cells.shape[1]==4 else 256
    for start in range(0,len(mesh.cells),batch):
        sl=slice(start,start+batch)
        ids=mesh.cells[sl]
        e,fi,ke=element_response(u[ids],mesh.grads[sl],mesh.weights[sl],nu,tangent)
        energy+=e
        np.add.at(force,ids.ravel(),fi.reshape(-1,3))
        if tangent:
            dofs=(3*ids[:,:,None]+np.arange(3)).reshape(len(ids),-1)
            rows=np.broadcast_to(dofs[:,:,None],ke.shape).ravel()
            cols=np.broadcast_to(dofs[:,None,:],ke.shape).ravel()
            k+=coo_matrix((ke.ravel(),(rows,cols)),shape=(size,size)).tocsr()
    return float(energy),force,k


@dataclass
class HyperSolution:
    p: np.ndarray
    t: np.ndarray
    u: np.ndarray
    sigma: np.ndarray
    eta: np.ndarray
    vol: np.ndarray
    energy: float
    qoi: float
    peak_xyz: list | None
    tip: list
    stats: dict


def recover(prob, mesh, u, nu, energy, stats):
    nodes=mesh.cells
    vol=mesh.weights.sum(axis=1)
    sigma=np.zeros((len(u),3,3))
    for start in range(0,len(nodes),512):
        sl=slice(start,start+512)
        ids=nodes[sl]
        g=mesh.grads[sl] if mesh.node_grads is None else mesh.node_grads[sl]
        f=np.eye(3)+np.einsum("bni,bqnj->bqij",u[ids],g)
        _,p,*_=material(f,nu)
        s=(p@f.swapaxes(2,3))/np.linalg.det(f)[:,:,None,None]
        s=np.broadcast_to(s,(len(ids),ids.shape[1],3,3))
        np.add.at(sigma,ids.ravel(),(vol[sl,None,None,None]*s).reshape(-1,3,3))
    mass=np.bincount(nodes.ravel(),weights=np.repeat(vol,nodes.shape[1]),minlength=len(u))
    sigma/=mass[:,None,None]
    vm=von_mises3d(sigma)
    ids=np.flatnonzero(near_features3d(prob,*mesh.xyz.T))
    peak=ids[np.argmax(vm[ids])] if ids.size else None
    eta=np.empty(0)
    if nodes.shape[1]==4:
        f=np.eye(3)+np.einsum("bni,bnj->bij",u[nodes],mesh.grads[:,0])
        _,p,*_=material(f,nu)
        stress=(p@f.swapaxes(1,2))/np.linalg.det(f)[:,None,None]
        eta=np.sqrt(np.maximum(0,vol*compliance_energy(sigma[nodes]-stress[:,None]).mean(axis=1)))
    tip=mesh.face_integrals@u/mesh.face_integrals.sum()
    return HyperSolution(mesh.xyz,nodes,u,sigma,eta,vol,energy,float(vm[peak]) if peak is not None else float("nan"),
                         mesh.xyz[peak].tolist() if peak is not None else None,tip.tolist(),stats)


def solve_hyperelastic(prob,mesh,amplitude,*,nu=.3,steps=4):
    started=perf_counter()
    u=np.zeros(mesh.xyz.shape, dtype=float, order="C")
    free=np.repeat(~np.isclose(mesh.xyz[:,0],0,atol=1e-8),3)
    load=amplitude*mesh.face_integrals[:,None]*np.asarray(prob.traction)
    preconditioner=None
    iterations=[]
    cg_steps=0
    for step in range(1,steps+1):
        f=load*(step/steps)
        rhs_norm=np.linalg.norm(f.ravel()[free])
        for it in range(32):
            energy,internal,k=assemble(mesh,u,nu,True)
            rhs=(f-internal).ravel()[free]
            residual=float(np.linalg.norm(rhs)/rhs_norm)
            if residual<1e-8:
                iterations.append(it)
                break
            a=k[free][:,free].tocsr()
            del k
            if len(rhs)<7500:
                du=spsolve(a,rhs)
            else:
                if preconditioner is None:
                    rigid=np.zeros((len(u),3,6))
                    for ax in range(3):
                        rigid[:,ax,ax]=1.
                        rigid[:,:,3+ax]=np.cross(np.eye(3)[ax],mesh.xyz-mesh.xyz.mean(axis=0))
                    b=rigid.reshape(-1,6)[free]
                    b/=np.linalg.norm(b,axis=0)
                    preconditioner=pyamg.smoothed_aggregation_solver(a,B=b,symmetry="symmetric").aspreconditioner()
                def count(_):
                    nonlocal cg_steps
                    cg_steps+=1
                du,info=cg(a,rhs,M=preconditioner,rtol=1e-9,atol=0,maxiter=2000,callback=count)
                if info:
                    raise ArithmeticError(f"Linear iteration did not converge: {info}")
            delta=np.zeros_like(u)
            delta.ravel()[free]=du
            potential=energy-f.ravel()@u.ravel()
            decrease=float(rhs@du)
            for backtrack in range(15):
                alpha=.5**backtrack
                trial=u+alpha*delta
                try:
                    e,fi,_=assemble(mesh,trial,nu,False)
                except ValueError:
                    continue
                trial_residual=np.linalg.norm((f-fi).ravel()[free])/rhs_norm
                if (trial_residual<residual or
                    (decrease>0 and e-f.ravel()@trial.ravel()<potential-1e-4*alpha*decrease)):
                    u=trial
                    break
            else:
                raise ArithmeticError(f"Line search failed at increment {step}, residual={residual}")
        else:
            raise ArithmeticError(f"Newton failed at increment {step}, residual={residual}")
    sol=recover(prob,mesh,u,nu,energy,dict(increments=steps,newton_steps=iterations,cg_steps=cg_steps,
                                          relative_residual=residual))
    sol.stats["seconds"]=perf_counter()-started
    return sol

