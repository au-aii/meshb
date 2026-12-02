import math
import unittest

import numpy as np
from skfem import MeshTet

from meshb.geometry import Problem
from meshb3d.geometry import H, T, W, Problem3D
from meshb3d.hyperelastic import material, solve_hyperelastic, element_response, linear_geometry
from meshb3d.fem import solve3d


class HyperelasticTests(unittest.TestCase):
    def setUp(self):
        self.mesh = MeshTet.init_tensor(np.linspace(0,W,5),np.linspace(0,H,4),np.linspace(0,T,3))
        self.prob = Problem3D(Problem())
        self.geo = linear_geometry(self.mesh.p.T,self.mesh.t.T)

    def test_rigid_rotation_has_zero_stress_and_energy(self):
        angle=.45
        f=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1.]])
        energy,p,*_=material(f[None,None],.3)
        np.testing.assert_allclose(energy,0,atol=1e-12)
        np.testing.assert_allclose(p,0,atol=1e-12)

    def test_consistent_tangent(self):
        rng=np.random.default_rng(17)
        g=self.geo.grads[:2]
        w=self.geo.weights[:2]
        u=rng.normal(0,.005,(2,4,3))
        v=rng.normal(size=u.shape)
        _,force,k=element_response(u,g,w,.3,True)
        plus=element_response(u+1e-7*v,g,w,.3,False)[1]
        minus=element_response(u-1e-7*v,g,w,.3,False)[1]
        np.testing.assert_allclose(((plus-minus)/2e-7).reshape(2,12),
                                   (k@v.reshape(2,12,1))[:,:,0],rtol=1e-6,atol=1e-8)

    def test_finite_stretch_and_load_steps(self):
        stretch=1.15
        load=.5*(stretch-1/stretch)
        one=solve_hyperelastic(self.prob,self.geo,load,nu=0.,steps=1)
        four=solve_hyperelastic(self.prob,self.geo,load,nu=0.,steps=4)
        exact=np.zeros_like(one.u)
        exact[:,0]=(stretch-1)*self.geo.xyz[:,0]
        np.testing.assert_allclose(one.u,exact,rtol=1e-6,atol=1e-9)
        np.testing.assert_allclose(one.u,four.u,rtol=1e-6,atol=1e-9)
        np.testing.assert_allclose(one.sigma[:,0,0],load,rtol=1e-6)
        expected=W*H*T*(.25*(stretch**2-1)-.5*math.log(stretch))
        self.assertLess(abs(one.energy/expected-1),1e-6)

    def test_small_load_agrees_with_linear_fem(self):
        prob=Problem3D(Problem(load_angle=.3),tilt=.35)
        nonlinear=solve_hyperelastic(prob,self.geo,1e-6,steps=1)
        linear=solve3d(prob,self.mesh.p.T,self.mesh.t.T)
        self.assertLess(np.linalg.norm(nonlinear.u/1e-6-linear.u)/np.linalg.norm(linear.u),1e-3)

