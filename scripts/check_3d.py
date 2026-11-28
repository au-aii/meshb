"""Sanity checks for the 3D evaluator against known answers (Issue #18).

  uv run python scripts/check_3d.py

1. Plate with a central through hole in tension: peak von Mises / applied stress should approach
   the stress concentration factor. Peterson (finite width, gross stress): Kt_g = (2 + (1 - d/H)^3) / (1 - d/H).
2. Cantilever plate, out-of-plane end load: tip deflection vs Euler-Bernoulli F L^3 / (3 E I), and the
   plate-like value with E / (1 - nu^2). Linear tets are stiff in bending, so they converge from below.
3. Energy increases monotonically with refinement (displacement FEM bounds the energy from below),
   and AMR reaches a given energy with fewer elements than uniform meshes.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meshb.geometry import Circle, Problem  # noqa: E402
from meshb3d.evaluator import amr3d, run3d  # noqa: E402
from meshb3d.fem import NU  # noqa: E402
from meshb3d.geometry import H, T, W, Problem3D  # noqa: E402
from meshb3d.sizing import uniform_field3d  # noqa: E402


def timed(fn, *a, **k):
    t0 = time.time()
    out = fn(*a, **k)
    return out, time.time() - t0


def main():
    r = 0.1
    hole = Problem3D(layout=Problem(holes=[Circle(1.0, 0.5, r)], load_angle=0.0), tilt=0.0)
    kt = (2 + (1 - 2 * r / H) ** 3) / (1 - 2 * r / H)
    print(f"[1] hole in tension, Peterson Kt_g = {kt:.3f}")
    for n in (20000, 80000):
        sol, dt = timed(run3d, hole, uniform_field3d(hole), n)
        print(f"    uniform {sol.n_elem:6d} tets  peak/applied {sol.qoi:.3f}  energy {sol.energy:.6f}  {dt:.1f}s")
    (_, sol), dt = timed(amr3d, hole, 20000, iters=4)
    print(f"    AMR     {sol.n_elem:6d} tets  peak/applied {sol.qoi:.3f}  energy {sol.energy:.6f}  {dt:.1f}s (5 solves)")

    bend = Problem3D(layout=Problem(load_angle=0.0), tilt=math.pi / 2)
    F, I = H * T, H * T**3 / 12
    eb = F * W**3 / (3 * I)
    print(f"[2] cantilever, Euler-Bernoulli {eb:.1f}, plate-like {eb * (1 - NU**2):.1f}")
    for n in (20000, 80000):
        sol, dt = timed(run3d, bend, uniform_field3d(bend), n)
        tip = np.abs(sol.p[:, 0] - W) < 1e-7
        print(f"    uniform {sol.n_elem:6d} tets  tip u_z {sol.u[tip, 2].mean():.1f}  {dt:.1f}s")


if __name__ == "__main__":
    main()
