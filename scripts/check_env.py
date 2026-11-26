"""Check that this machine can run the whole pipeline, and how fast.

  python scripts/check_env.py

Prints library versions, the GPU, and times one mesh+solve, one AMR teacher and 20 training steps.
"""
from __future__ import annotations

import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    print("python  ", sys.version.split()[0], platform.system(), platform.machine())
    import gmsh
    import numpy as np
    import scipy
    import torch
    print("numpy   ", np.__version__, "| scipy", scipy.__version__, "| gmsh", gmsh.__version__, "| torch", torch.__version__)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU      {p.name}, {p.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}")
        dev = "cuda"
    elif torch.backends.mps.is_available():
        print("GPU      Apple MPS")
        dev = "mps"
    else:
        print("GPU      none (torch.cuda.is_available() is False). On an NVIDIA machine this means the CPU build of torch was installed.")
        dev = "cpu"

    from meshb.evaluator import amr, run
    from meshb.geometry import sample_problem
    from meshb.sizing import uniform_field
    prob = sample_problem(3)
    t0 = time.time()
    sol = run(prob, uniform_field(prob), 2000)
    print(f"mesh+solve  {sol.n_elem} triangles in {time.time() - t0:.2f}s  (peak stress {sol.qoi:.3f})")
    t0 = time.time()
    amr(prob, 2000)
    print(f"AMR teacher (7 solves) in {time.time() - t0:.2f}s")

    from meshb.model import UNet, masked_centered_mse
    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    x = torch.randn(16, 7, 64, 128, device=dev)
    y = torch.randn(16, 64, 128, device=dev)
    m = torch.ones(16, 64, 128, dtype=torch.bool, device=dev)
    for i in range(25):
        if i == 5:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        loss = masked_centered_mse(model(x), y, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if dev == "cuda":
        torch.cuda.synchronize()
    step = (time.time() - t0) / 20
    print(f"train step (batch 16) {step * 1000:.1f} ms on {dev}  -> about {step * 16 * 60:.0f}s for 60 epochs of 280 problems")
    print("OK")


if __name__ == "__main__":
    main()
