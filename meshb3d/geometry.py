"""3D problems: the 2D plate layout (holes, edge notches) extruded to a thickness T.

The load on the right face has an out-of-plane component (tilt), so the plate also bends and
the stress varies through the thickness: the problem is genuinely 3D, not plane stress.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from meshb.geometry import H, W, Problem, near_features, sample_problem

T = 0.4  # thickness (z from 0 to T)


@dataclass
class Problem3D:
    layout: Problem  # holes / notches / in-plane load angle, from the 2D sampler
    tilt: float = 0.0  # out-of-plane angle of the traction (radians)
    seed: int = 0

    @property
    def traction(self) -> tuple[float, float, float]:
        a, b = self.layout.load_angle, self.tilt
        return math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)

    @property
    def cuts(self):
        return self.layout.cuts

    def to_json(self) -> str:
        return json.dumps(dict(layout=asdict(self.layout), tilt=self.tilt, seed=self.seed))

    @staticmethod
    def from_dict(d: dict) -> "Problem3D":
        return Problem3D(layout=Problem.from_dict(d["layout"]), tilt=d["tilt"], seed=d["seed"])


def sample_problem3d(seed: int, family: str = "holes", max_tilt: float = math.pi / 6) -> Problem3D:
    rng = np.random.default_rng(seed + 7_000_000)  # independent of the 2D layout's stream
    return Problem3D(layout=sample_problem(seed, family), tilt=float(rng.uniform(-max_tilt, max_tilt)), seed=seed)


def near_features3d(prob: Problem3D, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Through features: the QoI region is the 2D band around each hole / notch, at every z."""
    return near_features(prob.layout, x, y)


__all__ = ["H", "T", "W", "Problem3D", "near_features3d", "sample_problem3d"]
