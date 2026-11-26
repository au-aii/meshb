"""Procedural 2D problems: a plate with holes / edge notches, fixed on the left, loaded on the right.

The plate size is fixed (W x H = 2 x 1) in this first prototype so that every
problem maps onto the same 64 x 128 input grid. Shape variety comes from holes,
notches and the direction of the load.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

W, H = 2.0, 1.0
QOI_BAND = 1.0  # QoI = peak stress within QOI_BAND * r of a hole/notch edge (the stress concentration)


@dataclass
class Circle:
    cx: float
    cy: float
    r: float


@dataclass
class Problem:
    holes: list[Circle] = field(default_factory=list)
    notches: list[Circle] = field(default_factory=list)  # discs centred on the top/bottom edge
    load_angle: float = 0.0  # radians, traction direction on the right edge
    seed: int = 0
    family: str = "holes"

    @property
    def cuts(self) -> list[Circle]:
        return self.holes + self.notches

    @property
    def traction(self) -> tuple[float, float]:
        return math.cos(self.load_angle), math.sin(self.load_angle)

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_dict(d: dict) -> "Problem":
        return Problem(
            holes=[Circle(**c) for c in d["holes"]],
            notches=[Circle(**c) for c in d["notches"]],
            load_angle=d["load_angle"],
            seed=d["seed"],
            family=d.get("family", "holes"),
        )


def _fits(c: Circle, others: list[Circle], gap: float) -> bool:
    return all(math.hypot(c.cx - o.cx, c.cy - o.cy) > c.r + o.r + gap for o in others)


def sample_problem(seed: int, family: str = "holes") -> Problem:
    """family: 'holes' (training distribution) or 'notches' (unseen feature, for OOD tests)."""
    rng = np.random.default_rng(seed)
    holes: list[Circle] = []
    notches: list[Circle] = []
    if family == "holes":
        n_holes = int(rng.integers(1, 4))
    elif family == "notches":
        n_holes = int(rng.integers(0, 2))
        for _ in range(50):
            if len(notches) >= int(rng.integers(1, 3)):
                break
            r = float(rng.uniform(0.06, 0.2))
            c = Circle(float(rng.uniform(0.45, W - 0.3)), float(rng.choice([0.0, H])), r)
            if _fits(c, notches, 0.1):
                notches.append(c)
    else:
        raise ValueError(family)
    for _ in range(200):
        if len(holes) >= n_holes:
            break
        r = float(rng.uniform(0.05, 0.2))
        c = Circle(float(rng.uniform(0.35 + r, W - 0.25 - r)), float(rng.uniform(r + 0.08, H - r - 0.08)), r)
        if _fits(c, holes + notches, 0.08):
            holes.append(c)
    angle = float(rng.uniform(-math.pi / 4, math.pi / 4))
    return Problem(holes=holes, notches=notches, load_angle=angle, seed=seed, family=family)


def inside(prob: Problem, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = (x >= 0) & (x <= W) & (y >= 0) & (y <= H)
    for c in prob.cuts:
        m &= (x - c.cx) ** 2 + (y - c.cy) ** 2 > c.r**2
    return m


def signed_distance(prob: Problem, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Positive inside. Exact for the rectangle and the discs; close enough at notch edges."""
    d = np.minimum.reduce([x, W - x, y, H - y])
    for c in prob.cuts:
        d = np.minimum(d, np.hypot(x - c.cx, y - c.cy) - c.r)
    return d


def near_features(prob: Problem, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Where the design quantity lives: close to a hole or notch. This keeps the QoI away
    from the clamped corners, whose stress is singular and never converges."""
    m = np.zeros_like(x, dtype=bool)
    for c in prob.cuts:
        m |= np.hypot(x - c.cx, y - c.cy) - c.r < max(QOI_BAND * c.r, 0.05)
    return m
