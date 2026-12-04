"""Problem -> input image for model B (channels x 64 x 128)."""
from __future__ import annotations

import numpy as np

from .geometry import H, W, Problem, signed_distance
from .sizing import GX, GY, NX, NY, domain_mask

CHANNELS = ["inside", "sdf", "fixed", "load_x", "load_y", "coord_x", "coord_y"]


def encode(prob: Problem) -> np.ndarray:
    mask = domain_mask(prob).astype(np.float32)
    sdf = np.clip(signed_distance(prob, GX, GY), -0.3, 0.3) / 0.3
    cell = W / NX
    fixed = (GX < 2 * cell).astype(np.float32) * mask
    loaded = (GX > W - 2 * cell).astype(np.float32) * mask
    return encode_channels(mask, sdf, fixed, loaded, prob.traction)


def encode_channels(mask, sdf, fixed, loaded, traction):
    """Construct model B's seven channels for either analytic or extracted geometry."""
    tx, ty = traction
    x = np.stack([
        mask,
        sdf.astype(np.float32),
        fixed,
        loaded * tx,
        loaded * ty,
        (GX / W).astype(np.float32),
        (GY / H).astype(np.float32),
    ])
    return x.astype(np.float32)


def flip_y(x: np.ndarray, label: np.ndarray | None = None):
    """Mirror symmetry y -> H - y: flip rows, negate the vertical load, flip the y coordinate."""
    xf = x[..., ::-1, :].copy()
    xf[..., 4, :, :] *= -1
    xf[..., 6, :, :] = 1 - xf[..., 6, :, :]
    if label is None:
        return xf
    return xf, label[..., ::-1, :].copy()


assert NY == 64 and NX == 128
