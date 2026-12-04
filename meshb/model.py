"""Model B, first version: a small U-Net from the input image to a relative log-size field."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
    )


class UNet(nn.Module):
    def __init__(self, cin: int = 7, base: int = 16, depth: int = 3, *, outputs: int = 1):
        super().__init__()
        chans = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([block(cin, chans[0])] + [block(chans[i], chans[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([block(chans[i + 1] + chans[i], chans[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chans[0], outputs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for u in self.up:
            s = skips.pop()
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        field = self.head(x)
        return field[:, 0] if self.head.out_channels == 1 else field


def masked_centered_mse(pred: torch.Tensor, label: torch.Tensor, mask: torch.Tensor,
                        weight: torch.Tensor | None = None) -> torch.Tensor:
    """Only the *shape* of the field matters (the budget sets its level), so both fields
    are centred inside the domain before the squared error. `weight` (same shape) lets
    some pixels count more, e.g. near holes where the teacher's field is sharpest."""
    m = mask.float()
    n = m.sum((1, 2)).clamp_min(1)
    pc = pred - (pred * m).sum((1, 2), keepdim=True) / n[:, None, None]
    lc = label - (label * m).sum((1, 2), keepdim=True) / n[:, None, None]
    w = m if weight is None else m * weight
    return (((pc - lc) ** 2) * w).sum() / w.sum()
