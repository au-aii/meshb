"""Train model B on a dataset made by make_dataset.py.

  python scripts/train.py --data data/train.npz --out runs/unet16_s0 --seed 0

Runs on CPU here; on a 4070 Ti or Colab it picks up CUDA automatically.
The validation loss is only a proxy: the real score comes from scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json as _json  # noqa: E402

from meshb.geometry import Problem, near_features  # noqa: E402
from meshb.model import UNet, masked_centered_mse  # noqa: E402
from meshb.raster import flip_y  # noqa: E402
from meshb.sizing import GX, GY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--no-flip", action="store_true", help="disable the mirror augmentation (for A/B)")
    ap.add_argument("--drop-load", action="store_true", help="zero the load channels (ablation: shape only)")
    ap.add_argument("--feature-loss-weight", type=float, default=0.0,
                    help="extra loss weight on pixels near holes / notches (E8). 0 = plain loss")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = a.device
    print("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    d = np.load(a.data)
    x, y, m = d["x"].copy(), d["label"], d["mask"]
    if a.feature_loss_weight > 0:
        probs = [Problem.from_dict(r["problem"]) for r in _json.loads(str(d["meta"]))]
        wmap = np.stack([1.0 + a.feature_loss_weight * near_features(p, GX, GY) for p in probs]).astype(np.float32)
    else:
        wmap = np.ones_like(y, dtype=np.float32)
    if a.drop_load:
        x[:, 3:5] = 0
    idx = rng.permutation(len(x))
    n_val = max(1, int(len(x) * a.val_frac))
    val, tr = idx[:n_val], idx[n_val:]

    def batches(ids, shuffle):
        ids = rng.permutation(ids) if shuffle else ids
        for i in range(0, len(ids), a.batch):
            b = ids[i:i + a.batch]
            xb, yb, mb, wb = x[b], y[b], m[b], wmap[b]
            if shuffle and not a.no_flip:
                f = rng.random(len(b)) < 0.5
                xb, yb, mb, wb = xb.copy(), yb.copy(), mb.copy(), wb.copy()
                xb[f], yb[f] = flip_y(xb[f], yb[f])
                mb[f] = mb[f][:, ::-1, :]
                wb[f] = wb[f][:, ::-1, :]
            yield tuple(torch.from_numpy(np.ascontiguousarray(t)).to(dev) for t in (xb, yb, mb, wb))

    model = UNet(cin=x.shape[1], base=a.base).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    log = []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tl = []
        for xb, yb, mb, wb in batches(tr, True):
            loss = masked_centered_mse(model(xb), yb, mb, wb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = [masked_centered_mse(model(xb), yb, mb).item() for xb, yb, mb, _ in batches(val, False)]
        log.append(dict(epoch=ep + 1, train=float(np.mean(tl)), val=float(np.mean(vl))))
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"ep {ep + 1:4d}  train {log[-1]['train']:.4f}  val {log[-1]['val']:.4f}  {time.time() - t0:.0f}s", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, args=vars(a), cin=x.shape[1]), out / "model.pt")
    (out / "train_log.json").write_text(json.dumps(dict(args=vars(a), log=log, device=dev), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
