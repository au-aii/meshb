"""Train the #18 supervised 3D pilot on frozen AMR labels and emit one field per unseen case."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.linear_data3d import DEFAULT_OUT, SPLITS, digest, encode, exclusive_output, sample_problem3d
from scripts.benchmark_solver3d import save_json
import numpy as np
import torch
from torch import nn


def block(cin, cout):
    return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU())


class PilotUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.bottom = block(9, 8), block(8, 16), block(16, 32)
        self.dec2, self.dec1 = block(48, 16), block(24, 8)
        self.head = nn.Conv3d(8, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(nn.functional.max_pool3d(a, 2))
        c = self.bottom(nn.functional.max_pool3d(b, 2))
        d = self.dec2(torch.cat([nn.functional.interpolate(c, size=b.shape[2:]), b], 1))
        return self.head(self.dec1(torch.cat([nn.functional.interpolate(d, size=a.shape[2:]), a], 1)))[:, 0]


def centered_loss(pred, label, mask):
    delta = pred - label
    count = mask.sum((1, 2, 3), keepdim=True).clamp_min(1)
    center = (delta * mask).sum((1, 2, 3), keepdim=True) / count
    return ((delta - center).square() * mask).sum() / count.sum()


def load_examples(out, manifest, split, device):
    examples = []
    for seed in SPLITS[split]:
        file = out / f"{split}_{seed}" / "fields.npz"
        if digest(file) != manifest["cases"][str(seed)]["solves"]["amr"]["file_hash"]:
            raise ValueError(f"Invalid label for {seed}")
        with np.load(file, allow_pickle=False) as archive:
            examples.append(tuple(torch.from_numpy(archive[k][None]).to(device) for k in ("x", "label", "mask")))
    return examples


def train(out, seed, device):
    manifest = json.loads((out / "data_results.json").read_text(encoding="utf-8"))
    train_set = load_examples(out, manifest, "train", device)
    val_set = load_examples(out, manifest, "val", device)
    directory = out / f"seed{seed}"
    directory.mkdir(exist_ok=True)
    config = dict(seed=seed, epochs=24, learning_rate=.002, architecture="3D UNet base8 depth2 nearest",
                  data_config=manifest["config"], data_files=[manifest["cases"][str(s)]["solves"]["amr"]["file_hash"]
                    for split in ("train", "val") for s in SPLITS[split]],
                  source=digest(Path(__file__)), torch=str(torch.__version__), device=str(device))
    torch.manual_seed(seed)
    model = PilotUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    ckpt = directory / "model.pt"
    history, best_loss, best_weights, elapsed = [], float("inf"), None, 0.
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Training checkpoint differs from configuration")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, best_loss = saved["history"], saved["best_loss"]
        best_weights, elapsed = saved["best"], saved["elapsed"]
    for epoch in range(len(history), config["epochs"]):
        start = time.perf_counter()
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(train_set))
        model.train()
        for i in order:
            x, label, mask = train_set[i]
            opt.zero_grad()
            loss = centered_loss(model(x), label, mask)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(np.mean([centered_loss(model(x), label, mask).item() for x, label, mask in val_set]))
        if not np.isfinite(val):
            raise ArithmeticError("Nonfinite validation loss")
        history.append(val)
        if val < best_loss:
            best_loss = val
            best_weights = copy.deepcopy(model.state_dict())
        elapsed += time.perf_counter() - start
        temp = directory / "checkpoint.tmp"
        torch.save(dict(config=config, model=model.state_dict(), optimizer=opt.state_dict(), best=best_weights,
                        best_loss=best_loss, history=history, elapsed=elapsed), temp)
        os.replace(temp, ckpt)
    model.load_state_dict(best_weights)
    model.eval()
    predictions = {}
    with torch.no_grad():
        for split in ("test", "ood"):
            for case in SPLITS[split]:
                prob = sample_problem3d(case, "notches" if split == "ood" else "holes")
                start = time.perf_counter()
                x = torch.from_numpy(encode(prob)[None]).to(device)
                pred = model(x)[0].cpu().numpy()
                # Normalize inside the solid; meshing sets the level required for the budget.
                pred -= pred[x[0, 0].cpu().numpy().astype(bool)].mean()
                if not np.isfinite(pred).all():
                    raise ArithmeticError("Nonfinite predicted sizing")
                file = directory / f"{case}.npy"
                np.save(file, pred, allow_pickle=False)
                predictions[str(case)] = dict(encode_predict_seconds=time.perf_counter() - start, sha256=digest(file))
    save_json(directory / "training.json", dict(config=config, best_epoch=int(np.argmin(history)) + 1,
              validation_losses=history, training_seconds=elapsed, predictions=predictions))
    print(f"seed {seed}: best val={best_loss:.6f}, training={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with exclusive_output(args.out):
        for s in (0, 1, 2):
            train(args.out, s, torch.device(args.device))
