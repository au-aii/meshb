"""Check a candidate meshb v0.1 ZIP against the published data and training logs."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
# git ls-tree -r 90faffa937133e4b8fdf22f955dbfe0308985d9f -- data
DATA = {
    "data/ood.npz": "7788006b04943b1318c063f288186b845cc98b2f",
    "data/ood_w3.npz": "e6189758c1f111a9a9da1d68a3af287ceb380cbe",
    "data/test.npz": "966242e03fa48e4ff87237753d2846e8362ffa64",
    "data/test_w3.npz": "e94654b106aa38f49ef34687383eb8d89f23bad1",
    "data/train.npz": "143fbe3c821c25820796603204cc489f19190f06",
    "data/train_w3.npz": "04bac7718cba46fcf334437b6d8b0674569aa949",
}
MODELS = [f"runs/unet16{variant}_s{seed}/model.pt"
          for variant in ("", "_noload", "_w3", "_w10", "_w30", "_w100")
          for seed in range(3)]


def locate_members(archive):
    expected = set(DATA).union(MODELS)
    members = {}
    roots = set()
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
            raise ValueError(f"invalid archive path: {info.filename}")
        for depth in (2, 3):
            name = "/".join(path.parts[-depth:])
            if name not in expected:
                continue
            if name in members:
                raise ValueError(f"duplicate archive member: {name}")
            roots.add(path.parts[:-depth])
            members[name] = info
            break
    if len(roots) > 1:
        raise ValueError("required files do not share one archive root")
    missing = sorted(expected - members.keys())
    if missing:
        raise ValueError("missing required files:\n" + "\n".join(missing))
    return members


def check_model(name, payload, model, torch):
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    args = checkpoint["args"]
    log = ROOT / Path(name).with_name("train_log.json")
    expected = json.loads(log.read_text(encoding="utf-8"))["args"]
    for key, value in expected.items():
        actual = args[key]
        if key in ("data", "out"):
            value = PurePosixPath(value.replace("\\", "/")).name
            actual = PurePosixPath(actual.replace("\\", "/")).name
        if actual != value:
            raise ValueError(f"{name}: {key}={actual!r} (expected {value!r})")
    if args.get("feature_loss_weight", 0) != 0 or checkpoint["cin"] != 7:
        raise ValueError(f"{name}: incompatible training loss or input channels")
    model.load_state_dict(checkpoint["state"], strict=True)
    for key, parameter in model.state_dict().items():
        if not torch.isfinite(parameter).all().item():
            raise ValueError(f"{name}: non-finite values in {key}")


def verify(path):
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        members = locate_members(archive)
        import torch
        sys.path.insert(0, str(ROOT))
        from meshb.model import UNet

        model = UNet(cin=7, base=16)
        digests = {}
        for name, info in sorted(members.items()):
            # All known datasets and this U-Net fit comfortably below this size.
            if info.file_size > 64 * 1024 * 1024:
                raise ValueError(f"unexpected member size: {name}")
            payload = archive.read(info)
            if name in DATA:
                header = f"blob {len(payload)}\0".encode("ascii")
                if hashlib.sha1(header + payload).hexdigest() != DATA[name]:
                    raise ValueError(f"{name}: differs from the published dataset")
            else:
                check_model(name, payload, model, torch)
            digests[name] = hashlib.sha256(payload).hexdigest()
        stream.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"archive_sha256": digest.hexdigest(), "member_sha256": digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        report = verify(args.archive)
    except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
