"""Download or verify the eight original DeepJEB v1.0 designs used for the pilot.

Usage: python scripts/deepjeb_download.py --out /path/to/deepjeb-cache
Offline verification: add --verify-only.
Source: Hong et al., J. Mechanical Design (2025), doi:10.1115/1.4067089, ODC-By 1.0.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
import tempfile
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).resolve().parents[1] / "runs/deepjeb_source/manifest.json"
BLOCK = 1 << 20


def check_size_and_hash(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Unexpected file size: {path}")
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(BLOCK), b""):
            digest.update(block)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def save_checked(source, output, record):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with temp_path.open("wb") as stream:
            for block in iter(lambda: source.read(BLOCK), b""):
                stream.write(block)
        check_size_and_hash(temp_path, record)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)


def missing_files(records, out, verify_only):
    missing = set()
    for record in records:
        path = out / record["path"]
        if path.is_file():
            check_size_and_hash(path, record)
        elif verify_only:
            raise FileNotFoundError(path)
        else:
            missing.add(record["path"])
    return missing


def fetch_archive(manifest, name, out, verify_only):
    records = manifest["files"][name]
    missing = missing_files(records, out, verify_only)
    if not missing:
        return
    cap = manifest["archive_prefix_bytes"][name]
    url = manifest["source"] + f"{name}.tar.gz?prefix={cap}"
    req = Request(url, headers={"Range": f"bytes=0-{cap - 1}"})
    with urlopen(req, timeout=180) as response:
        byte_range = response.headers.get("Content-Range", "")
        if response.status != 206 or not byte_range.startswith("bytes 0-"):
            raise OSError(f"{name}: server did not return the requested prefix")
        with tarfile.open(fileobj=io.BufferedReader(response, BLOCK), mode="r|gz",
                          bufsize=BLOCK // 8) as archive:
            members = (member for member in archive if member.isfile())
            for record in records:
                member = next(members, None)
                if member is None or (member.name, member.size) != (record["path"], record["bytes"]):
                    raise ValueError(f"{name}: archive differs at {record['path']}")
                if member.name in missing:
                    with archive.extractfile(member) as source:
                        save_checked(source, out / record["path"], record)
                    missing.remove(member.name)
                if not missing:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="cache directory, outside the repository")
    parser.add_argument("--verify-only", action="store_true", help="verify all cached files offline")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    out = args.out.resolve()
    license_record = manifest["license_file"]
    if missing_files([license_record], out, args.verify_only):
        with urlopen(manifest["source"] + license_record["remote"], timeout=30) as license_source:
            save_checked(license_source, out / license_record["path"], license_record)
    with ThreadPoolExecutor(max_workers=5) as workers:
        jobs = [workers.submit(fetch_archive, manifest, name, out, args.verify_only)
                for name in manifest["files"]]
        for job in jobs:
            job.result()
    ids = manifest["design_ids"]
    nfiles = 1 + sum(len(group) for group in manifest["files"].values())
    print(f"Verified {nfiles} files, {len(ids)} design IDs: {', '.join(ids)}")


if __name__ == "__main__":
    main()
