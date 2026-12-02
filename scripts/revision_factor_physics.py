"""Run the frozen F1 reference/AMR protocol on the new six-plate R1 cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time

HERE = Path(__file__).resolve().parents[1]
DEFAULT_OUT = HERE / "runs" / "revision_factor"
TEST = tuple(range(510300, 510306))
TRAIN = (1101, 1102, 1103, 1104, 2000, 2001, 2002, 2003, 3000, 3001)
UPSTREAM = "85b960af33955b298d41b43ad9e371dc47be222a"
SOURCE_FINGERPRINT = "174a2a5c2a420ba50b85f8ef8f368a43f673ad7e0cce3441ea101aaf8c86deff"


def activate(source):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(source.resolve()))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path):
    contents = path.read_bytes()
    if path.suffix in (".py", ".md", ".json", ".lock"):
        contents = contents.replace(b"\r\n", b"\n")
    return hashlib.sha256(contents).hexdigest()


def config(source, out):
    files = [*sorted((source / "meshb3d").glob("*.py")), source / "meshb" / "geometry.py",
             source / "uv.lock", *(source / "scripts" / (name + ".py") for name in
             ("holdout3d", "transfer_data3d", "transfer_model3d", "transfer_evaluate3d",
              "nonlinear_study3d", "reference_pilot3d", "reference_quadratic3d", "bend_teacher3d",
              "linear_data3d", "benchmark_solver3d", "summarize_headroom3d"))]
    hashes = {p.relative_to(source).as_posix(): file_hash(p) for p in files}
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != SOURCE_FINGERPRINT:
        raise ValueError(f"Upstream files differ from commit {UPSTREAM}")
    return dict(upstream=UPSTREAM, protocol=file_hash(out / "protocol.md"), train=TRAIN, test=TEST, files=hashes)


@contextmanager
def large_solve(out):
    from contextlib import ExitStack
    from scripts.linear_data3d import exclusive_output
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(exclusive_output(out / "large_solve_lock"))
                break
            except RuntimeError as exc:
                if "already in use" not in str(exc):
                    raise
                time.sleep(3)
        yield


def solve(source, out, seed, direction):
    activate(source)
    from scripts.holdout3d import target_problem, reference_and_baselines, NumericalFailure
    from scripts.benchmark_solver3d import save_json
    folder = out / "data" / f"{seed}_{direction}"
    prob = target_problem(seed, direction, False)
    try:
        while True:
            try:
                reference_and_baselines(folder, prob, direction, large_solve(out))
                break
            except RuntimeError as exc:
                if "already in use" not in str(exc):
                    raise
                time.sleep(10)
        data = read(folder / "data.json")
        status = dict(valid=data["valid"], reason=None if data["valid"] else "reference uncertified")
    except NumericalFailure as exc:
        status = dict(valid=False, reason=str(exc))
    save_json(folder / "status.json", status)
    return f"{seed}_{direction} {status}"


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True, help="checked-out upstream source and runs")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case", nargs=2, type=int, metavar=("PLATE", "LOAD"))
    args = parser.parse_args()
    activate(args.source)
    from scripts.benchmark_solver3d import save_json
    record = config(args.source, args.out)
    dest = args.out / "registration.json"
    if dest.exists() and read(dest) != json.loads(json.dumps(record)):
        raise ValueError("Registered source or protocol changed")
    if args.case:
        s, d = args.case
        if not dest.exists() or s not in TEST or d not in (0, 1):
            raise ValueError("Missing registration or unregistered target")
        print(solve(args.source, args.out, s, d), flush=True)
        raise SystemExit(0)
    if not dest.exists():
        save_json(dest, record)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(subprocess.run, [sys.executable, "-B", "-u", __file__,
            "--source", str(args.source), "--out", str(args.out), "--case", str(s), str(d)], check=True)
            for s in TEST for d in (0, 1)]
        for future in as_completed(futures):
            future.result()
