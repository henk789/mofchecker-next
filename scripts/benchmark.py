#!/usr/bin/env python3
"""Throughput of mofchecker-next vs an official MOFChecker on the same CIFs.

    python scripts/benchmark.py --cif_dir CIFS --sample 500 --workers 1 32 \
        --reference_python $REFERENCE_VENV/bin/python --report bench.json

The sample is a seeded random draw, written next to the report so reruns time
the same structures. Both sides compute the 26 MOFChecker 0.9.6 descriptors
through ``MOFChecker.from_cif``; times are wall-clock including worker start-up.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mofchecker_next import DESCRIPTORS
from mofchecker_next.batch import check_cif_paths


def pinned_sample(cif_dir: Path, size: int, seed: int) -> list[Path]:
    paths = sorted(cif_dir.glob("*.cif"))
    return sorted(random.Random(seed).sample(paths, min(size, len(paths))))


def time_next(paths: list[Path], workers: int) -> dict:
    started = time.perf_counter()
    results = check_cif_paths(paths, n_workers=workers, descriptors=DESCRIPTORS, timeout_s=600)
    seconds = time.perf_counter() - started
    return _timing(len(paths), workers, seconds, sum(bool(r.get("error") or r.get("errors")) for r in results))


def time_reference(paths: list[Path], workers: int, reference_python: str) -> dict:
    script = Path(__file__).with_name("reference_run.py")
    with tempfile.TemporaryDirectory() as directory:
        listing = Path(directory) / "paths.txt"
        listing.write_text("\n".join(map(str, paths)))
        output = Path(directory) / "reference.jsonl"
        started = time.perf_counter()
        subprocess.run(
            [reference_python, str(script), "--input_list", str(listing), "--out", str(output),
             "--workers", str(workers)],
            check=True, capture_output=True,
        )
        seconds = time.perf_counter() - started
        records = [json.loads(line) for line in output.read_text().splitlines()]
    return _timing(len(paths), workers, seconds, sum(bool(r.get("error") or r.get("errors")) for r in records))


def _timing(count: int, workers: int, seconds: float, failures: int) -> dict:
    return {
        "workers": workers,
        "structures": count,
        "seconds": round(seconds, 2),
        "structures_per_second": round(count / seconds, 2),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif_dir", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--reference_python", help="interpreter of an official MOFChecker install")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    paths = pinned_sample(args.cif_dir, args.sample, args.seed)
    rows = []
    for workers in args.workers:
        row = {"next": time_next(paths, workers)}
        if args.reference_python:
            row["reference"] = time_reference(paths, workers, args.reference_python)
            row["speedup"] = round(row["reference"]["seconds"] / row["next"]["seconds"], 2)
        rows.append(row)
        print(json.dumps(row), file=sys.stderr)
    report = {"sample": [str(path) for path in paths], "seed": args.seed, "rows": rows}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
