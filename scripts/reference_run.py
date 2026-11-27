#!/usr/bin/env python3
"""Run an official MOFChecker installation over CIFs and write one JSON record per CIF.

Run this with the reference interpreter, e.g.

    $REFERENCE_VENV/bin/python scripts/reference_run.py --cif_dir CIFS --out ref.jsonl \
        --protocol native --workers 32

Protocols: ``native`` = ``MOFChecker.from_cif(path)`` (0.9.6 defaults);
``structure`` = ``MOFChecker(Structure.from_file(path), symprec=None,
angle_tolerance=None, primitive=False)``. Each descriptor is evaluated on its own
so one failure cannot hide the others.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

warnings.filterwarnings("ignore")


def construct(path: str, protocol: str):
    from mofchecker import MOFChecker

    if protocol == "native":
        return MOFChecker.from_cif(path)
    from pymatgen.core import Structure

    return MOFChecker(Structure.from_file(path), symprec=None, angle_tolerance=None, primitive=False)


def jsonable(value):
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return str(value)


def evaluate(task: tuple[str, str, list[str] | None]) -> dict:
    path, protocol, descriptors = task
    record = {"id": Path(path).stem, "ok": False}
    started = time.perf_counter()
    try:
        checker = construct(path, protocol)
    except Exception as exc:  # noqa: BLE001
        return record | {"error": f"{type(exc).__name__}: {exc}"[:300]}
    from mofchecker import DESCRIPTORS

    errors = {}
    for name in descriptors or DESCRIPTORS:
        try:
            record[name] = jsonable(getattr(checker, name))
        except Exception as exc:  # noqa: BLE001
            errors[name] = f"{type(exc).__name__}: {exc}"[:300]
    return record | {"ok": True, "errors": errors, "seconds": time.perf_counter() - started}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif_dir", type=Path)
    parser.add_argument("--input_list", type=Path, help="file with one CIF path per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", choices=("native", "structure"), default="native")
    parser.add_argument("-d", "--descriptors", action="append")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.input_list:
        paths = [line.strip() for line in args.input_list.read_text().splitlines() if line.strip()]
    else:
        paths = sorted(map(str, args.cif_dir.glob("*.cif")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(path, args.protocol, args.descriptors) for path in paths]
    started = time.perf_counter()
    with args.out.open("w") as output, Pool(args.workers) as pool:
        for record in pool.imap_unordered(evaluate, tasks, chunksize=1):
            output.write(json.dumps(record) + "\n")
    print(json.dumps({"n": len(paths), "seconds": time.perf_counter() - started, "workers": args.workers}))


if __name__ == "__main__":
    main()
