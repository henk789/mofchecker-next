#!/usr/bin/env python3
"""Compare mofchecker-next against a reference JSONL (from ``reference_run.py``).

    python scripts/parity.py --reference ref.jsonl --cif_dir CIFS --protocol native \
        --workers 32 --report parity.json

Every field present in the reference is compared. ``symmetry_hash`` counts as
equal when the reference value is the hash of the same Wyckoff-letter set in a
different order (MOFChecker hashes an unordered set, so its value depends on
``PYTHONHASHSEED``). ``path`` is compared by file name.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from mofchecker_next.batch import check_structures

SKIPPED_FIELDS = {"id", "ok", "error", "errors", "seconds", "protocol"}
ALIASES = {"has_suspicicious_terminal_oxo": "has_suspicious_terminal_oxo"}
PROTOCOLS = {
    "native": {},
    "structure": {"symprec": None, "angle_tolerance": None, "primitive": False},
}
MAX_PERMUTED_LETTERS = 10


def load_reference(path: Path) -> dict[str, dict]:
    return {record["id"]: record for record in map(json.loads, path.read_text().splitlines())}


def evaluate(reference: dict[str, dict], cif_dir: Path, protocol: str, workers: int, timeout_s: float):
    fields = sorted({key for record in reference.values() for key in record} - SKIPPED_FIELDS)
    paths = [cif_dir / f"{structure_id}.cif" for structure_id in sorted(reference)]
    inputs = paths if protocol == "native" else [_read_structure(path) for path in paths]
    names = [ALIASES.get(field, field) for field in fields]
    started = time.perf_counter()
    results = check_structures(
        inputs, n_workers=workers, descriptors=names, mode="0.9.6", timeout_s=timeout_s, **PROTOCOLS[protocol],
    )
    seconds = time.perf_counter() - started
    return {structure_id: result for structure_id, result in zip(sorted(reference), results)}, fields, seconds


def _read_structure(path: Path):
    from pymatgen.core import Structure

    return Structure.from_file(str(path))


def values_agree(field: str, expected, actual, structure_id: str, cif_dir: Path) -> bool:
    if field == "path":
        return Path(str(expected)).name == Path(str(actual)).name
    if field == "density":
        return abs(float(expected) - float(actual)) <= 1e-9 * abs(float(expected))
    if field == "is_porous":
        return str(expected) == str(actual)
    if field == "symmetry_hash" and expected != actual:
        return _same_wyckoff_set(expected, cif_dir / f"{structure_id}.cif")
    return expected == actual


def _same_wyckoff_set(reference_hash: str, cif_path: Path) -> bool:
    from mofchecker_next import MOFChecker

    checker = MOFChecker.from_cif(cif_path)
    letters = sorted(set(checker._symmetrized.wyckoff_letters))
    digest, _, number = reference_hash.rpartition("=")
    if number != str(checker.spacegroup_number) or len(letters) > MAX_PERMUTED_LETTERS:
        return False
    return any(
        base64.b64encode(hashlib.sha256(repr(order).encode()).digest()).decode() == digest + "="
        for order in itertools.permutations(letters)
    )


def compare(reference, candidates, fields, cif_dir: Path) -> dict:
    disagreements, examples, errors = Counter(), defaultdict(list), Counter()
    for structure_id, expected in reference.items():
        actual = candidates[structure_id]
        if actual.get("error"):
            errors["__structure__"] += 1
            examples["__structure__"].append([structure_id, actual["error"]])
            continue
        for field in fields:
            name = ALIASES.get(field, field)
            if name in actual.get("errors", {}) or field in expected.get("errors", {}):
                errors[field] += 1
                continue
            if not values_agree(field, expected.get(field), actual.get(name), structure_id, cif_dir):
                disagreements[field] += 1
                examples[field].append([structure_id, expected.get(field), actual.get(name)])
    return {
        "n_structures": len(reference),
        "fields": fields,
        "n_comparisons": len(reference) * len(fields),
        "disagreements": dict(disagreements),
        "errors": dict(errors),
        "examples": {field: rows[:20] for field, rows in examples.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cif_dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=tuple(PROTOCOLS), default="native")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout_s", type=float, default=600.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    reference = load_reference(args.reference)
    candidates, fields, seconds = evaluate(reference, args.cif_dir, args.protocol, args.workers, args.timeout_s)
    report = compare(reference, candidates, fields, args.cif_dir) | {
        "protocol": args.protocol, "seconds": seconds, "workers": args.workers,
    }
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.report:
        args.report.write_text(text + "\n")


if __name__ == "__main__":
    main()
