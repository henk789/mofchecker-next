"""``mofchecker-compat``: the mofchecker 0.9.6 command line, evaluated in parallel.

Same arguments, defaults (``--primitive``) and JSON-list output as ``mofchecker``.
A structure that fails is printed as ``{"name", "path", "error"}`` and makes the
exit status 1 instead of aborting the remaining files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mofchecker_next.batch import iter_check_expanded
from mofchecker_next.descriptors import REFERENCE_096
from mofchecker_next.engine import available_cpus
from mofchecker_next.inputs import expand_inputs

RESULT_METADATA = {"index", "id", "source"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mofchecker-compat",
        description="Check provided structures and print list of JSON objects with descriptors.",
    )
    parser.add_argument("--primitive", action=argparse.BooleanOptionalAction, default=True,
                        help="Perform the analysis on the primitive structure  [default: primitive]")
    parser.add_argument("-d", "--descriptors", action="append", choices=REFERENCE_096,
                        help="Select descriptors to be computed.")
    parser.add_argument("-j", "--workers", type=int, default=available_cpus())
    parser.add_argument("--timeout", type=float, default=None, help="hard per-structure timeout in seconds")
    parser.add_argument("cif_files", nargs="*", type=Path,
                        help="CIF files (also extended XYZ, POSCAR, folders, list files)")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    missing = [path for path in args.cif_files if not path.exists()]
    if missing:
        raise SystemExit(f"Error: Invalid value for 'CIF_FILES...': File '{missing[0]}' does not exist.")
    try:
        inputs = expand_inputs(args.cif_files)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from None
    descriptors = args.descriptors or list(REFERENCE_096)
    failures = _print_json_list(_ordered_results(inputs, args, descriptors), len(inputs), descriptors)
    sys.exit(1 if failures else 0)


def _ordered_results(inputs, args, descriptors):
    """Results in input order, released as soon as every earlier input has finished."""
    pending: dict[int, dict] = {}
    next_index = 0
    for result in iter_check_expanded(
        inputs, n_workers=args.workers, descriptors=descriptors, mode="0.9.6",
        timeout_s=args.timeout, primitive=args.primitive,
    ):
        pending[result["index"]] = result
        while next_index in pending:
            yield pending.pop(next_index)
            next_index += 1


def _print_json_list(results, total: int, descriptors) -> int:
    failures = 0
    print("[")
    for position, result in enumerate(results):
        record, failed = _record(result, descriptors)
        failures += failed
        text = json.dumps(record, indent=2)
        print(text + ("," if position != total - 1 else ""), flush=True)
    print("]")
    return failures


def _record(result: dict, descriptors) -> tuple[dict, bool]:
    errors = dict(result.get("errors", {}))
    if result.get("error"):
        errors["__structure__"] = result["error"]
    if errors:
        return {"name": _name(result.get("id")), "path": result.get("source"), "error": errors}, True
    return {name: result[name] for name in descriptors}, False


def _name(input_id: str | None) -> str | None:
    """MOFChecker's ``name`` (file stem), keeping an XYZ frame suffix."""
    if input_id is None:
        return None
    base, _, frame = input_id.partition("@")
    return Path(base).stem + (f"@{frame}" if frame else "")


if __name__ == "__main__":
    main()
