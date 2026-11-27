"""Batch command line: ``mofchecker-next [options] files/folders/lists/globs``."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from mofchecker_next.batch import iter_check_expanded
from mofchecker_next.engine import available_cpus
from mofchecker_next.inputs import XyzFrame, expand_inputs, expand_list_file
from mofchecker_next.profiles import DEFAULT_MODE, MODES, resolve_profile
from mofchecker_next.results import input_source
from mofchecker_next.summary import summarize_results

DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MEMORY_LIMIT_GB = 8.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check MOF structures in parallel with fault-tolerant workers. Accepts CIF, extended XYZ "
        "(every frame), POSCAR and other pymatgen-readable files, folders (searched recursively), list files "
        "(.txt/.lst/.list, one entry per line) and glob patterns.",
    )
    parser.add_argument("paths", nargs="*", help="structure files, folders, list files or glob patterns")
    parser.add_argument("--cif_dir", type=Path, help="folder to search (same as passing it as a path)")
    parser.add_argument("--input_list", type=Path, help="text file with one file, folder or glob per line")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE, help="evaluation profile (default: 0.9.6)")
    parser.add_argument("-d", "--descriptors", action="append", help="descriptor to compute (repeatable)")
    parser.add_argument("--all_descriptors", action="store_true", help="every descriptor of the profile")
    parser.add_argument("--primitive", action=argparse.BooleanOptionalAction, default=None,
                        help="reduce to the primitive cell (default: as MOFChecker.from_cif)")
    parser.add_argument("--n_workers", type=int, default=available_cpus())
    parser.add_argument("--timeout_s", type=float, default=DEFAULT_TIMEOUT_S,
                        help="hard per-structure timeout; 0 disables")
    parser.add_argument("--memory_limit_gb", type=float, default=DEFAULT_MEMORY_LIMIT_GB,
                        help="per-worker address-space limit; 0 disables")
    parser.add_argument("--output_json", type=Path, help="aggregate summary JSON")
    parser.add_argument("--output_results_jsonl", type=Path, help="per-structure results, ordered by input")
    parser.add_argument("--resume", action="store_true", help="reuse finished results from --output_results_jsonl")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--chunksize", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--soft_timeout", action="store_true", help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        inputs = collect_inputs(args.paths, args.cif_dir, args.input_list)[: args.limit]
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None
    if not inputs:
        raise SystemExit("error: no structure files found")
    results = run(inputs, args)
    summary = summarize_results(results)
    summary["input_manifest"] = input_manifest(inputs)
    text = json.dumps(summary, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        _write_atomically(args.output_json, text + "\n")


def collect_inputs(paths, cif_dir: Path | None, input_list: Path | None) -> list:
    """Expand folders, files, list files and globs into evaluable inputs, in order."""
    inputs = expand_inputs(([cif_dir] if cif_dir else []) + list(paths))
    if input_list:
        inputs.extend(expand_list_file(input_list))
    return inputs


def selected_descriptors(args) -> list[str] | None:
    if args.descriptors:
        return args.descriptors
    if args.all_descriptors:
        return list(resolve_profile(args.mode).full_descriptors)
    return None


def run(inputs: list, args) -> list[dict]:
    """Evaluate ``inputs``, streaming each result to the JSONL file as it finishes."""
    finished = _load_finished(args.output_results_jsonl, inputs) if args.resume else {}
    todo = [(index, path) for index, path in enumerate(inputs) if index not in finished]
    results = dict(finished)
    with _ResultLog(args.output_results_jsonl, append=args.resume) as log:
        for result in _progress(_evaluate(todo, args), len(todo), not args.no_progress):
            results[result["index"]] = result
            log.append(result)
    ordered = [results[index] for index in range(len(inputs))]
    if args.output_results_jsonl:
        _write_atomically(args.output_results_jsonl, "".join(json.dumps(r, sort_keys=True) + "\n" for r in ordered))
    return ordered


def _evaluate(todo: list[tuple[int, object]], args):
    options = {} if args.primitive is None else {"primitive": args.primitive}
    position_to_index = [index for index, _ in todo]
    for result in iter_check_expanded(
        [path for _, path in todo],
        n_workers=args.n_workers,
        descriptors=selected_descriptors(args),
        mode=args.mode,
        timeout_s=args.timeout_s or None,
        memory_limit_gb=args.memory_limit_gb or None,
        **options,
    ):
        yield {**result, "index": position_to_index[result["index"]]}


def _load_finished(results_path: Path | None, inputs: list) -> dict[int, dict]:
    if results_path is None or not results_path.exists():
        return {}
    index_of = {input_source(item): index for index, item in enumerate(inputs)}
    finished = {}
    for line in results_path.read_text().splitlines():
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            continue
        index = index_of.get(result.get("source"))
        if index is not None:
            finished[index] = {**result, "index": index}
    return finished


class _ResultLog:
    """Append-only JSONL of finished results so an interrupted run can resume."""

    def __init__(self, path: Path | None, *, append: bool):
        self._path = path
        self._mode = "a" if append else "w"
        self._handle = None

    def __enter__(self):
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open(self._mode)
        return self

    def append(self, result: dict) -> None:
        if self._handle is not None:
            self._handle.write(json.dumps(result, sort_keys=True) + "\n")
            self._handle.flush()

    def __exit__(self, *exc_info):
        if self._handle is not None:
            self._handle.close()


def _progress(results, total: int, enabled: bool):
    if not enabled:
        return results
    try:
        from tqdm import tqdm
    except ImportError:
        return results
    return tqdm(results, total=total)


def input_manifest(inputs: list) -> dict:
    digest = hashlib.sha256()
    for item in inputs:
        digest.update(str(input_source(item)).encode() + b"\0")
        digest.update(_input_digest(item))
    return {"n_inputs": len(inputs), "ordered_paths_and_bytes_sha256": digest.hexdigest()}


def _input_digest(item) -> bytes:
    try:
        if isinstance(item, XyzFrame):
            return hashlib.sha256(item.read_text().encode()).digest()
        return hashlib.sha256(Path(item).read_bytes()).digest()
    except (OSError, TypeError, UnicodeDecodeError):
        return b"unreadable"


def _write_atomically(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


if __name__ == "__main__":
    main()
