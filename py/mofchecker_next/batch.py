"""Batch validation API.

Inputs may be pymatgen Structures, ASE Atoms, CIF paths, or a mix. Structures
are checked in parallel worker processes; a structure that fails, hangs past
``timeout_s`` or crashes its worker becomes an error record and never stops the
run.

>>> from mofchecker_next.batch import check_structures
>>> results = check_structures(paths, n_workers=16, timeout_s=120)
>>> bad = [r for r in results if r["has_atomic_overlaps"]]
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from mofchecker_next import descriptors as descriptor_sets
from mofchecker_next.chemistry import METALS as DEFAULT_METALS  # noqa: F401
from mofchecker_next.core import MOFChecker, normalize_structure  # noqa: F401
from mofchecker_next.engine import TaskFailure, WorkerPool, available_cpus
from mofchecker_next.inputs import XyzFrame, expand_inputs
from mofchecker_next.profiles import ADIT_PRESENCE_FLAGS, ADIT_PROBLEM_FLAGS, DEFAULT_MODE, MODES, resolve_profile  # noqa: F401
from mofchecker_next.results import (
    corrected_check_results,
    descriptor_names,
    failed_result,
    finalize_result,
    input_id,
    input_source,
    is_valid,  # noqa: F401 - re-exported
    result_metadata,
)
from mofchecker_next.summary import summarize_results  # noqa: F401

DEFAULT_DESCRIPTORS = descriptor_sets.MODERN_BATCH
NEXT_DEFAULT_DESCRIPTORS = descriptor_sets.NEXT_BATCH
LEGACY_DEFAULT_DESCRIPTORS = descriptor_sets.LEGACY_BATCH
ALL_DESCRIPTORS = descriptor_sets.MODERN_FULL
PROBLEM_FLAGS = ADIT_PROBLEM_FLAGS
PRESENCE_FLAGS = ADIT_PRESENCE_FLAGS

CHECKER_OPTIONS = ("metals", "method", "distance_scale", "clash_scale", "symprec", "angle_tolerance", "primitive")


def check_structure(obj, *, descriptors: Sequence[str] | None = None, mode: str = DEFAULT_MODE, **options) -> dict:
    """Evaluate one structure; each descriptor that fails is recorded under ``errors``.

    ``options`` are passed to :class:`MOFChecker` (``metals``, ``method``,
    ``distance_scale``, ``clash_scale``, ``symprec``, ``angle_tolerance``,
    ``primitive``). Files go through ``MOFChecker.from_file``.
    """
    _reject_unknown_options(options)
    profile = resolve_profile(mode)
    names = descriptor_names(profile, descriptors)
    try:
        checker = _build_checker(obj, mode, options)
    except Exception as exc:
        if not profile.corrected_input:
            raise
        return failed_result(obj, mode=mode, message=_describe(exc), kind="input", descriptors=descriptors, settings=options)
    result = result_metadata(profile, mode, obj, names, options)
    result["n_atoms"] = len(checker.structure)
    if profile.corrected_input:
        result["input_sanity"] = True
    _evaluate_descriptors(checker, names, result)
    if profile.corrected_input:
        result["check_results"] = corrected_check_results(result, checker, profile)
    return finalize_result(result, profile)


def _reject_unknown_options(options: dict) -> None:
    unknown = set(options) - set(CHECKER_OPTIONS)
    if unknown:
        raise TypeError(f"unknown checker options: {sorted(unknown)}")


def _build_checker(obj, mode: str, options: dict) -> MOFChecker:
    if isinstance(obj, (str, Path, XyzFrame)):
        return MOFChecker.from_file(obj, mode=mode, **options)
    return MOFChecker(obj, mode=mode, **options)


def _evaluate_descriptors(checker: MOFChecker, names: Sequence[str], result: dict) -> None:
    errors = {}
    for name in names:
        try:
            result[name] = getattr(checker, name)
        except Exception as exc:  # noqa: BLE001 - one failing descriptor must not hide the others
            errors[name] = _describe(exc)
    if errors:
        result["errors"] = errors


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def _check_indexed(item, *, descriptors, mode, options) -> dict:
    index, obj = item
    return _identified(index, obj, check_structure(obj, descriptors=descriptors, mode=mode, **options))


def _identified(index: int, obj, result: dict) -> dict:
    return {"index": index, "id": input_id(obj, index), "source": input_source(obj), **result}


def iter_check_structures(
    inputs: Iterable,
    *,
    n_workers: int | None = None,
    descriptors: Sequence[str] | None = None,
    mode: str = DEFAULT_MODE,
    on_error: str = "record",
    timeout_s: float | None = None,
    memory_limit_gb: float | None = None,
    **options,
) -> Iterator[dict]:
    """Yield one result per input as soon as it finishes (completion order).

    ``inputs`` is anything :func:`mofchecker_next.inputs.expand_inputs` accepts; each
    result's ``index`` refers to the expanded list.
    """
    return iter_check_expanded(
        expand_inputs(inputs), n_workers=n_workers, descriptors=descriptors, mode=mode, on_error=on_error,
        timeout_s=timeout_s, memory_limit_gb=memory_limit_gb, **options,
    )


def iter_check_expanded(
    inputs: Sequence,
    *,
    n_workers: int | None = None,
    descriptors: Sequence[str] | None = None,
    mode: str = DEFAULT_MODE,
    on_error: str = "record",
    timeout_s: float | None = None,
    memory_limit_gb: float | None = None,
    **options,
) -> Iterator[dict]:
    """``iter_check_structures`` for inputs already returned by ``expand_inputs``."""
    _reject_unknown_options(options)
    if on_error not in {"record", "raise"}:
        raise ValueError("on_error must be 'record' or 'raise'")
    items = list(enumerate(inputs))
    task = partial(_check_indexed, descriptors=descriptors, mode=mode, options=options)
    n_workers = n_workers or available_cpus()
    if n_workers == 1 and timeout_s is None and memory_limit_gb is None:
        outcomes = _run_inline(task, items)
    else:
        pool = WorkerPool(task, n_workers=n_workers, timeout_s=timeout_s, memory_limit_gb=memory_limit_gb)
        outcomes = pool.run((index, (index, obj)) for index, obj in items)
    objects = dict(items)
    for index, outcome in outcomes:
        if isinstance(outcome, TaskFailure):
            if on_error == "raise":
                raise RuntimeError(f"structure {index} failed: {outcome.message}")
            outcome = _identified(index, objects[index], failed_result(
                objects[index], mode=mode, message=outcome.message, kind=outcome.kind,
                descriptors=descriptors, settings=options,
            ))
        yield outcome


def _run_inline(task, items) -> Iterator[tuple[int, object]]:
    for index, obj in items:
        try:
            yield index, task((index, obj))
        except Exception as exc:  # noqa: BLE001 - mirrors the worker-pool contract
            yield index, TaskFailure("exception", _describe(exc))


def check_structures(
    inputs: Iterable,
    *,
    n_workers: int | None = None,
    descriptors: Sequence[str] | None = None,
    mode: str = DEFAULT_MODE,
    on_error: str = "record",
    timeout_s: float | None = None,
    memory_limit_gb: float | None = None,
    progress: bool = False,
    chunksize: int = 1,
    **options,
) -> list[dict]:
    """Validate many structures in parallel; results are ordered like ``inputs``.

    Args:
        inputs: one source or an iterable of sources: pymatgen Structures, ASE
            Atoms, CIF / extended-XYZ (every frame) / POSCAR files, folders
            (searched recursively), list files and glob patterns.
        n_workers: worker processes (default: all CPUs; ``1`` without a
            timeout runs in-process).
        descriptors: descriptor names (default: the profile's batch set).
        mode: ``"0.9.6"`` (default), ``"2.0"`` or the provisional ``"next"``.
        on_error: ``"record"`` turns failures into ``error`` records,
            ``"raise"`` raises on the first failure.
        timeout_s: hard per-structure wall-clock limit; the worker is killed.
        memory_limit_gb: per-worker address-space limit.
        progress: show a tqdm bar if tqdm is installed.
        chunksize: accepted for compatibility; tasks are dispatched one at a time.
        **options: :class:`MOFChecker` options (``metals``, ``method``,
            ``distance_scale``, ``clash_scale``, ``symprec``,
            ``angle_tolerance``, ``primitive``).
    """
    inputs = expand_inputs(inputs)
    results = iter_check_expanded(
        inputs, n_workers=n_workers, descriptors=descriptors, mode=mode, on_error=on_error,
        timeout_s=timeout_s, memory_limit_gb=memory_limit_gb, **options,
    )
    return sorted(_with_progress(results, len(inputs), progress), key=lambda result: result["index"])


def check_cif_paths(paths: Iterable[str | Path], *, hard_timeout: bool = True, **kwargs) -> list[dict]:
    """``check_structures`` over CIF paths. Timeouts are always enforced by killing the worker;
    ``hard_timeout`` is accepted for compatibility."""
    return check_structures([Path(path) for path in paths], **kwargs)


def _with_progress(results: Iterator[dict], total: int, enabled: bool) -> Iterator[dict]:
    if not enabled:
        return results
    try:
        from tqdm import tqdm
    except ImportError:
        return results
    return tqdm(results, total=total)
