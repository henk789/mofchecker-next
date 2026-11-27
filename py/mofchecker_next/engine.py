"""Fault-tolerant process pool for per-structure work.

Each worker holds at most one task, so a hung task can be killed without losing
others, and a crashed worker is replaced and its task retried once before the
crash is attributed to the input. Workers fork from a parent that has already
imported the heavy dependencies, so replacing one costs milliseconds.
"""

from __future__ import annotations

import importlib
import multiprocessing
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from typing import Any, Callable, Iterable, Iterator

PRELOADED_MODULES = [
    "mofchecker_next.batch",
    "pymatgen.core",
    "pymatgen.io.cif",
    "pymatgen.symmetry.analyzer",
    "pymatgen.analysis.graphs",
    "pymatgen.analysis.local_env",
    "structuregraph_helpers.create",
    "structuregraph_helpers.hash",
    "rustworkx",
]
WORKER_START_ATTEMPTS = 3
CRASH_RETRIES = 1


@dataclass(frozen=True)
class TaskFailure:
    kind: str
    message: str


@dataclass
class _Task:
    key: Any
    payload: Any
    crashes: int = 0


@dataclass
class _Worker:
    process: Any
    connection: Any
    task: _Task | None = None
    deadline: float = field(default=float("inf"))


def available_cpus() -> int:
    """CPUs this process may run on (the Slurm/cgroup allocation, not the whole node)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _worker_main(connection, task_function, threads_per_worker, memory_limit_gb) -> None:
    os.environ["MOFCHECKER_NEXT_THREADS"] = str(threads_per_worker)
    if memory_limit_gb:
        _limit_address_space(memory_limit_gb)
    while True:
        message = connection.recv()
        if message is None:
            return
        key, payload = message
        try:
            connection.send((key, True, task_function(payload)))
        except Exception as exc:  # noqa: BLE001 - every input failure becomes a result
            connection.send((key, False, f"{type(exc).__name__}: {exc}"[:300]))


def _limit_address_space(gigabytes: float) -> None:
    import resource

    limit = int(gigabytes * 1024**3)
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (limit if hard == resource.RLIM_INFINITY else min(limit, hard), hard))


def _start_method_context():
    """Fork on Linux from an already-warm parent: no ``__main__`` re-import, instant respawns.

    Workers always size their own EQeq thread pool (``MOFCHECKER_NEXT_THREADS``),
    so they never touch a thread pool inherited from the parent.
    """
    if sys.platform.startswith("linux"):
        for module in PRELOADED_MODULES:
            importlib.import_module(module)
        return multiprocessing.get_context("fork")
    if "forkserver" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(PRELOADED_MODULES)
        return context
    return multiprocessing.get_context("spawn")


class WorkerPool:
    """Run ``task_function(payload)`` for many ``(key, payload)`` items.

    Yields ``(key, result)`` in completion order, where ``result`` is the task's
    return value or a :class:`TaskFailure`.
    """

    def __init__(
        self,
        task_function: Callable[[Any], Any],
        *,
        n_workers: int,
        timeout_s: float | None = None,
        memory_limit_gb: float | None = None,
    ):
        self._task_function = task_function
        self._n_workers = max(1, n_workers)
        self._timeout_s = timeout_s
        self._memory_limit_gb = memory_limit_gb
        self._threads_per_worker = max(1, available_cpus() // self._n_workers)
        self._context = _start_method_context()
        self._workers: list[_Worker] = []

    def run(self, items: Iterable[tuple[Any, Any]]) -> Iterator[tuple[Any, Any]]:
        pending = deque(_Task(key, payload) for key, payload in items)
        try:
            yield from self._drain(pending)
        finally:
            self._shutdown()

    def _drain(self, pending: deque) -> Iterator[tuple[Any, Any]]:
        while pending or self._busy():
            self._assign(pending)
            ready = wait([worker.connection for worker in self._busy()], timeout=self._time_to_next_deadline())
            for worker in self._busy():
                if worker.connection in ready:
                    yield from self._collect(worker, pending)
            yield from self._expire_overdue()

    def _busy(self) -> list[_Worker]:
        return [worker for worker in self._workers if worker.task is not None]

    def _assign(self, pending: deque) -> None:
        idle = [worker for worker in self._workers if worker.task is None]
        while pending and (idle or len(self._workers) < self._n_workers):
            worker = idle.pop() if idle else self._spawn()
            task = pending.popleft()
            try:
                worker.connection.send((task.key, task.payload))
            except OSError:
                self._retire(worker)
                pending.appendleft(task)
                continue
            worker.task = task
            worker.deadline = time.monotonic() + self._timeout_s if self._timeout_s else float("inf")

    def _spawn(self) -> _Worker:
        last_error = None
        for _ in range(WORKER_START_ATTEMPTS):
            try:
                return self._start_worker()
            except OSError as exc:
                last_error = exc
                time.sleep(0.5)
        raise RuntimeError(f"could not start a worker process: {last_error}") from last_error

    def _start_worker(self) -> _Worker:
        parent_end, child_end = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(child_end, self._task_function, self._threads_per_worker, self._memory_limit_gb),
            daemon=True,
        )
        process.start()
        child_end.close()
        worker = _Worker(process, parent_end)
        self._workers.append(worker)
        return worker

    def _time_to_next_deadline(self) -> float | None:
        deadlines = [worker.deadline for worker in self._busy()]
        if not deadlines or min(deadlines) == float("inf"):
            return None
        return max(0.0, min(deadlines) - time.monotonic())

    def _collect(self, worker: _Worker, pending: deque) -> Iterator[tuple[Any, Any]]:
        task = worker.task
        try:
            key, succeeded, value = worker.connection.recv()
        except (EOFError, OSError):
            yield from self._handle_crash(worker, task, pending)
            return
        worker.task = None
        yield key, value if succeeded else TaskFailure("exception", value)

    def _handle_crash(self, worker: _Worker, task: _Task, pending: deque) -> Iterator[tuple[Any, Any]]:
        exit_code = self._retire(worker)
        task.crashes += 1
        if task.crashes <= CRASH_RETRIES:
            pending.appendleft(task)
            return
        yield task.key, TaskFailure("crash", f"WorkerCrash: worker exited with code {exit_code}")

    def _expire_overdue(self) -> Iterator[tuple[Any, Any]]:
        now = time.monotonic()
        for worker in self._busy():
            if worker.deadline <= now:
                task = worker.task
                self._retire(worker)
                yield task.key, TaskFailure("timeout", f"TimeoutError: exceeded {self._timeout_s:g} s")

    def _retire(self, worker: _Worker) -> int | None:
        worker.process.kill()
        worker.process.join(timeout=5)
        worker.connection.close()
        self._workers.remove(worker)
        return worker.process.exitcode

    def _shutdown(self) -> None:
        for worker in list(self._workers):
            try:
                worker.connection.send(None)
            except OSError:
                pass
        for worker in list(self._workers):
            worker.process.join(timeout=2)
            if worker.process.is_alive():
                worker.process.kill()
                worker.process.join(timeout=5)
            worker.connection.close()
        self._workers.clear()
