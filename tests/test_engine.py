import os
import signal
import time
from pathlib import Path

import pytest

from mofchecker_next.engine import TaskFailure, WorkerPool


def _behave(payload):
    kind, value = payload
    if kind == "sleep":
        time.sleep(value)
    elif kind == "exit":
        os._exit(value)
    elif kind == "segfault":
        os.kill(os.getpid(), signal.SIGSEGV)
    elif kind == "raise":
        raise ValueError(value)
    elif kind == "crash_once":
        marker = Path(value)
        if not marker.exists():
            marker.write_text("crashed")
            os._exit(3)
    return payload


def _run(payloads, **options):
    pool = WorkerPool(_behave, **options)
    return dict(pool.run(enumerate(payloads)))


def test_results_cover_every_task():
    results = _run([("ok", index) for index in range(50)], n_workers=4)
    assert results == {index: ("ok", index) for index in range(50)}


def test_hung_task_times_out_without_blocking_others():
    payloads = [("sleep", 60)] + [("ok", index) for index in range(2000)]
    started = time.monotonic()
    results = _run(payloads, n_workers=1, timeout_s=1.0)
    assert time.monotonic() - started < 30
    assert results[0] == TaskFailure("timeout", "TimeoutError: exceeded 1 s")
    assert sum(not isinstance(result, TaskFailure) for result in results.values()) == 2000


def test_crashing_task_is_isolated_and_reported():
    results = _run([("exit", 7), ("segfault", None), ("ok", 1)], n_workers=2)
    assert results[0].kind == "crash" and "code 7" in results[0].message
    assert results[1].kind == "crash"
    assert results[2] == ("ok", 1)


def test_transient_crash_is_retried(tmp_path):
    marker = tmp_path / "marker"
    results = _run([("crash_once", str(marker))], n_workers=1)
    assert results[0] == ("crash_once", str(marker))


def test_exceptions_become_failures():
    results = _run([("raise", "bad input")], n_workers=1)
    assert results[0] == TaskFailure("exception", "ValueError: bad input")


def test_stopping_early_shuts_workers_down():
    pool = WorkerPool(_behave, n_workers=2)
    iterator = pool.run(enumerate([("ok", index) for index in range(10)]))
    next(iterator)
    iterator.close()
    assert pool._workers == []


@pytest.mark.parametrize("n_workers", [1, 3])
def test_more_workers_than_tasks(n_workers):
    assert _run([("ok", 0)], n_workers=n_workers) == {0: ("ok", 0)}
