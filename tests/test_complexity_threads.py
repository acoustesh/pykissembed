"""complexipy keeps working when it is called from short-lived worker threads."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from pykissembed.similarity.complexity import load_complexity_maps

if TYPE_CHECKING:
    from pathlib import Path


def _scan_in_two_pools(directory: Path) -> None:
    """Scan *directory* from one worker thread, let it exit, then from another."""
    for _ in range(2):
        with ThreadPoolExecutor(max_workers=1) as pool:
            _ = pool.submit(load_complexity_maps, directory).result()


def test_complexipy_survives_its_first_worker_thread_exiting(tmp_path: Path) -> None:
    """A second worker thread can run complexipy after the first one exits.

    complexipy bundles mimalloc 3.3, which crashes a later thread with a
    segfault once the thread that loaded complexipy has exited
    (microsoft/mimalloc#1287). The similarity gate calls it from one short-lived
    thread pool per test. A spawned interpreter is used because this pytest
    process has already loaded complexipy.
    """
    _ = (tmp_path / "mod.py").write_text("def f(x):\n    return 1 if x else 2\n", encoding="utf-8")
    process = multiprocessing.get_context("spawn").Process(
        target=_scan_in_two_pools, args=(tmp_path,)
    )
    process.start()
    process.join(timeout=120)
    assert process.exitcode == 0, f"complexity scan exited with {process.exitcode}"
