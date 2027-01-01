"""Path discovery for pykissembed.

Implements the layered discovery model from the design notes:

1. ``[tool.pykissembed]`` ``paths = [...]`` wins (explicit).
2. Otherwise, auto-detect from ``pyproject.toml`` ``[tool.setuptools]``
   or ``[project]`` packages.
3. Otherwise, scan for common conventions (src/, scripts/, lib/).
4. Fail loudly if the result is ambiguous.
"""

from __future__ import annotations

import warnings
from pathlib import PurePath
from typing import TYPE_CHECKING

from pykissembed.config import get_config

if TYPE_CHECKING:
    from pathlib import Path

_PY_SUFFIXES = frozenset({".py"})
_COMMON_DIRS = ("src", "scripts", "lib")

# Directories that should never be scanned for Python source files.
# These are either virtual environments, build artifacts, or dependency
# caches that contain third-party code (which may include non-UTF-8 files).
_IGNORED_DIRS = frozenset(
    {
        ".basedpyright",
        ".venv",
        "venv",
        ".env",
        "env",
        "__pycache__",
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".tox",
        ".eggs",
        ".mypy_cache",
        ".pyright",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
        ".pykissembed_cache",
        "site-packages",
    }
)


# Directory names holding a consumer's test suite. The docstring and comment
# audits and maintainability index skip them: test code documents gates, not an API.
# `__tests__` is the Jest/Vitest convention for colocated TypeScript tests.
TEST_DIRS = ("tests", "test", "__tests__")
# TypeScript tests also live beside their module as `x.test.ts` / `x.spec.tsx`.
_TS_TEST_MARKERS = (".test.", ".spec.")


def is_test_path(path: Path, base: Path) -> bool:
    """Return True if *path* is a test file below *base*.

    Parameters
    ----------
    path : Path
        File path to check.
    base : Path
        Scan root containing *path*; only directories below it are checked.

    Returns
    -------
    bool
        ``True`` if any directory between *base* and *path* is named in
        :data:`TEST_DIRS`, or a non-Python file is named like
        ``module.test.ts`` / ``module.spec.tsx``.
    """
    if path.suffix != ".py" and any(marker in path.name for marker in _TS_TEST_MARKERS):
        return True
    return any(part in TEST_DIRS for part in path.relative_to(base).parts[:-1])


def iter_source_files(base_dir: Path, suffixes: frozenset[str], *, recursive: bool = True) -> list[Path]:
    """Return every source file under *base_dir* with one of *suffixes*.

    Ignored and hidden directories (``_IGNORED_DIRS``, e.g. ``.venv/``,
    ``node_modules/``) are pruned before they are entered, not filtered
    afterwards. Files whose names start with ``__`` and TypeScript
    declaration files (``.d.ts``, the analogue of ``.pyi``) are skipped.

    Parameters
    ----------
    base_dir : Path
        Root directory to scan recursively.
    suffixes : frozenset[str]
        File suffixes to keep, e.g. :attr:`PyqtestConfig.source_suffixes`.
    recursive : bool
        When ``False`` only files directly inside *base_dir* are returned.

    Returns
    -------
    list[Path]
        Matching files, sorted for determinism.
    """
    found: list[Path] = []
    for directory, dirnames, filenames in base_dir.walk():
        # Pruning in place stops walk() descending at all: rglob would list
        # every file in node_modules before it could be filtered out.
        dirnames[:] = [d for d in dirnames if recursive and d not in _IGNORED_DIRS and not d.startswith(".")]
        found.extend(
            directory / name
            for name in filenames
            # Dunder files (__init__.py, __main__.py, ...) are typically
            # re-export/entry-point boilerplate, not code meant to carry
            # docstring/complexity/similarity scoring.
            if not name.startswith("__") and not name.endswith(".d.ts") and PurePath(name).suffix in suffixes
        )
    # sorted(): directory listing order isn't stable across machines, and
    # baselines keyed by file path must not reorder between runs.
    return sorted(found)


def iter_py_files(base_dir: Path) -> list[Path]:
    """Return every ``.py`` file under *base_dir*; see :func:`iter_source_files`.

    Parameters
    ----------
    base_dir : Path
        Root directory to scan recursively.

    Returns
    -------
    list[Path]
        Python files, sorted.
    """
    return iter_source_files(base_dir, _PY_SUFFIXES)


def resolve_paths() -> list[Path]:
    """Return the list of source directories to scan.

    Returns
    -------
    list[Path]
        Absolute paths to existing directories, filtered to those that
        actually exist on disk.
    """
    config = get_config()
    resolved: list[Path] = []
    for raw in config.paths:
        p = (config.root / raw).resolve()
        if p.is_dir():
            resolved.append(p)
    if not resolved:
        # Layer 2: fallback to common conventions
        for d in _COMMON_DIRS:
            candidate = (config.root / d).resolve()
            if candidate.is_dir():
                resolved.append(candidate)
    return resolved


def root() -> Path:
    """Return the project root (parent of ``pyproject.toml``).

    Returns
    -------
    Path
        ``get_config().root``.
    """
    return get_config().root


def include_notebooks() -> bool:
    """Return True if the consumer opted into scanning ``.ipynb`` files.

    Reads ``[tool.pykissembed] include_notebooks`` from ``pyproject.toml``.
    Defaults to ``False``.

    Returns
    -------
    bool
        ``get_config().include_notebooks``.
    """
    return bool(get_config().include_notebooks)


def warn_non_utf8(file_path: Path, exc: Exception) -> None:
    """Emit a UserWarning when a file cannot be read as UTF-8.

    Non-UTF-8 files are suspicious in Python projects — they may be
    malicious (e.g. obfuscated payloads using exotic encodings like
    Big5) or simply misplaced binary data. The file is skipped, but
    the consumer is warned so they can investigate.

    Parameters
    ----------
    file_path : Path
        The file that failed to decode.
    exc : Exception
        The exception that was raised (``UnicodeDecodeError`` or
        ``OSError``).
    """
    warnings.warn(
        (
            f"pykissembed: skipping {file_path} — not valid UTF-8 "
            f"({type(exc).__name__}: {exc}). "
            "Non-UTF-8 Python files may be malicious; investigate if unexpected."
        ),
        UserWarning,
        stacklevel=2,
    )
