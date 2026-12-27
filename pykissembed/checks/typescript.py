"""TSDoc format, lint, and type-check gates for TypeScript and JavaScript.

The TypeScript counterparts of ``docstring_format`` (ruff D) and
``lint_typecheck`` (ruff + basedpyright), run by the ESLint and tsc toolchain that
pykissembed ships (see :mod:`pykissembed.node_tools`). Both ratchet findings
per file like their Python twins, with ESLint's ``--max-warnings 0``
semantics: a warning counts as much as an error.

Each baseline holds two maps. ``per_file`` is rewritten by
``--update-baselines``; ``tolerance`` is edited by hand, never rewritten, and
overrides ``per_file`` for its files, in either direction.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from pykissembed.baselines_engine import locked_envelope, read_int_map, save_envelope
from pykissembed.checks.docstring_format import (
    classify_violations,
    failure_message,
    group_violations_by_file,
)
from pykissembed.config import LANGUAGE_SUFFIXES, get_config
from pykissembed.node_tools import (
    Diagnostic,
    ToolchainError,
    run_eslint,
    run_tsc,
    typescript_project,
)
from pykissembed.paths import is_test_path, iter_source_files

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pykissembed.config import PyqtestConfig

_TS_SUFFIXES = LANGUAGE_SUFFIXES["typescript"]
_TITLES = {"tsdoc_format": "TSDoc format", "ts_lint_typecheck": "TypeScript lint/type-check"}


def _typescript_files(paths: list[Path], *, include_tests: bool) -> dict[Path, list[Path]]:
    """Group the TypeScript/JavaScript files of each configured path.

    Parameters
    ----------
    paths : list[Path]
        Configured source directories.
    include_tests : bool
        Whether ``__tests__`` dirs and ``*.test.*``/``*.spec.*`` files count.

    Returns
    -------
    dict[Path, list[Path]]
        Each path that holds at least one such file, mapped to its files.
        Skips the calling test when ``typescript`` is not in
        ``[tool.pykissembed] languages``.
    """
    if "typescript" not in get_config().languages:
        pytest.skip("typescript is not in [tool.pykissembed] languages")
    # Kept per path: the lint gate looks up the tsconfig that governs each one.
    grouped: dict[Path, list[Path]] = {}
    for base in paths:
        files = [
            path
            for path in iter_source_files(base, _TS_SUFFIXES)
            if include_tests or not is_test_path(path, base)
        ]
        if files:
            grouped[base] = files
    return grouped


def _unique(grouped: dict[Path, list[Path]]) -> list[Path]:
    """Flatten grouped files, keeping one copy of each.

    Parameters
    ----------
    grouped : dict[Path, list[Path]]
        Output of :func:`_typescript_files`.

    Returns
    -------
    list[Path]
        Each file once, even when configured paths overlap; a file linted
        twice would double its findings.
    """
    return list(dict.fromkeys(path for paths in grouped.values() for path in paths))


def _ratchet(name: str, findings: list[Diagnostic], *, update_baselines: bool, title: str) -> None:
    """Compare per-file finding counts with the baseline, or record them.

    Writes every finding to ``<baseline_dir>/<name>_report.json`` first, so a
    failure too long to read in full can be inspected there.

    Parameters
    ----------
    name : str
        Baseline name and envelope kind, e.g. ``"tsdoc_format"``.
    findings : list[Diagnostic]
        Everything the tools reported.
    update_baselines : bool
        Record current counts in ``per_file`` and skip instead of checking.
    title : str
        Gate name used in the failure message. The calling test fails when a
        file has more findings than its tolerance, else its baseline.
    """
    config = get_config()
    by_file = group_violations_by_file(findings)
    # Written before the comparison, so the full list exists when the gate fails.
    report = config.baseline_path / f"{name}_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    _ = report.write_text(
        json.dumps(
            {file: [str(item) for item in items] for file, items in sorted(by_file.items())},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    baseline_file = config.baseline_path / f"{name}.json"
    with locked_envelope(baseline_file, kind=name) as envelope:
        # Hand-set tolerances win over recorded counts, so a team can let one
        # file carry more findings, or hold one to fewer, than it has now.
        limits = read_int_map(envelope.data, "per_file") | read_int_map(envelope.data, "tolerance")
        current, regressions, new_files = classify_violations(by_file, limits)
        if update_baselines:
            envelope.data["per_file"] = current
            save_envelope(baseline_file, envelope)
            pytest.skip(f"Updated {name} baselines: {len(current)} files")
        if regressions or new_files:
            hint = f"Every finding is listed in {report}. Set a file's allowance under `tolerance` in {baseline_file}."
            pytest.fail(
                failure_message(by_file, regressions, new_files, title=title, hint=hint),
                pytrace=False,
            )


def _gate(
    name: str,
    paths: list[Path],
    collect: Callable[[dict[Path, list[Path]], PyqtestConfig], list[Diagnostic]],
    *,
    include_tests: bool,
    update_baselines: bool,
) -> None:
    """Collect one gate's findings and ratchet them against its baseline.

    Parameters
    ----------
    name : str
        Baseline name and envelope kind, e.g. ``"tsdoc_format"``.
    paths : list[Path]
        Configured source directories; the calling test skips when empty.
    collect : Callable[[dict[Path, list[Path]], PyqtestConfig], list[Diagnostic]]
        Runs the tools over the grouped files and returns every finding.
    include_tests : bool
        Whether test files are checked too.
    update_baselines : bool
        Record current counts and skip instead of checking.
    """
    if not paths:
        pytest.skip("No [tool.pykissembed] paths configured")
    grouped = _typescript_files(paths, include_tests=include_tests)
    try:
        findings = collect(grouped, get_config())
    # A toolchain that cannot run must fail the gate, never read as zero findings.
    except ToolchainError as exc:
        pytest.fail(str(exc), pytrace=False)
    _ratchet(name, findings, update_baselines=update_baselines, title=_TITLES[name])


def _tsdoc_findings(grouped: dict[Path, list[Path]], config: PyqtestConfig) -> list[Diagnostic]:
    """Run the shipped ``tsdoc`` ESLint preset.

    Parameters
    ----------
    grouped : dict[Path, list[Path]]
        Output of :func:`_typescript_files`.
    config : PyqtestConfig
        Project configuration: root and consumer rule overrides.

    Returns
    -------
    list[Diagnostic]
        TSDoc and JSDoc findings.
    """
    return run_eslint("tsdoc", _unique(grouped), root=config.root, rules=config.eslint_rules)


def _lint_findings(grouped: dict[Path, list[Path]], config: PyqtestConfig) -> list[Diagnostic]:
    """Type-check each TypeScript project, then run the shipped ``lint`` preset.

    Parameters
    ----------
    grouped : dict[Path, list[Path]]
        Output of :func:`_typescript_files`.
    config : PyqtestConfig
        Project configuration: root and consumer rule overrides.

    Returns
    -------
    list[Diagnostic]
        tsc errors followed by ESLint findings.
    """
    # sorted(set()): sibling paths under one tsconfig are checked once.
    projects = sorted({typescript_project(base, config.root) for base in grouped})
    findings = [finding for tsconfig in projects for finding in run_tsc(tsconfig, root=config.root)]
    findings.extend(
        run_eslint("lint", _unique(grouped), root=config.root, rules=config.eslint_rules)
    )
    return findings


@pytest.mark.docstring_format
def test_tsdoc_format(pykissembed_paths: list[Path], *, update_baselines: bool) -> None:
    """Fail if a file has more TSDoc/JSDoc findings than its baseline.

    Uses ``eslint-plugin-tsdoc`` (TSDoc syntax) and ``eslint-plugin-jsdoc``'s
    ``recommended-tsdoc`` rules, requiring docs on exported functions and
    classes. Test files are exempt, as ruff's D rules exempt Python tests.

    Parameters
    ----------
    pykissembed_paths : list[Path]
        Configured source directories; the test skips when empty.
    update_baselines : bool
        When true, record current counts and skip instead of checking.
    """
    _gate(
        "tsdoc_format",
        pykissembed_paths,
        _tsdoc_findings,
        include_tests=False,
        update_baselines=update_baselines,
    )


@pytest.mark.lint
def test_ts_lint_and_types(pykissembed_paths: list[Path], *, update_baselines: bool) -> None:
    """Fail if a file has more ESLint or tsc findings than its baseline.

    ESLint runs typescript-eslint's strict type-checked and stylistic rules
    plus ``@stylistic`` formatting; ``tsc --noEmit`` type-checks each
    project. Inline ``eslint-disable`` comments are not honoured: the
    suppression gate bans them, and this gate cannot be talked out of a
    finding either. Test files are type-checked and linted too.

    Parameters
    ----------
    pykissembed_paths : list[Path]
        Configured source directories; the test skips when empty.
    update_baselines : bool
        When true, record current counts and skip instead of checking.
    """
    _gate(
        "ts_lint_typecheck",
        pykissembed_paths,
        _lint_findings,
        include_tests=True,
        update_baselines=update_baselines,
    )
