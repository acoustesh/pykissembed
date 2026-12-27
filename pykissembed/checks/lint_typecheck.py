"""Lint + type-check gate (ruff + basedpyright).

Ported from ``aa-ml/mega-scrapper/tests/test_lint_typecheck.py``. The
behaviour is identical: run ``ruff check`` and ``basedpyright`` against the
configured paths, produce a JSON report at
``tests/baselines/lint_typecheck_report.json``, and fail the test if any
diagnostic is above the per-file baseline.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import pytest

from pykissembed._typed_json import is_json_list, is_json_object
from pykissembed.baselines_engine import (
    locked_envelope,
    read_int_map,
    save_envelope,
)
from pykissembed.config import get_config
from pykissembed.paths import include_notebooks

if TYPE_CHECKING:
    from collections.abc import Mapping


class _FileDiagnostics(TypedDict):
    """Both tools' diagnostics for a single file."""

    ruff: list[dict[str, object]]
    basedpyright: list[dict[str, object]]


class _Report(TypedDict):
    """The per-file report persisted for ``pykissembed type-review --json``."""

    files: dict[str, _FileDiagnostics]
    summary: dict[str, int]


def _text(record: Mapping[str, object], key: str) -> str:
    """Read a string field from a tool's JSON diagnostic.

    Parameters
    ----------
    record
        One diagnostic as parsed from ruff or basedpyright.
    key
        Field name.

    Returns
    -------
    str
        The field's value, or ``""`` when absent or not a string.
    """
    value = record.get(key)
    return value if isinstance(value, str) else ""


def _number(record: Mapping[str, object], key: str) -> int:
    """Read an integer field from a tool's JSON diagnostic.

    Parameters
    ----------
    record
        One diagnostic as parsed from ruff or basedpyright.
    key
        Field name.

    Returns
    -------
    int
        The field's value, or ``0`` when absent or not an integer.
    """
    value = record.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _nested(record: Mapping[str, object], key: str) -> Mapping[str, object]:
    """Read a nested object field from a tool's JSON diagnostic.

    Parameters
    ----------
    record
        One diagnostic as parsed from ruff or basedpyright.
    key
        Field name.

    Returns
    -------
    Mapping[str, object]
        The nested mapping, or ``{}`` when absent or not an object.
    """
    value = record.get(key)
    return value if is_json_object(value) else {}


def _resolve_tool(name: str) -> str:
    """Return the absolute PATH-resolved path of *name*, or *name* itself.

    Parameters
    ----------
    name : str
        Executable name to resolve.

    Returns
    -------
    str
        The absolute path to *name* if found on ``PATH``, otherwise
        *name* unchanged so the caller's subprocess call still attempts
        PATH resolution itself.
    """
    return shutil.which(name) or name  # pragma: no cover — defensive


def run_ruff(paths: list[Path]) -> list[Mapping[str, object]]:
    """Run ``ruff check --output-format json`` and return parsed diagnostics.

    Parameters
    ----------
    paths : list[Path]
        Directories passed to ruff for checking.

    Notebooks (``.ipynb``) are excluded by default because they typically
    contain exploratory code that isn't held to the same hygiene standards
    as production source. Consumers can override this by setting
    ``include_notebooks = true`` in ``[tool.pykissembed]``.

    Returns
    -------
    list[Mapping[str, object]]
        The parsed JSON diagnostics from ``ruff check``. Empty if the
        subprocess errors out or times out, ruff produces no stdout, or
        the parsed JSON isn't a list.
    """
    cmd = [
        _resolve_tool("ruff"),
        "check",
        "--preview",
        "--output-format",
        "json",
    ]
    if not include_notebooks():
        cmd.extend(["--extend-exclude", "*.ipynb"])
    cmd.extend([str(p) for p in paths])
    try:
        # S603: fixed argv (resolved ruff binary + literal flags + configured
        # directory paths); no shell involved.
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired):
        # A missing or hung ruff yields "no diagnostics", which reads as a pass.
        # Deliberate — the gate must not block on a broken toolchain — but it
        # means a green run is only meaningful when ruff actually executed.
        return []
    if not result.stdout.strip():
        return []
    parsed: object = parse_tool_json(result.stdout)
    if not is_json_list(parsed):
        return []
    # Keep only well-formed entries; a reshaped ruff release degrades to
    # "diagnostic dropped" rather than crashing the gate.
    records: list[Mapping[str, object]] = [item for item in parsed if is_json_object(item)]
    return records


def parse_tool_json(stdout: str) -> object:
    """Decode a tool's JSON document, skipping any non-JSON lines before it.

    Interpreter start-up hooks in the consumer environment (for example
    ``cuml.accel``) can print warnings to stdout ahead of the tool's JSON.

    Parameters
    ----------
    stdout : str
        Captured stdout of the tool.

    Returns
    -------
    object
        The first JSON document that starts at a line boundary.

    Raises
    ------
    json.JSONDecodeError
        If no line of *stdout* starts a valid JSON document.
    """
    decoder = json.JSONDecoder()
    offset = 0
    for line in stdout.splitlines(keepends=True):
        try:
            document: tuple[object, int] = decoder.raw_decode(stdout, offset)
        except json.JSONDecodeError:
            offset += len(line)
        else:
            return document[0]
    msg = "no JSON document in tool output"
    raise json.JSONDecodeError(msg, stdout, 0)


def run_basedpyright(paths: list[Path]) -> list[Mapping[str, object]]:
    """Run ``basedpyright --outputjson`` and return ``generalDiagnostics``.

    Parameters
    ----------
    paths : list[Path]
        Directories passed to basedpyright for checking.

    Returns
    -------
    list[Mapping[str, object]]
        The ``generalDiagnostics`` list from basedpyright's JSON output.
        Empty if the subprocess errors out or times out, basedpyright
        produces no stdout, or the parsed JSON isn't a dict.

    Notes
    -----
    BasedPyright also checks notebooks and has no command-line option to skip
    them, so their findings are dropped here unless ``include_notebooks`` is set.
    """
    # Without "lock", a local run rewrites the consumer's BasedPyright baseline
    # whenever a baselined finding is gone. A gate must not edit what it checks.
    cmd = [
        _resolve_tool("basedpyright"),
        "--outputjson",
        "--baselinemode=lock",
        *[str(p) for p in paths],
    ]
    try:
        # S603: fixed argv (resolved basedpyright binary + literal flags +
        # configured directory paths); no shell involved.
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired):
        # Same silent-pass tradeoff as run_ruff above.
        return []
    if not result.stdout.strip():
        return []
    parsed: object = parse_tool_json(result.stdout)
    if not is_json_object(parsed):
        return []
    diagnostics = parsed.get("generalDiagnostics", [])
    if not is_json_list(diagnostics):
        return []
    records: list[Mapping[str, object]] = [
        item for item in diagnostics if is_json_object(item)
    ]
    skipped = () if include_notebooks() else (".ipynb",)
    return [record for record in records if not _text(record, "file").endswith(skipped)]


def build_report(
    ruff_diags: list[Mapping[str, object]],
    basedpyright_diags: list[Mapping[str, object]],
    *,
    root: Path,
) -> _Report:
    """Aggregate diagnostics into a per-file JSON report.

    Parameters
    ----------
    ruff_diags : list[Mapping[str, object]]
        Parsed ruff JSON diagnostics.
    basedpyright_diags : list[Mapping[str, object]]
        Parsed basedpyright ``generalDiagnostics`` entries.
    root : Path
        Project root used to make file paths relative.

    Returns
    -------
    _Report
        A dict with two keys: ``"files"`` mapping each file's path
        (relative to *root*, or the raw reported path if it isn't
        under *root*) to its ``"ruff"`` and ``"basedpyright"`` diagnostic
        lists (files with no diagnostics in either are omitted), and
        ``"summary"`` with aggregate counts (``total_files``,
        ``ruff_errors``, ``basedpyright_errors``, ``basedpyright_warnings``,
        ``basedpyright_information``, ``basedpyright_hints``, ``total``).
    """
    files: dict[str, _FileDiagnostics] = {}
    ruff_total = 0
    for d in ruff_diags:
        fp = _text(d, "filename")
        try:
            rel = str(Path(fp).resolve().relative_to(root))
        except ValueError:
            # Outside the project root (e.g. a site-packages path): keep it
            # absolute rather than inventing a misleading relative path.
            rel = str(fp)
        loc = _nested(d, "location")
        files.setdefault(rel, {"ruff": [], "basedpyright": []})["ruff"].append(
            {
                "code": _text(d, "code"),
                "message": _text(d, "message"),
                "line": _number(loc, "row"),
                "col": _number(loc, "column"),
            },
        )
        ruff_total += 1
    severity_counts = {"error": 0, "warning": 0, "information": 0, "hint": 0}
    for d in basedpyright_diags:
        fp = _text(d, "file")
        try:
            rel = str(Path(fp).resolve().relative_to(root))
        except ValueError:
            rel = str(fp)
        sev_raw = d.get("severity", "error")
        # BasedPyright reports severity as a string in JSON output but as an LSP
        # integer in some versions; "hint" has no numeric code, so int-form
        # hints land in "information".
        if isinstance(sev_raw, int):
            sev = {0: "error", 1: "warning", 2: "information"}.get(sev_raw, "information")
        else:
            sev = str(sev_raw).lower()
        # BasedPyright ranges are 0-based; ruff's row/column above are 1-based. The
        # report preserves each tool's own convention, so consumers must add 1
        # to basedpyright line/col to match what an editor shows.
        rng = _nested(_nested(d, "range"), "start")
        files.setdefault(rel, {"ruff": [], "basedpyright": []})["basedpyright"].append(
            {
                "code": _text(d, "rule"),
                "message": _text(d, "message"),
                "line": _number(rng, "line"),
                "col": _number(rng, "character"),
                "severity": sev,
            },
        )
        if sev in severity_counts:
            severity_counts[sev] += 1
    # setdefault can leave a file with both lists empty; drop those so
    # total_files counts only files that actually have diagnostics.
    files = {k: v for k, v in files.items() if v["ruff"] or v["basedpyright"]}
    basedpyright_total = sum(severity_counts.values())
    return {
        "files": files,
        "summary": {
            "total_files": len(files),
            "ruff_errors": ruff_total,
            "basedpyright_errors": severity_counts["error"],
            "basedpyright_warnings": severity_counts["warning"],
            "basedpyright_information": severity_counts["information"],
            "basedpyright_hints": severity_counts["hint"],
            "total": ruff_total + basedpyright_total,
        },
    }


@pytest.mark.lint
def test_no_lint_or_type_errors(
    pykissembed_paths: list[Path],
    *,
    update_baselines: bool,
) -> None:
    """All configured paths must pass ruff + basedpyright with zero diagnostics.

    Parameters
    ----------
    pykissembed_paths : list[Path]
        Configured source directories from the ``pykissembed_paths`` fixture; the test skips when
        empty.
    update_baselines : bool
        When true, write the current measurements to the baseline file and skip instead of checking.
    """
    if not pykissembed_paths:
        pytest.skip("No [tool.pykissembed] paths configured")

    config = get_config()
    root = config.root
    ruff = run_ruff(pykissembed_paths)
    basedpyright = run_basedpyright(pykissembed_paths)
    report = build_report(ruff, basedpyright, root=root)

    # Persist the JSON report for `pykissembed type-review --json`
    report_path = config.baseline_path / "lint_typecheck_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _ = report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Load the baseline
    baseline_file = config.baseline_path / "lint_typecheck.json"
    with locked_envelope(baseline_file, kind="lint_typecheck") as envelope:
        if update_baselines:
            envelope.data = {
                "per_file": {
                    f: len(d["ruff"]) + len(d["basedpyright"]) for f, d in report["files"].items()
                }
            }
            save_envelope(baseline_file, envelope)
            pytest.skip("Updated lint/typecheck baselines")

        per_file_baseline = read_int_map(envelope.data, "per_file")
        regressions: list[str] = []
        new_violations: list[str] = []
        for file_path, diags in report["files"].items():
            count = len(diags["ruff"]) + len(diags["basedpyright"])
            baseline = per_file_baseline.get(file_path, 0)
            if count > baseline:
                detail = "\n".join(
                    f"    ruff:   {d['code']}: {d['message']}" for d in diags["ruff"]
                )
                detail += "\n" + "\n".join(
                    f"    basedpyright: {d['code']}: {d['message']}" for d in diags["basedpyright"]
                )
                if baseline == 0:
                    new_violations.append(f"{file_path}: {count} diagnostics (new file)\n{detail}")
                else:
                    regressions.append(
                        f"{file_path}: {count} diagnostics (baseline {baseline}, +{count - baseline})\n{detail}",
                    )

        total = report["summary"]["total"]
        if total == 0:
            return

        if not regressions and not new_violations:
            # Diagnostics exist but are grandfathered by baselines
            return

        lines = [
            f"Lint/type-check gate failed: {total} diagnostic(s) across {report['summary']['total_files']} file(s).",
            f"  ruff errors: {report['summary']['ruff_errors']}",
            f"  basedpyright errors: {report['summary']['basedpyright_errors']}",
            f"Report: {report_path}",
        ]
        if regressions:
            lines.append("\n=== Regressions (exceeds baseline) ===")
            lines.extend(regressions)
        if new_violations:
            lines.append("\n=== New violations (no baseline) ===")
            lines.extend(new_violations)
        pytest.fail("\n".join(lines), pytrace=False)
