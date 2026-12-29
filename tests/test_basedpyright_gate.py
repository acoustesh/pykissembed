"""Tests for how the lint gate runs BasedPyright and reports its findings."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pykissembed import cli
from pykissembed.baselines_engine import (
    BaselineEnvelope,
    load_envelope,
    read_int_map,
    save_envelope,
)
from pykissembed.checks import lint_typecheck
from pykissembed.checks.lint_typecheck import build_report, run_basedpyright
from pykissembed.config import PyqtestConfig

_BASELINE = Path(".basedpyright", "baseline.json")


@pytest.fixture
def baselined_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a project whose two untyped functions are in the BasedPyright baseline.

    Returns
    -------
    Path
        The project root, which is also the working directory.
    """
    # The gate finds the tool on PATH, which `python -m pytest` does not extend.
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    monkeypatch.chdir(tmp_path)
    # Without a Ruff section of its own, the project would get the rules in the
    # developer's personal Ruff config.
    _ = (tmp_path / "pyproject.toml").write_text(
        '[tool.ruff]\n\n[tool.basedpyright]\ninclude = ["pkg"]\ntypeCheckingMode = "all"\n', encoding="utf-8"
    )
    (tmp_path / "pkg").mkdir()
    _ = (tmp_path / "pkg" / "old.py").write_text(
        "def first(x):\n    return x\n\n\ndef second(y):\n    return y\n", encoding="utf-8"
    )
    command = [sys.executable, "-m", "basedpyright", "--writebaseline"]
    _ = subprocess.run(command, check=False, capture_output=True)
    assert (tmp_path / _BASELINE).is_file()
    return tmp_path


def test_baselined_findings_pass_and_new_ones_are_returned(baselined_project: Path) -> None:
    """Only a finding that is missing from the baseline reaches the gate."""
    package = baselined_project / "pkg"
    assert run_basedpyright([package]) == []

    _ = (package / "new.py").write_text("VALUE = missing\n", encoding="utf-8")
    rules = [diagnostic["rule"] for diagnostic in run_basedpyright([package])]
    assert "reportUndefinedVariable" in rules
    assert {diagnostic["file"] for diagnostic in run_basedpyright([package])} == {
        str(package.resolve() / "new.py")
    }


def test_gate_never_rewrites_the_baseline(
    baselined_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside CI, BasedPyright would drop fixed findings from the file by itself."""
    # Unsetting CI is not enough: GITHUB_ACTIONS also makes "lock" the default.
    monkeypatch.setenv("CI", "false")
    baseline = baselined_project / _BASELINE
    before = baseline.read_bytes()
    _ = (baselined_project / "pkg" / "old.py").write_text(
        "def first(x):\n    return x\n", encoding="utf-8"
    )

    assert run_basedpyright([baselined_project / "pkg"]) == []
    assert baseline.read_bytes() == before


def test_report_counts_basedpyright_findings_per_file(tmp_path: Path) -> None:
    """Both tools' findings are grouped under the file they belong to."""
    source = tmp_path / "module.py"
    report = build_report(
        [{"filename": str(source), "code": "F401", "location": {"row": 1, "column": 2}}],
        [
            {
                "file": str(source),
                "rule": "reportAny",
                "severity": "error",
                "range": {"start": {"line": 3, "character": 4}},
            }
        ],
        root=tmp_path.resolve(),
    )

    findings = report["files"]["module.py"]
    assert [finding["code"] for finding in findings["ruff"]] == ["F401"]
    assert [(f["code"], f["line"], f["col"]) for f in findings["basedpyright"]] == [
        ("reportAny", 3, 4)
    ]
    assert report["summary"]["basedpyright_errors"] == 1
    assert report["summary"]["total"] == 2


def test_type_review_reruns_only_files_with_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``type-review`` starts BasedPyright once per flagged file."""
    report = tmp_path / "report.json"
    _ = report.write_text(
        json.dumps(
            {
                "files": {
                    "flagged.py": {"ruff": [], "basedpyright": [{"code": "reportAny"}]},
                    "ruff_only.py": {"ruff": [{"code": "F401"}], "basedpyright": []},
                }
            }
        ),
        encoding="utf-8",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr("pykissembed.cli.subprocess.call", calls.append)

    result = CliRunner().invoke(cli.app, ["type-review", "--json", str(report)])

    assert result.exit_code == 0, result.output
    assert [[Path(tool).name, *arguments] for tool, *arguments in calls] == [
        ["basedpyright", "--baselinemode=lock", "flagged.py"]
    ]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ([], "must contain a JSON object whose 'files' is an object"),
        ({"files": []}, "must contain a JSON object whose 'files' is an object"),
        ({"files": {"a.py": None}}, "must map 'a.py' to an object"),
    ],
    ids=["not-an-object", "files-is-a-list", "file-without-findings"],
)
def test_type_review_rejects_a_malformed_report(
    tmp_path: Path, content: object, message: str
) -> None:
    """A report of another shape is an error, never "nothing to review"."""
    report = tmp_path / "report.json"
    _ = report.write_text(json.dumps(content), encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["type-review", "--json", str(report)])

    assert result.exit_code == 1
    assert isinstance(result.exception, TypeError)
    assert message in str(result.exception)


@pytest.mark.parametrize("included", [False, True])
def test_notebooks_are_checked_only_when_included(
    baselined_project: Path, monkeypatch: pytest.MonkeyPatch, *, included: bool
) -> None:
    """BasedPyright reads notebooks by itself, but the setting decides if they count."""
    monkeypatch.setattr(lint_typecheck, "include_notebooks", lambda: included)
    package = baselined_project / "pkg"
    notebook = r"""
    {
      "cells": [{
        "cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
        "source": ["VALUE = missing\n"]
      }],
      "metadata": {}, "nbformat": 4, "nbformat_minor": 5
    }
    """
    _ = (package / "explore.ipynb").write_text(notebook, encoding="utf-8")

    found = {Path(str(diagnostic["file"])).name for diagnostic in run_basedpyright([package])}
    assert found == ({"explore.ipynb"} if included else set[str]())


@pytest.fixture
def type_error_config(baselined_project: Path, monkeypatch: pytest.MonkeyPatch) -> PyqtestConfig:
    """Configure the gate for a module whose only finding is a type error.

    Returns
    -------
    PyqtestConfig
        Settings that the gate and the ``ratchet`` command both read.
    """
    _ = (baselined_project / "pkg" / "new.py").write_text(
        '"""Module."""\n\nVALUE: int = "text"\n', encoding="utf-8"
    )
    config = PyqtestConfig(paths=["pkg"], root=baselined_project.resolve())
    monkeypatch.setattr(lint_typecheck, "get_config", lambda: config)
    monkeypatch.setattr(cli, "get_config", lambda: config)
    return config


def _per_file_baseline(config: PyqtestConfig) -> dict[str, int]:
    """Read the gate's committed per-file limits.

    Returns
    -------
    dict[str, int]
        Allowed number of findings per file.
    """
    envelope = load_envelope(config.baseline_path / "lint_typecheck.json", kind="lint_typecheck")
    return read_int_map(envelope.data, "per_file")


def test_gate_fails_on_a_type_error_until_it_is_baselined(type_error_config: PyqtestConfig) -> None:
    """A finding only BasedPyright makes fails the gate, and counts once accepted."""
    paths = type_error_config.resolved_paths()
    with pytest.raises(pytest.fail.Exception, match=r"basedpyright errors: 1\n[\s\S]*new\.py: 1 "):
        lint_typecheck.test_no_lint_or_type_errors(paths, update_baselines=False)

    with pytest.raises(pytest.skip.Exception):
        lint_typecheck.test_no_lint_or_type_errors(paths, update_baselines=True)
    assert _per_file_baseline(type_error_config) == {"pkg/new.py": 1}
    lint_typecheck.test_no_lint_or_type_errors(paths, update_baselines=False)


def test_ratchet_keeps_room_for_current_type_errors(type_error_config: PyqtestConfig) -> None:
    """``ratchet`` lowers a limit to the current count, type errors included."""
    save_envelope(
        type_error_config.baseline_path / "lint_typecheck.json",
        BaselineEnvelope(kind="lint_typecheck", data={"per_file": {"pkg/new.py": 5}}),
    )

    result = CliRunner().invoke(cli.app, ["ratchet"])

    assert result.exit_code == 0, result.output
    assert _per_file_baseline(type_error_config) == {"pkg/new.py": 1}
