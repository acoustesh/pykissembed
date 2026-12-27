"""Tests for the TSDoc and TypeScript lint/type-check gates and their toolchain."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pykissembed import node_tools
from pykissembed._typed_json import is_json_object, load_json
from pykissembed.checks import typescript
from pykissembed.config import PyqtestConfig
from pykissembed.node_tools import Diagnostic, ToolchainError, _position


class TestParseTscOutput:
    """tsc's plain-text output becomes project-relative diagnostics."""

    @staticmethod
    def test_located_global_and_continuation_lines(tmp_path: Path) -> None:
        """Elaboration lines fold into their error; file-less errors blame tsconfig."""
        output = (
            "src/(group)/page.tsx(3,5): error TS2322: Type 'string' is not assignable to type 'number'.\n"
            "  Type 'a' is not assignable to type 'b'.\n"
            "error TS5083: Cannot read file 'base.json'.\n"
        )
        diagnostics = node_tools.parse_tsc_output(
            output, cwd=tmp_path, root=tmp_path, tsconfig=tmp_path / "tsconfig.json"
        )
        assert diagnostics == [
            Diagnostic(
                "src/(group)/page.tsx",
                3,
                5,
                "TS2322",
                "Type 'string' is not assignable to type 'number'. Type 'a' is not assignable to type 'b'.",
            ),
            Diagnostic("tsconfig.json", 0, 0, "TS5083", "Cannot read file 'base.json'."),
        ]


class TestTypescriptProject:
    """Typed checks need a tsconfig and installed dependencies."""

    @staticmethod
    def test_nearest_tsconfig_with_node_modules(tmp_path: Path) -> None:
        """The tsconfig above a source dir is used once node_modules exists."""
        (tmp_path / "src").mkdir()
        _ = (tmp_path / "tsconfig.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ToolchainError, match="npm ci"):
            _ = node_tools.typescript_project(tmp_path / "src", tmp_path)
        (tmp_path / "node_modules").mkdir()
        assert (
            node_tools.typescript_project(tmp_path / "src", tmp_path) == tmp_path / "tsconfig.json"
        )

    @staticmethod
    def test_missing_tsconfig_names_the_search(tmp_path: Path) -> None:
        """Without a tsconfig the error says where it looked."""
        (tmp_path / "src").mkdir()
        with pytest.raises(ToolchainError, match=r"No tsconfig\.json"):
            _ = node_tools.typescript_project(tmp_path / "src", tmp_path)


class TestRunEslint:
    """ESLint failures are loud, never an empty result."""

    @staticmethod
    def test_missing_node_fails_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
        """No ``node`` on PATH is an actionable error."""

        def which(_name: str) -> None:
            return None

        monkeypatch.setattr(shutil, "which", which)
        with pytest.raises(ToolchainError, match=r"Node\.js"):
            _ = node_tools.run_eslint("tsdoc", [Path("a.ts")], root=Path(), rules={})

    @staticmethod
    def test_unparsable_output_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A crash that prints no findings must not read as zero findings."""
        crashed = subprocess.CompletedProcess(args=[], returncode=2, stdout="", stderr="Oops")

        def which(name: str) -> str:
            return name

        def run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return crashed

        monkeypatch.setattr(node_tools, "toolchain_dir", lambda: tmp_path)
        monkeypatch.setattr(shutil, "which", which)
        monkeypatch.setattr(subprocess, "run", run)
        with pytest.raises(ToolchainError, match="Oops"):
            _ = node_tools.run_eslint("lint", [Path("a.ts")], root=tmp_path, rules={})

    @staticmethod
    def test_finding_without_a_position_is_an_error() -> None:
        """A line number must be one; ``null`` is not read as line 0."""
        assert _position(3) == 3
        with pytest.raises(TypeError, match="None as a line or column number"):
            _ = _position(None)


def _project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    findings: list[Diagnostic],
    *,
    languages: tuple[str, ...] = ("typescript",),
) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "a.ts").write_text("export function f() {}\n", encoding="utf-8")
    config = PyqtestConfig(paths=["src"], languages=list(languages), root=tmp_path)

    def run_eslint(*_args: object, **_kwargs: object) -> list[Diagnostic]:
        return list(findings)

    monkeypatch.setattr(typescript, "get_config", lambda: config)
    monkeypatch.setattr(typescript, "run_eslint", run_eslint)
    return src


def _baseline(tmp_path: Path) -> Path:
    return tmp_path / "tests" / "baselines" / "tsdoc_format.json"


def _write_limits(tmp_path: Path, data: dict[str, dict[str, int]]) -> None:
    path = _baseline(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"schema_version": "1.0", "kind": "tsdoc_format", "data": data}
    _ = path.write_text(json.dumps(envelope), encoding="utf-8")


_FINDING = Diagnostic("src/a.ts", 1, 1, "jsdoc/require-jsdoc", "Missing JSDoc comment.")


class TestTolerance:
    """Per-file ratchet with hand-set tolerances, ``--max-warnings 0`` by default."""

    @staticmethod
    def test_empty_baseline_fails_on_any_finding(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no baseline a single finding fails, like ``--max-warnings 0``."""
        src = _project(tmp_path, monkeypatch, [_FINDING])
        with pytest.raises(pytest.fail.Exception, match=r"TSDoc format: 1 violation"):
            typescript.test_tsdoc_format([src], update_baselines=False)
        report = load_json(
            (tmp_path / "tests" / "baselines" / "tsdoc_format_report.json").read_text()
        )
        assert report == {"src/a.ts": [str(_FINDING)]}

    @staticmethod
    def test_update_records_counts_and_keeps_tolerance(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--update-baselines`` rewrites ``per_file`` and never touches ``tolerance``."""
        src = _project(tmp_path, monkeypatch, [_FINDING, _FINDING])
        _write_limits(tmp_path, {"tolerance": {"src/b.ts": 7}})
        with pytest.raises(pytest.skip.Exception):
            typescript.test_tsdoc_format([src], update_baselines=True)
        envelope = load_json(_baseline(tmp_path).read_text())
        assert is_json_object(envelope)
        assert envelope["data"] == {"per_file": {"src/a.ts": 2}, "tolerance": {"src/b.ts": 7}}

    @staticmethod
    @pytest.mark.parametrize(
        ("limits", "passes"),
        [
            ({"per_file": {"src/a.ts": 1}, "tolerance": {"src/a.ts": 3}}, True),
            ({"per_file": {"src/a.ts": 5}, "tolerance": {"src/a.ts": 1}}, False),
            ({"per_file": {"src/a.ts": 2}}, True),
        ],
        ids=["tolerance-raises", "tolerance-lowers", "baseline-only"],
    )
    def test_tolerance_overrides_baseline(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        limits: dict[str, dict[str, int]],
        *,
        passes: bool,
    ) -> None:
        """A file's tolerance replaces its recorded count, in either direction."""
        src = _project(tmp_path, monkeypatch, [_FINDING, _FINDING])
        _write_limits(tmp_path, limits)
        if passes:
            typescript.test_tsdoc_format([src], update_baselines=False)
        else:
            with pytest.raises(pytest.fail.Exception, match=r"baseline 1, \+1"):
                typescript.test_tsdoc_format([src], update_baselines=False)

    @staticmethod
    def test_python_only_projects_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The gates are inert until ``typescript`` is configured."""
        src = _project(tmp_path, monkeypatch, [_FINDING], languages=("python",))
        with pytest.raises(pytest.skip.Exception, match="languages"):
            typescript.test_tsdoc_format([src], update_baselines=False)


_needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


@pytest.mark.slow
@_needs_node
class TestShippedToolchain:
    """End to end with the real pinned ESLint and tsc (installs them once)."""

    @staticmethod
    def test_tsdoc_preset_reports_missing_and_malformed_docs(tmp_path: Path) -> None:
        """An undocumented export and a non-TSDoc ``@param`` are both findings."""
        source = tmp_path / "a.ts"
        _ = source.write_text(
            (
                "export function bare(x: number) { return x; }\n\n"
                "/**\n * Doubles.\n * @param x the value\n * @returns twice x\n */\n"
                "export function twice(x: number) { return 2 * x; }\n"
            ),
            encoding="utf-8",
        )
        found = node_tools.run_eslint("tsdoc", [source], root=tmp_path, rules={})
        assert {(item.line, item.code) for item in found} >= {
            (1, "jsdoc/require-jsdoc"),
            (5, "tsdoc/syntax"),
        }

    @staticmethod
    def test_tsc_reports_type_errors(tmp_path: Path) -> None:
        """A type mismatch comes back as a located TS diagnostic."""
        _ = (tmp_path / "tsconfig.json").write_text(
            '{"compilerOptions": {"strict": true, "noEmit": true}}', encoding="utf-8"
        )
        _ = (tmp_path / "a.ts").write_text(
            'const n: number = "x";\nexport { n };\n', encoding="utf-8"
        )
        found = node_tools.run_tsc(tmp_path / "tsconfig.json", root=tmp_path)
        assert [(item.file, item.line, item.code) for item in found] == [("a.ts", 1, "TS2322")]
