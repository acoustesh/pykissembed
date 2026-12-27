"""Focused tests for the installed no-suppressions consumer check."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest

from pykissembed.checks import no_suppressions
from pykissembed.config import PyqtestConfig

if TYPE_CHECKING:
    from pathlib import Path


def test_scan_finds_directives_and_typing_cast_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Comment directives and imported typing casts are all reported."""
    source = tmp_path / "module.py"
    text = (
        "import typing as t\n"
        "from typing import cast as narrow\n"
        "from typing_extensions import cast as extension_cast\n"
        "from typing import *\n"
        "\n"
        "first = object()  # type : ignore[assignment]\n"
        "second = object()  # NOQA: F841\n"
        "third = narrow(str, first)\n"
        "fourth = t.cast(str, second)\n"
        "fifth = extension_cast(str, third)\n"
        "sixth = cast(str, fourth)\n"
    )
    _ = source.write_text(text, encoding="utf-8")
    config = PyqtestConfig(paths=["."], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    with pytest.raises(pytest.fail.Exception) as exc_info:
        no_suppressions.test_no_suppressions_or_casts()

    message = str(exc_info.value)
    for expected in (
        "module.py:6:19: type-ignore",
        "module.py:7:20: noqa",
        "module.py:8:9: typing.cast",
        "module.py:9:10: typing.cast",
        "module.py:10:9: typing.cast",
        "module.py:11:9: typing.cast",
    ):
        assert expected in message


def test_scan_finds_checker_specific_ignore_directives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checker-specific ignore comments are reported as suppressions."""
    source = tmp_path / "module.py"
    text = (
        "FIRST = object()  # ruff: ignore[F841]\n"
        "SECOND = object()  # pyright: ignore[reportAssignmentType]\n"
        "THIRD = object()  # ty: ignore[invalid-assignment]\n"
        "# mypy: ignore-errors\n"
    )
    _ = source.write_text(text, encoding="utf-8")
    config = PyqtestConfig(paths=["."], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    with pytest.raises(pytest.fail.Exception) as exc_info:
        no_suppressions.test_no_suppressions_or_casts()

    message = str(exc_info.value)
    for expected in (
        "module.py:1:19: ruff-ignore",
        "module.py:2:20: pyright-ignore",
        "module.py:3:19: ty-ignore",
        "module.py:4:1: mypy-ignore-errors",
    ):
        assert expected in message


def test_scan_ignores_strings_docstrings_and_unrelated_casts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directive-like text and non-typing cast functions do not trigger findings."""
    source = tmp_path / "clean.py"
    text = (
        '"""Examples: # noqa, # type: ignore, # pyright: ignore, and cast(...)."""\n'
        "from project_helpers import cast as project_cast\n"
        "\n"
        "def cast(value: object) -> object:\n"
        '    """Return a project-specific converted value."""\n'
        "    return value\n"
        "\n"
        'TEXT = "# noqa, # type: ignore, # ruff: ignore, and # ty: ignore"\n'
        "FIRST = cast(TEXT)\n"
        "SECOND = project_cast(TEXT)\n"
    )
    _ = source.write_text(text, encoding="utf-8")
    config = PyqtestConfig(paths=["."], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    no_suppressions.test_no_suppressions_or_casts()


def test_project_scan_excludes_tests_environments_and_cache_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every configured infrastructure-directory exclusion is honored."""
    (tmp_path / "scripts").mkdir()
    _ = (tmp_path / "scripts" / "clean.py").write_text("VALUE = 1\n", encoding="utf-8")
    forbidden_source = "VALUE = object()  # type: ignore[assignment]\n"
    excluded_directories = {
        ".basedpyright",
        ".eggs",
        ".env",
        ".git",
        ".hg",
        ".mypy_cache",
        ".nox",
        ".pykissembed_cache",
        ".pyright",
        ".pytest_cache",
        ".ruff_cache",
        ".svn",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "env",
        "node_modules",
        "site-packages",
        "tests",
        "venv",
    }
    for directory in excluded_directories:
        ignored_dir = tmp_path / directory / "nested"
        ignored_dir.mkdir(parents=True)
        _ = (ignored_dir / "ignored.py").write_text(forbidden_source, encoding="utf-8")
    config = PyqtestConfig(paths=["scripts"], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    no_suppressions.test_no_suppressions_or_casts()


def test_consumer_gate_scans_scripts_outside_configured_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The strict gate covers the project root, not only configured source paths."""
    (tmp_path / "src").mkdir()
    _ = (tmp_path / "src" / "clean.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    _ = (tmp_path / "scripts" / "unsafe.py").write_text(
        "from typing import cast\nVALUE = cast(str, object())\n",
        encoding="utf-8",
    )
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    with pytest.raises(
        pytest.fail.Exception,
        match=r"scripts/unsafe\.py:2:9: typing\.cast",
    ):
        no_suppressions.test_no_suppressions_or_casts()


def test_clean_consumer_passes_suppression_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clean consumer root completes without a pytest failure."""
    (tmp_path / "package").mkdir()
    _ = (tmp_path / "package" / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    config = PyqtestConfig(paths=["package"], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)

    no_suppressions.test_no_suppressions_or_casts()


def _scan_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> list[str]:
    """Run the gate on one Python module.

    Returns
    -------
    list[str]
        ``line:column: kind`` of each reported violation, in report order.
    """
    _ = (tmp_path / "module.py").write_text(source, encoding="utf-8")
    config = PyqtestConfig(paths=["."], root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)
    message = ""
    try:
        no_suppressions.test_no_suppressions_or_casts()
    except pytest.fail.Exception as exc:
        message = str(exc)
    prefix = "  module.py:"
    reported = [
        ":".join(line.removeprefix(prefix).split(":")[:3])
        for line in message.splitlines()
        if line.startswith(prefix)
    ]
    # A scan that could not read the module fails without any location.
    assert bool(reported) == bool(message), message
    return reported


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from typing import Any\n", ["1:20: typing.Any"]),
        ("from typing import Any\nx: Any = 1\n", ["1:20: typing.Any", "2:4: typing.Any"]),
        ("from typing import Any as A\nx: A = 1\n", ["1:20: typing.Any", "2:4: typing.Any"]),
        ("from typing import *\nx: Any = 1\n", ["2:4: typing.Any"]),
        ("from typing_extensions import Any\n", ["1:31: typing.Any"]),
        ("import typing_extensions as te\nx: te.Any = 1\n", ["2:4: typing.Any"]),
        (
            "try:\n    from typing import Any\nexcept ImportError:\n    Any = object\n",
            ["2:24: typing.Any"],
        ),
        ("import typing\nx: typing.Any = 1\n", ["2:4: typing.Any"]),
        ("import typing as t\nx: list[t.Any] = []\n", ["2:9: typing.Any"]),
        ("import typing as t\nclass Loose(t.Any): ...\n", ["2:13: typing.Any"]),
        ("import typing as t\nLoose = t.Any\n", ["2:9: typing.Any"]),
        ("def f():\n    x: t.Any = 1\n    import typing as t\n", ["2:8: typing.Any"]),
        ('import typing as t\nx: "t.Any" = 1\n', ["2:4: typing.Any"]),
        ('import typing as t\nx: list["dict[str, t.Any]"] = []\n', ["2:9: typing.Any"]),
        ('import typing as t\nx: """\n  t.Any\n""" = 1\n', ["2:4: typing.Any"]),
        ('import typing as t\nx: t.Annotated["t.Any", 1] = 1\n', ["2:16: typing.Any"]),
        ('from typing import TypeAlias\nX: TypeAlias = "any"\n', ["2:16: builtins.any"]),
        (
            "from typing import Any as any\nx: any = any\n",
            ["1:20: typing.Any", "2:4: typing.Any", "2:10: typing.Any"],
        ),
    ],
)
def test_typing_any_is_reported_under_every_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, expected: list[str]
) -> None:
    """Imports, aliases, qualified names and quoted types are each reported once."""
    assert _scan_python(tmp_path, monkeypatch, source) == expected


@pytest.mark.parametrize(
    ("source", "column"),
    [
        ("x: any = 1", 4),
        ('x: "any" = 1', 4),
        ("def f(x: any): ...", 10),
        ("def f(*args: any): ...", 14),
        ("def f(**kwargs: any): ...", 17),
        ("def f() -> any: ...", 12),
        ("async def f() -> any: ...", 18),
        ("x: any | None = None", 4),
        ("x: None | any = None", 11),
        ("x: dict[str, list[any]] = {}", 19),
        ("x: Callable[[any], int]", 14),
        ("x: tuple[*any]", 11),
        ("Json = dict[str, any]", 18),
        ("class Box(Generic[any]): ...", 19),
        ("type Json = any", 13),
        ("def f[T: any](x: T): ...", 10),
        ("import builtins; x: builtins.any = 1", 21),
        ("import builtins as b; x: b.any = 1", 26),
        ("from builtins import any as Loose; x: Loose = 1", 39),
    ],
)
def test_builtin_any_used_as_a_type_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, column: int
) -> None:
    """The built-in function is not a type, wherever a type is expected."""
    assert _scan_python(tmp_path, monkeypatch, f"{source}\n") == [f"1:{column}: builtins.any"]


@pytest.mark.skipif(sys.version_info < (3, 13), reason="type defaults need Python 3.13")
def test_builtin_any_as_a_type_default_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A type-parameter default is a type too."""
    reported = _scan_python(tmp_path, monkeypatch, "def f[T = any](x: T): ...\n")
    assert reported == ["1:11: builtins.any"]


def test_ordinary_any_and_lookalikes_are_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calls, function references, data strings and unrelated names all pass."""
    source = (
        '"""Any text about typing.Any and any."""\n'
        "import builtins\n"
        "import numpy as np\n"
        "import typing as t\n"
        "from typing import Annotated, Literal\n"
        "from typing import Literal as L\n"
        "import sqlalchemy as sa\n"
        "from sqlalchemy import Any\n"
        "# x: Any and y: any\n"
        "FOUND = any(FLAGS) or builtins.any(FLAGS) or np.any(FLAGS)\n"
        "CHECK = any if FOUND else all\n"
        "ROWS = list(map(any, FLAGS))\n"
        'VALUE = ROW["any"] or ROW["Any"] or ROW[any(FLAGS)]\n'
        'mode: Literal["any", "all"] = "any"\n'
        'other: L["any"] = "any"\n'
        'third: t.Literal["any"] = "any"\n'
        'note: Annotated[int, "any", any] = 1\n'
        "column: Any = 1\n"
        "qualified: sa.Any | sa.any = 1\n"
        'text: "not a type any" = 1\n'
        "def match(value: object, *, any: bool = False) -> bool:\n"
        "    return any\n"
    )
    assert _scan_python(tmp_path, monkeypatch, source) == []


def _scan_typescript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    *,
    languages: tuple[str, ...] = ("typescript",),
) -> str:
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(text, encoding="utf-8")
    config = PyqtestConfig(paths=["."], languages=list(languages), root=tmp_path)
    monkeypatch.setattr(no_suppressions, "get_config", lambda: config)
    try:
        no_suppressions.test_no_suppressions_or_casts()
    except pytest.fail.Exception as exc:
        return str(exc)
    return ""


def test_typescript_directives_and_erasing_casts_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directive comments and type-erasing casts each fail with their location."""
    message = _scan_typescript(
        tmp_path,
        monkeypatch,
        {
            "src/app.tsx": (
                "// @ts-ignore\n"
                "const a = b as any;\n"
                "const c = d as unknown as Widget;\n"
                "const e = (f as unknown) as Widget;\n"
                "/* eslint-disable-next-line no-console */\n"
                "const g = <div>{/* biome-ignore lint: x */}</div>;\n"
                "// @ts-expect-error -- fine?\n"
            ),
            "src/legacy.ts": "// @ts-nocheck\nconst ñ = <any>value;\n",
        },
    )
    for expected in (
        "src/app.tsx:1:1: ts-ignore",
        "src/app.tsx:2:11: as-any",
        "src/app.tsx:3:11: as-unknown-as",
        "src/app.tsx:4:11: as-unknown-as",
        "src/app.tsx:5:1: eslint-disable",
        "src/app.tsx:6:17: biome-ignore",
        "src/app.tsx:7:1: ts-expect-error",
        "src/legacy.ts:1:1: ts-nocheck",
        "src/legacy.ts:2:11: angle-any",
    ):
        assert expected in message
    # `as unknown as` is one cast, reported once.
    assert message.count("src/app.tsx:3:") == 1


def test_typescript_lookalikes_and_tests_are_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Strings, annotations, a lone ``as unknown``, ``as const``, and tests pass."""
    message = _scan_typescript(
        tmp_path,
        monkeypatch,
        {
            "src/ok.ts": (
                'const s = "// @ts-ignore";\n'
                "const t = `/* eslint-disable */`;\n"
                "let loose: any = 1;\n"
                "const u = value as unknown;\n"
                "const v = [1, 2] as const;\n"
            ),
            "src/ok.test.ts": "// @ts-ignore\nconst a = b as any;\n",
            "src/__tests__/helper.ts": "const a = b as any;\n",
            "src/types.d.ts": "// @ts-ignore\ndeclare const x: any;\n",
            "node_modules/pkg/index.ts": "const a = b as any;\n",
        },
    )
    assert not message


def test_python_only_projects_ignore_typescript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``typescript`` in ``languages`` TypeScript files are not scanned."""
    message = _scan_typescript(
        tmp_path, monkeypatch, {"src/app.ts": "// @ts-ignore\n"}, languages=("python",)
    )
    assert not message
