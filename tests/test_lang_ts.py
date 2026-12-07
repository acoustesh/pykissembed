"""Tests for TypeScript/JavaScript unit extraction and the complexity gates on it."""

from __future__ import annotations

from dataclasses import replace
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

from pykissembed import lang_ts
from pykissembed.checks import code_complexity
from pykissembed.config import PyqtestConfig, reset_config_cache
from pykissembed.similarity.ast_helpers import extract_function_infos_from_file
from pykissembed.similarity.complexity import load_all_complexity_maps
from pykissembed.similarity.exclusions import is_excluded_pair
from pykissembed.similarity.types import FunctionInfo

if TYPE_CHECKING:
    from pathlib import Path


def _units(source: str, suffix: str = ".tsx") -> dict[str, lang_ts.Unit]:
    return {unit.name: unit for unit in lang_ts.analyse(dedent(source), suffix).units}


class TestNaming:
    """Units carry dotted names taken from declarations and bindings."""

    @staticmethod
    def test_bound_functions_take_their_binding_name() -> None:
        """Declarators, wrapped hooks, object members, and class members are named."""
        units = _units(
            """
            export const Panel = memo(function PanelInner() { return null; });
            const onSave = useCallback(async () => { save(); }, []);
            export const api = { list: () => fetch("/x"), "quoted-key": function () {} };
            export class Store {
              handler = () => 1;
              constructor() {}
              get(key: string) { return key; }
            }
            export default () => 1;
            const outer = () => { const inner = (x: number) => x; return inner; };
            """
        )
        assert set(units) == {
            "Panel",
            "onSave",
            "api.list",
            "api.quoted-key",
            "Store",
            "Store.handler",
            "Store.constructor",
            "Store.get",
            "default",
            "outer",
            "outer.inner",
        }
        assert units["Store"].kind == "class"

    @staticmethod
    def test_overload_signatures_and_anonymous_callbacks_are_not_units() -> None:
        """Bodiless signatures and inline callbacks are not measured on their own."""
        units = _units(
            """
            export function parse(a: string): number;
            export function parse(a: number): number;
            export function parse(a: unknown): number { return [1].map((x) => x)[0]; }
            declare function ambient(): void;
            """,
            ".ts",
        )
        assert list(units) == ["parse"]


class TestJsdoc:
    """The ``/** */`` block before a unit is its docstring."""

    @staticmethod
    def test_attached_through_export_and_line_comments() -> None:
        """JSDoc above ``export``, a declarator, or a ``//`` note still attaches."""
        units = _units(
            """
            /** Adds. */
            export function add(a: number, b: number) { return a + b; }

            /** Doubles. */
            // eslint-friendly note
            export const double = (x: number) => x * 2;

            /* plain block, not JSDoc */
            function bare() {}
            """
        )
        assert units["add"].jsdoc == "/** Adds. */"
        assert units["double"].jsdoc == "/** Doubles. */"
        assert not units["bare"].jsdoc


class TestComplexity:
    """CC follows McCabe, COG follows the SonarSource whitepaper."""

    @staticmethod
    def test_sonar_whitepaper_examples() -> None:
        """Nested loops with a labelled jump score 7; a switch scores 1."""
        units = _units(
            """
            function sumOfPrimes(max: number): number {
              let total = 0;
              OUT: for (let i = 1; i <= max; ++i) {
                for (let j = 2; j < i; ++j) {
                  if (i % j == 0) {
                    continue OUT;
                  }
                }
                total += i;
              }
              return total;
            }
            function getWords(n: number): string {
              switch (n) {
                case 1: return "one";
                case 2: return "a couple";
                default: return "lots";
              }
            }
            """,
            ".ts",
        )
        assert (units["sumOfPrimes"].cc, units["sumOfPrimes"].cog) == (4, 7)
        assert (units["getWords"].cc, units["getWords"].cog) == (3, 1)

    @staticmethod
    def test_else_if_chains_and_logical_runs() -> None:
        """``else if`` is paid by its ``else``; each change of operator is a new run."""
        units = _units(
            """
            function f(a, b, c, d) {
              if (a && b || c) { x(); } else if (d) { y(); } else { z(); }
              a ??= b;
            }
            """,
            ".js",
        )
        # CC: if, &&, ||, else-if, ??= → 5 decisions. COG: if 1, two runs 2, two elses 2.
        assert (units["f"].cc, units["f"].cog) == (6, 5)

    @staticmethod
    def test_nested_named_units_are_measured_separately() -> None:
        """A named inner helper's branches do not inflate its parent."""
        units = _units(
            """
            const outer = () => {
              const inner = (x: number) => (x ? 1 : 2);
              return [1].map((y) => (y ? inner(y) : 0));
            };
            """
        )
        # outer keeps only its anonymous callback's ternary (nested one level).
        assert (units["outer"].cc, units["outer"].cog) == (2, 2)
        assert (units["outer.inner"].cc, units["outer.inner"].cog) == (2, 1)


class TestText:
    """Line numbers, loc, and token text are robust to source quirks."""

    @staticmethod
    def test_loc_skips_comments_and_blank_lines() -> None:
        """Only lines holding code tokens count toward ``loc``."""
        units = _units(
            """
            function f() {
              // a note

              /* block */
              return 1;
            }
            """,
            ".ts",
        )
        assert units["f"].loc == 3

    @staticmethod
    def test_non_ascii_and_line_separators_keep_positions() -> None:
        """Multi-byte text and U+2028 inside strings do not shift line numbers."""
        units = _units(
            'const s = "año\u2028más";\n/** Señal. */\nfunction g() { return "ñ"; }\n',
            ".ts",
        )
        assert units["g"].start_line == 3
        assert units["g"].jsdoc == "/** Señal. */"

    @staticmethod
    def test_ast_text_ignores_comments_and_layout() -> None:
        """Reformatting or commenting a unit leaves its token text unchanged."""
        compact = _units("function f(a) { return a + 1; }", ".ts")["f"]
        spaced = _units("function f(a) {\n  // why\n  return a +\n    1;\n}", ".ts")["f"]
        assert compact.ast_text == spaced.ast_text
        assert spaced.comments == ("// why",)

    @staticmethod
    @pytest.mark.parametrize(
        ("source", "suffix"),
        [("const y = <T>x;", ".ts"), ("const el = <div>{a}</div>;", ".js")],
        ids=["type-assertion-in-ts", "jsx-in-js"],
    )
    def test_grammar_follows_suffix(source: str, suffix: str) -> None:
        """``.ts`` reads ``<T>x`` as a cast; ``.js`` may hold JSX."""
        assert lang_ts.analyse(source, suffix).error_line is None

    @staticmethod
    def test_unparsable_file_warns_with_its_line(tmp_path: Path) -> None:
        """Damaged regions are reported, and the rest of the file is still measured."""
        path = tmp_path / "broken.ts"
        _ = path.write_text("function ok() { return 1; }\nconst = ;\n", encoding="utf-8")
        with pytest.warns(UserWarning, match=r"broken\.ts:2"):
            units = lang_ts.file_units(path)
        assert [unit.name for unit in units] == ["ok"]


def _typescript_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "module.ts").write_text(dedent(source), encoding="utf-8")
    config = PyqtestConfig(paths=["src"], languages=["typescript"], root=tmp_path)
    monkeypatch.setattr(code_complexity, "get_config", lambda: config)
    return src


class TestComplexityGates:
    """The existing complexity gates measure TypeScript when it is enabled."""

    @staticmethod
    def test_branchy_function_fails_cyclomatic_gate(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A TypeScript function over the CC threshold fails with its location."""
        branches = "\n".join(f"  if (x === {n}) return {n};" for n in range(16))
        src = _typescript_project(
            tmp_path,
            monkeypatch,
            f"/** Pick. */\nexport function pick(x: number) {{\n{branches}\n}}\n",
        )
        with pytest.raises(pytest.fail.Exception, match=r"src/module\.ts:2 - pick\(\) CC=17"):
            code_complexity.TestCyclomaticComplexity.test_cyclomatic_complexity(
                [src], update_baselines=False
            )

    @staticmethod
    def test_missing_jsdoc_counts_toward_docstring_coverage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An undocumented TypeScript function is a missing docstring."""
        src = _typescript_project(tmp_path, monkeypatch, "export function bare() {}\n")
        with pytest.raises(pytest.fail.Exception, match=r"function bare \(module\.ts:1\)"):
            code_complexity.TestDocstringCoverage.test_docstring_coverage(
                [src], update_baselines=False
            )

    @staticmethod
    def test_typescript_only_tree_passes_maintainability_index(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MI is Python-only; radon must never score a TypeScript file 0.0."""
        src = _typescript_project(tmp_path, monkeypatch, "export function f() { return 1; }\n")
        code_complexity.TestMaintainabilityIndex.test_maintainability_index(
            [src], update_baselines=False
        )

    @staticmethod
    def test_python_only_config_ignores_typescript(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without ``typescript`` in ``languages`` nothing changes for consumers."""
        src = _typescript_project(tmp_path, monkeypatch, "export function bare() {}\n")
        config = PyqtestConfig(paths=["src"], root=tmp_path)
        monkeypatch.setattr(code_complexity, "get_config", lambda: config)
        code_complexity.TestDocstringCoverage.test_docstring_coverage([src], update_baselines=False)


class TestSimilarityExtraction:
    """TypeScript units feed the similarity pipeline like Python functions."""

    @staticmethod
    def _info(tmp_path: Path, source: str, name: str = "f") -> FunctionInfo:
        path = tmp_path / "module.ts"
        _ = path.write_text(dedent(source), encoding="utf-8")
        return next(fn for fn in extract_function_infos_from_file(path) if fn.name == name)

    def test_hash_ignores_comments_and_layout_but_not_identifiers(self, tmp_path: Path) -> None:
        """``hash`` keys the AST embedding cache; only real code edits change it."""
        base = self._info(tmp_path, "/** Adds one. */\nfunction f(a: number) { return a + 1; }\n")
        relaid = self._info(
            tmp_path,
            "/** Adds one. */\nfunction f(a: number) {\n  // why\n  return a +\n    1;\n}\n",
        )
        renamed = self._info(
            tmp_path, "/** Adds one. */\nfunction f(b: number) { return b + 1; }\n"
        )
        redoc = self._info(
            tmp_path, "/** Increments. */\nfunction f(a: number) { return a + 1; }\n"
        )
        assert base.hash == relaid.hash != renamed.hash
        assert base.text_hash != redoc.text_hash
        assert base.docstring == "Adds one."

    def test_constructors_are_skipped(self, tmp_path: Path) -> None:
        """Like ``__init__``, a constructor is never a similarity candidate."""
        path = tmp_path / "store.ts"
        _ = path.write_text(
            "class S {\n  constructor() { this.a = 1; }\n  get() { return 1; }\n}\n"
        )
        assert {fn.name for fn in extract_function_infos_from_file(path)} == {"S", "S.get"}

    @staticmethod
    def test_cross_language_pairs_are_excluded() -> None:
        """A Python/TypeScript pair cannot be consolidated, so it never flags."""
        python = FunctionInfo("f", "src/a.py", 1, 3, 3, "h1", "def f(): ...")
        typescript = FunctionInfo("f", "web/a.ts", 1, 3, 3, "h2", "function f() {}")
        assert is_excluded_pair(python, typescript, [], [])
        assert not is_excluded_pair(typescript, typescript, [], [])

    @staticmethod
    def test_class_and_adjacent_function_are_structurally_related(tmp_path: Path) -> None:
        """A TS class and a function after it, separated only by comments, are excluded."""
        path = tmp_path / "m.ts"
        _ = path.write_text(
            "class Box {\n  open() { return 1; }\n}\n// helper\n/* note */\nfunction open() { return 1; }\n",
            encoding="utf-8",
        )
        units = {fn.name: fn for fn in extract_function_infos_from_file(path)}
        box = replace(units["Box"], file=str(path))
        function = replace(units["open"], file=str(path))
        assert is_excluded_pair(box, function, [], [], class_function_proximity=0)

    @staticmethod
    def test_refactor_maps_use_typescript_metrics(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refactor-index maps carry ``path:dotted.name`` keys for TypeScript."""
        (tmp_path / "src").mkdir()
        _ = (tmp_path / "src" / "x.ts").write_text(
            "export const api = { get(a) { return a ? 1 : 2; } };\n", encoding="utf-8"
        )
        _ = (tmp_path / "pyproject.toml").write_text(
            '[tool.pykissembed]\npaths = ["src"]\nlanguages = ["typescript"]\n', encoding="utf-8"
        )
        monkeypatch.chdir(tmp_path)
        reset_config_cache()
        cc, cog = load_all_complexity_maps()
        assert cc == {"src/x.ts:api.get": 2}
        assert cog == {"src/x.ts:api.get": 1}
