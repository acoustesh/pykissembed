"""Comment density checks.

Ported from ``aa-ml/mega-scrapper/tests/test_comment_density.py``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

import pytest

from pykissembed import lang_ts
from pykissembed._typed_json import is_json_object
from pykissembed.baselines_engine import locked_envelope, read_float, save_envelope
from pykissembed.config import get_config
from pykissembed.paths import is_test_path, iter_source_files, warn_non_utf8

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from pathlib import Path

DEFAULT_MIN_DENSITY = 5.0
DEFAULT_MAX_DENSITY = 40.0
SMALL_FUNCTION_THRESHOLD = 10  # code lines

# radon ships no type stubs, so its entry point is loaded dynamically, as in
# pykissembed.checks.code_complexity. radon is a required dependency: without
# it this module fails to import instead of passing the gate.
_analyze: object = getattr(import_module("radon.raw"), "analyze", None)
if not callable(_analyze):
    _msg = "radon.raw.analyze must be callable"
    raise TypeError(_msg)
analyze: Callable[..., object] = _analyze


@dataclass(frozen=True, slots=True)
class CommentStats:
    """Statistics about comments in a single file."""

    sloc: int
    comments: int
    density_pct: float


def _get_int_attr(obj: object, attr_name: str) -> int:
    """Read an integer attribute off an untyped radon metrics object.

    Parameters
    ----------
    obj : object
        Radon raw-analysis result.
    attr_name : str
        Attribute to read (e.g. ``"loc"``, ``"comments"``).

    Returns
    -------
    int
        The attribute value narrowed to ``int``.

    Raises
    ------
    TypeError
        If the attribute is missing or not an int.
    """
    # radon.raw.analyze() returns an untyped namedtuple (no stubs), so
    # every field read is narrowed through this boundary rather than
    # trusted as `int` at the call site.
    value = getattr(obj, attr_name, None)
    if not isinstance(value, int):
        raise TypeError
    return value


def _comment_density_from_source(source: str) -> CommentStats:
    """Compute comment density from source code (radon).

    Parameters
    ----------
    source : str
        Python source text to measure comment density in.

    Returns
    -------
    CommentStats
        Source lines of code, comment count, and comment density as a
        percentage of nonblank code lines, excluding bare string statements
        (``0.0`` if there are no code lines).
    """
    metrics = analyze(source)
    loc = _get_int_attr(metrics, "loc")
    blank = _get_int_attr(metrics, "blank")
    comments = _get_int_attr(metrics, "comments")
    # Radon's blank count includes blank lines inside docstrings, so the
    # string-statement count excludes blanks to avoid subtracting them twice.
    code_lines = loc - blank - comments - _string_statement_lines(source, metrics)
    sloc = _get_int_attr(metrics, "sloc")
    density = 0.0 if code_lines <= 0 else 100.0 * (comments / code_lines)
    return CommentStats(sloc=sloc, comments=comments, density_pct=density)


def _string_statement_lines(source: str, metrics: object) -> int:
    """Count nonblank physical lines spanned by bare string statements.

    Bare string statements are docstrings plus any other string literal used
    as a statement. Radon splits these lines across ``multi`` (non-blank lines
    of multi-line strings), ``blank`` (blank lines inside them), and
    ``single_comments`` (one-line strings), so the AST is used instead.

    Parameters
    ----------
    source : str
        Python source text.
    metrics : object
        Radon raw-analysis result for *source*.

    Returns
    -------
    int
        Number of distinct nonblank lines covered by bare string statements, or
        radon's ``multi`` count when *source* does not parse.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _get_int_attr(metrics, "multi")
    covered: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            covered.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return sum(
        1
        for lineno, line in enumerate(source.splitlines(), 1)
        if lineno in covered and line.strip()
    )


def _code_body_lines(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Count lines of code in a function body, excluding the docstring.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        Function definition whose body should be counted.

    Returns
    -------
    int
        Number of lines in *node*, minus the signature line and the
        docstring's lines (if the first body statement is one).
        Never negative.
    """
    total = (node.end_lineno or node.lineno) - node.lineno + 1
    # Subtracts exactly 1 line for the signature, even though a signature
    # with a multi-line parameter list spans more than one physical line.
    # That's an accepted approximation: this count only feeds the
    # small-function *exemption* threshold below, not a hard pass/fail
    # metric, so slightly overcounting a wrapped signature as "body" is
    # harmless.
    code_lines = total - 1
    body = node.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        ds = body[0]
        code_lines -= (ds.end_lineno or ds.lineno) - ds.lineno + 1
    return max(code_lines, 0)


def _all_functions_short(file_path: Path, max_lines: int = SMALL_FUNCTION_THRESHOLD) -> bool:
    """Return True if every function's code body is shorter than *max_lines*.

    Parameters
    ----------
    file_path : Path
        Python file whose functions should be checked.
    max_lines : int
        Exclusive upper bound: each function's code body must have fewer lines than this.

    Returns
    -------
    bool
        ``True`` if the file has at least one function/async function
        and every one has a code body under *max_lines*. ``False`` if
        the file can't be read as UTF-8, fails to parse, or defines no
        functions.
    """
    if file_path.suffix != ".py":
        functions = [unit for unit in lang_ts.file_units(file_path) if unit.kind == "function"]
        # A unit's loc includes its signature and closing-brace lines, which a
        # Python body count has no counterpart for.
        return bool(functions) and all(unit.loc - 2 < max_lines for unit in functions)
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(file_path, exc)
        return False
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return False
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)]
    if not functions:
        return False
    # Files made up entirely of small functions (thin wrappers, dataclass-
    # style boilerplate, __init__.py re-exports) can't sustain a 5% comment
    # floor without padding real code with filler comments just to satisfy
    # the metric — so they're exempted from the density check entirely
    # rather than penalized for being simple.
    return all(_code_body_lines(n) < max_lines for n in functions)


def _file_stats(file_path: Path) -> CommentStats:
    """Compute comment-density statistics for one file.

    Parameters
    ----------
    file_path : Path
        File to analyse; unreadable files yield zeroed statistics.

    Returns
    -------
    CommentStats
        Source lines of code, comment count, and density percentage.
    """
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(file_path, exc)
        return CommentStats(sloc=0, comments=0, density_pct=0.0)
    if file_path.suffix != ".py":
        code, comments = lang_ts.comment_stats(source, file_path.suffix)
        return CommentStats(
            sloc=code, comments=comments, density_pct=0.0 if code == 0 else 100.0 * comments / code
        )
    return _comment_density_from_source(source)


def _read_per_file_bounds(data: Mapping[str, object]) -> dict[str, dict[str, float]]:
    """Read the per-file density bounds, dropping malformed entries.

    Parameters
    ----------
    data
        Baseline payload holding the ``per_file`` sub-map.

    Returns
    -------
    dict[str, dict[str, float]]
        File path -> bound name -> value, for well-formed entries only.
    """
    raw = data.get("per_file")
    if not is_json_object(raw):
        return {}
    bounds: dict[str, dict[str, float]] = {}
    for path_key, entry in raw.items():
        if not is_json_object(entry):
            continue
        bounds[path_key] = {
            bound: float(number)
            for bound, number in entry.items()
            if isinstance(number, (int, float)) and not isinstance(number, bool)
        }
    return bounds


def _iter_density_files(
    base_dir: Path, consumer_tests: Path, suffixes: frozenset[str]
) -> Iterator[Path]:
    """Yield density candidates outside the consumer's test code.

    Parameters
    ----------
    base_dir
        Configured source root to scan.
    consumer_tests
        Resolved ``tests`` directory beneath the consumer project root.
    suffixes
        Source suffixes of the configured languages.

    Yields
    ------
    Path
        Source files whose resolved paths are not inside ``consumer_tests``.
        TypeScript tests, which sit beside their modules (``__tests__/``,
        ``*.test.ts``), are skipped too.
    """
    for path in iter_source_files(base_dir, suffixes):
        if path.resolve().is_relative_to(consumer_tests):
            continue
        if path.suffix != ".py" and is_test_path(path, base_dir):
            continue
        yield path


class TestCommentDensity:
    """Tests for comment density."""

    @staticmethod
    @pytest.mark.density
    def test_comment_density(
        pykissembed_paths: list[Path],
        *,
        update_baselines: bool,
    ) -> None:
        """Fail if per-file or aggregate density is outside its configured range.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        update_baselines : bool
            When true, widen per-file bounds just enough to admit files currently out of range, save
            the baseline file, and skip instead of checking.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        config = get_config()
        baseline_file = config.baseline_path / "comment_density.json"
        with locked_envelope(baseline_file, kind="density") as envelope:
            min_density = read_float(envelope.data, "min_density", DEFAULT_MIN_DENSITY)
            max_density = read_float(envelope.data, "max_density", DEFAULT_MAX_DENSITY)
            aggregate_min_density = read_float(
                envelope.data, "aggregate_min_density", DEFAULT_MIN_DENSITY
            )
            aggregate_max_density = read_float(
                envelope.data, "aggregate_max_density", DEFAULT_MAX_DENSITY
            )
            per_file = _read_per_file_bounds(envelope.data)

            violations: list[str] = []
            current: dict[str, float] = {}
            total_sloc = 0
            total_comments = 0
            consumer_tests = (config.root / "tests").resolve()
            for base_dir in pykissembed_paths:
                for py_file in _iter_density_files(
                    base_dir, consumer_tests, config.source_suffixes
                ):
                    rel = py_file.relative_to(config.root)
                    key = str(rel)
                    stats = _file_stats(py_file)
                    total_sloc += stats.sloc
                    total_comments += stats.comments
                    density = round(stats.density_pct, 2)
                    current[key] = density
                    file_baseline = per_file.get(key, {})
                    file_min = float(file_baseline.get("min", min_density))
                    file_max = float(file_baseline.get("max", max_density))
                    if _all_functions_short(py_file):
                        continue
                    if density < file_min:
                        violations.append(
                            f"{key}: density={density}% (sloc={stats.sloc}, comments={stats.comments}), below {file_min}%",
                        )
                    elif density > file_max:
                        violations.append(
                            f"{key}: density={density}% (sloc={stats.sloc}, comments={stats.comments}), above {file_max}%",
                        )
            denom = total_sloc + total_comments
            aggregate = 0.0 if denom == 0 else 100.0 * (total_comments / denom)
            if update_baselines:
                # Only files currently outside [min_density, max_density] get a
                # recorded per-file override, and it's widened just far enough
                # to admit the current value (not reset to it) — files already
                # inside the default range keep using it, so a future ratchet
                # of the global thresholds still tightens them automatically.
                for key, density in current.items():
                    if density < min_density or density > max_density:
                        per_file[key] = {
                            "min": min(density, min_density),
                            "max": max(density, max_density),
                            "current": density,
                        }
                envelope.data["per_file"] = per_file
                envelope.data["aggregate_current"] = round(aggregate, 2)
                save_envelope(baseline_file, envelope)
                pytest.skip("Updated comment density baselines")
            if aggregate < aggregate_min_density:
                violations.append(
                    f"Aggregate density {aggregate:.1f}% below {aggregate_min_density}%",
                )
            if aggregate > aggregate_max_density:
                violations.append(
                    f"Aggregate density {aggregate:.1f}% above {aggregate_max_density}%",
                )
            if violations:
                pytest.fail(
                    f"Comment density violations (min {min_density}%, max {max_density}%):\n"
                    + "\n".join(violations),
                    pytrace=False,
                )
