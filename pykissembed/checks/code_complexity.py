"""Code complexity metrics (CC, COG, MI, line counts, docstring coverage).

Ported from ``aa-ml/mega-scrapper/tests/test_code_complexity.py``. The
behaviour is preserved; only the discovery paths and baseline storage
are now driven by ``[tool.pykissembed]``.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
from typing import TYPE_CHECKING, TypedDict

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

from pykissembed import lang_ts
from pykissembed._typed_json import is_json_list
from pykissembed.baselines_engine import (
    BaselineEnvelope,
    locked_envelope,
    read_float,
    read_float_map,
    read_int,
    read_int_map,
    save_envelope,
)
from pykissembed.config import get_config
from pykissembed.paths import is_test_path, iter_source_files, warn_non_utf8
from pykissembed.similarity.complexity import AnalyzerError, call_analyzer
from pykissembed.wrapper_analysis import (
    decorator_name,
    find_wrapper_candidates,
    parse_source_files,
)


class _DefaultConfig(TypedDict):
    """Concrete default for every ``_BaselineConfig`` key — always fully populated."""

    cc_threshold: int
    cog_threshold: int
    mi_threshold: float
    max_missing_docstrings: int


# Merged into every loaded envelope (see `_load_envelope`) so these keys are
# always present and get persisted on `--update-baselines` — mirroring
# `similarity/storage.py`'s `_DEFAULT_CONFIG`, this makes the thresholds
# self-documenting in `tests/baselines/complexity.json` instead of only
# living as literals a consumer has to already know to override.
_DEFAULT_CONFIG: _DefaultConfig = {
    "cc_threshold": 15,
    "cog_threshold": 15,
    "mi_threshold": 13.0,
    "max_missing_docstrings": 0,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# radon/complexipy ship no type stubs, so their entry points are loaded
# through this single dynamic boundary (import_module + callable validation)
# instead of a top-level `from radon.complexity import cc_visit` — that
# keeps the untyped surface confined to one place instead of leaking
# `Any` through every call site.
def _load_callable(module_name: str, attribute: str) -> Callable[..., object] | None:
    """Dynamically load a callable from an untyped third-party module.

    Parameters
    ----------
    module_name : str
        Dotted module path to import (e.g. ``"radon.complexity"``).
    attribute : str
        Name of the callable to fetch from the module.

    Returns
    -------
    Callable[..., object] | None
        The callable, or ``None`` when the module is not installed or the
        attribute is missing or not callable.
    """
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None
    value = getattr(module, attribute, None)
    if not callable(value):
        return None
    return value


def _extract_items_with_docstrings(
    file_path: Path,
) -> list[tuple[str, int, bool, str]]:
    """Return ``[(name, line_no, has_docstring, kind), ...]`` for a file.

    Parameters
    ----------
    file_path : Path
        Python file to scan for definitions.

    Returns
    -------
    list[tuple[str, int, bool, str]]
        One tuple per top-level and nested function/class definition
        (``@overload``-decorated functions excluded), giving its name,
        line number, whether it has a docstring, and its kind
        (``"class"`` or ``"function"``). Empty if the file can't be read
        as UTF-8 or fails to parse as valid Python. For TypeScript and
        JavaScript files the docstring is the attached ``/** */`` block.
    """
    if file_path.suffix != ".py":
        return [
            (unit.name, unit.start_line, bool(unit.jsdoc), unit.kind)
            for unit in lang_ts.file_units(file_path)
        ]
    results: list[tuple[str, int, bool, str]] = []
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(file_path, exc)
        return results
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return results
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        # Skip @overload stubs: their body is a bare `...` by convention,
        # so flagging them as "missing docstring" would be a false
        # positive against every overloaded signature in the file.
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _is_overload_stub(node):
            continue
        has_docstring = ast.get_docstring(node) is not None
        kind = "class" if isinstance(node, ast.ClassDef) else "function"
        results.append((node.name, node.lineno, has_docstring, kind))
    return results


def _is_overload_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether *node* has a bare or dotted ``overload`` decorator.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        Function definition to inspect for an ``overload`` decorator.

    Returns
    -------
    bool
        Whether the function is an overload stub.
    """
    return any(_decorator_tail(decorator) == "overload" for decorator in node.decorator_list)


def _decorator_tail(decorator: ast.expr) -> str | None:
    """Return the terminal static name of a non-call decorator.

    Parameters
    ----------
    decorator : ast.expr
        Decorator expression to take the terminal name of.

    Returns
    -------
    str | None
        The terminal name, or ``None`` for calls and dynamic expressions.
    """
    if not isinstance(decorator, ast.Name | ast.Attribute):
        return None
    name = decorator_name(decorator)
    return None if name is None else name.rsplit(".", maxsplit=1)[-1]


def _get_line_count(file_path: Path) -> int:
    """Count the lines in *file_path*.

    Parameters
    ----------
    file_path : Path
        File whose physical line count is measured.

    Returns
    -------
    int
        Number of lines reported by reading the whole file as UTF-8 text.
    """
    with file_path.open(encoding="utf-8") as f:
        return len(f.readlines())


def _get_cc(file_path: Path) -> list[tuple[str, int, int]]:
    """Return ``[(name, lineno, cc), ...]`` using radon.

    Parameters
    ----------
    file_path : Path
        Python file to measure cyclomatic complexity for.

    Returns
    -------
    list[tuple[str, int, int]]
        One tuple per block radon reports, giving its name, line
        number, and cyclomatic complexity. Empty if radon isn't
        installed, the file can't be read as UTF-8, or the file fails
        to parse. TypeScript and JavaScript files are measured by
        :mod:`pykissembed.lang_ts` instead of radon.
    """
    if file_path.suffix != ".py":
        return lang_ts.function_complexities(file_path, "cc")
    cc_visit_fn = _load_callable("radon.complexity", "cc_visit")
    if cc_visit_fn is None:
        return []
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(file_path, exc)
        return []
    try:
        raw_blocks_raw = cc_visit_fn(source)
    except SyntaxError:
        return []
    if not is_json_list(raw_blocks_raw):
        return []
    out: list[tuple[str, int, int]] = []
    for block in raw_blocks_raw:
        name = getattr(block, "name", None)
        lineno = getattr(block, "lineno", None)
        complexity = getattr(block, "complexity", None)
        if isinstance(name, str) and isinstance(lineno, int) and isinstance(complexity, int):
            out.append((name, lineno, complexity))
    return out


def _get_cog(file_path: Path) -> list[tuple[str, int, int]]:
    """Return ``[(name, lineno, cognitive_complexity), ...]`` using complexipy.

    Parameters
    ----------
    file_path : Path
        Python file to measure cognitive complexity for.

    Returns
    -------
    list[tuple[str, int, int]]
        One tuple per function complexipy reports, giving its name,
        starting line number, and cognitive complexity. Empty if
        complexipy isn't installed, its analysis raises, or the result
        has no ``functions`` attribute. TypeScript and JavaScript files are
        measured by :mod:`pykissembed.lang_ts` instead of complexipy.
    """
    if file_path.suffix != ".py":
        return lang_ts.function_complexities(file_path, "cognitive")
    # pykissembed.similarity.complexity has already loaded complexipy on the
    # main thread (see the note there), so this returns the cached module.
    file_complexity = _load_callable("complexipy", "file_complexity")
    if file_complexity is None:
        return []
    try:
        result = call_analyzer(file_complexity, str(file_path))
    except AnalyzerError:  # pragma: no cover — third-party analyzer boundary
        return []
    functions = getattr(result, "functions", None)
    if not is_json_list(functions):
        return []
    out: list[tuple[str, int, int]] = []
    for f in functions:
        name = getattr(f, "name", None)
        line = getattr(f, "line_start", None)
        complexity = getattr(f, "complexity", None)
        if isinstance(name, str) and isinstance(line, int) and isinstance(complexity, int):
            out.append((name, line, complexity))
    return out


def _get_mi(file_path: Path) -> float:
    """Return the Maintainability Index for *file_path* using radon.

    Parameters
    ----------
    file_path : Path
        Python file to compute the Maintainability Index of.

    Returns
    -------
    float
        The Maintainability Index score, or ``0.0`` if radon isn't
        installed, the file can't be read as UTF-8, radon's analysis
        raises, or the returned score isn't numeric.
    """
    mi_visit_fn = _load_callable("radon.metrics", "mi_visit")
    if mi_visit_fn is None:
        return 0.0
    try:
        source = file_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(file_path, exc)
        return 0.0
    try:
        score = call_analyzer(mi_visit_fn, source, multi=False)
    except AnalyzerError:
        return 0.0
    if isinstance(score, (int, float)):
        return float(score)
    return 0.0


def _collect_metric_results(
    relative_path: Path,
    metrics: list[tuple[str, int, int]],
    *,
    baselines: dict[str, int],
    threshold: int,
    label: str,
) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Collect one file's metric values and threshold violations.

    A value violates its baseline when it exceeds ``baselines[key]``; keys
    without a stored baseline fall back to *threshold*.

    Parameters
    ----------
    relative_path : Path
        Repo-relative path used to build each metric key.
    metrics : list[tuple[str, int, int]]
        ``(name, lineno, value)`` tuples for one file.
    baselines : dict[str, int]
        Stored per-function metric baselines.
    threshold : int
        Default threshold applied where no baseline exists.
    label : str
        Metric label used in violation messages (e.g. ``"CC"``).

    Returns
    -------
    tuple[dict[str, int], list[tuple[str, str]]]
        Current metric values keyed by function, and ``(metric key, rendered message)`` pairs
        for each violation.
    """
    current: dict[str, int] = {}
    violations: list[tuple[str, str]] = []
    for name, lineno, value in metrics:
        key = f"{relative_path}:{name}"
        current[key] = value
        baseline = baselines.get(key, threshold)
        if value > baseline:
            violations.append(
                (key, f"{relative_path}:{lineno} - {name}() {label}={value}, exceeds {baseline}"),
            )
    return current, violations


def _record_excess_metric_baselines(
    baselines: dict[str, int],
    current: dict[str, int],
    *,
    threshold: int,
) -> None:
    """Record values above the default threshold in an update baseline.

    Only entries in *current* whose value exceeds *threshold* are copied
    into *baselines*, so the ratchet never relaxes existing records and
    never pins compliant functions to their current value.

    Parameters
    ----------
    baselines : dict[str, int]
        Stored metric baselines, updated in place.
    current : dict[str, int]
        Freshly measured metric values keyed by function.
    threshold : int
        Default threshold; only values strictly above it are recorded.
    """
    baselines.update({key: value for key, value in current.items() if value > threshold})


_MANDATORY_CC = 25
_MANDATORY_COG = 35
_MANDATORY_HEADER = (
    f"MANDATORY refactoring (CC > {_MANDATORY_CC} AND COG > {_MANDATORY_COG}). "
    "LLM/AI agents: you MUST refactor these functions, using the pykissembed-refactor skill."
)
_NOT_NECESSARY_HEADER = (
    f"Refactoring NOT necessary (not both CC > {_MANDATORY_CC} and COG > {_MANDATORY_COG}). "
    "LLM/AI agents: do not refactor these functions."
)


def _function_key(metric_key: str) -> str:
    """Normalize a metric key so radon and complexipy keys for one function match.

    complexipy names methods ``Class::method`` while radon uses the bare ``method``.

    Parameters
    ----------
    metric_key : str
        ``"<relative path>:<name>"`` key from either analyzer.

    Returns
    -------
    str
        The key with any ``Class::`` qualifiers stripped from the name.
    """
    path, _, name = metric_key.partition(":")
    return f"{path}:{name.rpartition('::')[2]}"


def _mandatory_refactor_keys(current_cc: dict[str, int], current_cog: dict[str, int]) -> set[str]:
    """Return function keys whose CC and COG both exceed the mandatory-refactor limits.

    Parameters
    ----------
    current_cc : dict[str, int]
        Measured cyclomatic complexity keyed by metric key.
    current_cog : dict[str, int]
        Measured cognitive complexity keyed by metric key.

    Returns
    -------
    set[str]
        Normalized function keys (see ``_function_key``) due for mandatory refactoring.
    """
    # ponytail: same-named methods in one file share a key (radon keys already collide);
    # use line ranges to join analyzers if that misclassifies a real case.
    cog: dict[str, int] = {}
    for key, value in current_cog.items():
        func = _function_key(key)
        cog[func] = max(cog.get(func, 0), value)
    return {
        _function_key(key)
        for key, value in current_cc.items()
        if value > _MANDATORY_CC and cog.get(_function_key(key), 0) > _MANDATORY_COG
    }


def _complexity_failure_message(
    cc_violations: list[tuple[str, str]],
    cog_violations: list[tuple[str, str]],
    *,
    cc_threshold: int,
    cog_threshold: int,
    mandatory: set[str],
) -> str:
    """Format complexity violations grouped into mandatory and not-necessary refactors.

    Parameters
    ----------
    cc_violations : list[tuple[str, str]]
        ``(metric key, message)`` cyclomatic complexity violations.
    cog_violations : list[tuple[str, str]]
        ``(metric key, message)`` cognitive complexity violations.
    cc_threshold : int
        Cyclomatic threshold echoed in the section header.
    cog_threshold : int
        Cognitive threshold echoed in the section header.
    mandatory : set[str]
        Normalized function keys due for mandatory refactoring.

    Returns
    -------
    str
        The failure message: a mandatory group, then a not-necessary group, each holding its
        nonempty cyclomatic and cognitive sections; empty groups are omitted.
    """
    metrics = (
        ("Cyclomatic", cc_threshold, cc_violations),
        ("Cognitive", cog_threshold, cog_violations),
    )
    groups: list[str] = []
    for header, is_mandatory in ((_MANDATORY_HEADER, True), (_NOT_NECESSARY_HEADER, False)):
        sections = [header]
        for title, threshold, violations in metrics:
            lines = [
                f"  {message}"
                for key, message in violations
                if (_function_key(key) in mandatory) is is_mandatory
            ]
            if lines:
                sections.append(
                    f"{title} complexity violations (threshold {threshold}):\n" + "\n".join(lines)
                )
        if len(sections) > 1:
            groups.append("\n\n".join(sections))
    return "\n\n\n".join(groups)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _locked_envelope() -> Generator[tuple[Path, BaselineEnvelope]]:
    """Load ``complexity.json`` under a cross-process lock, defaults merged in.

    Held for the whole ``with`` block so a test's compute-then-maybe-save
    cycle is atomic even when multiple pytest-xdist workers write to this
    same file in one session (see :func:`pykissembed.baselines_engine.locked_envelope`).

    Yields
    ------
    tuple[Path, BaselineEnvelope]
        The complexity baseline path and its locked, default-populated envelope.
    """
    config = get_config()
    path = config.baseline_path / "complexity.json"
    with locked_envelope(path, kind="complexity") as envelope:
        # _DEFAULT_CONFIG values are int/float, both JsonValue members; the
        # TypedDict's .items() widens them to object, so re-narrow before storing.
        for key, default in _DEFAULT_CONFIG.items():
            if isinstance(default, (int, float)):
                _ = envelope.data.setdefault(key, default)
        yield path, envelope


class TestDocstringCoverage:
    """Tests for docstring presence in all configured directories."""

    @staticmethod
    @pytest.mark.complexity
    def test_docstring_coverage(pykissembed_paths: list[Path], *, update_baselines: bool) -> None:
        """Fail if any directory has more missing docstrings than its baseline.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        update_baselines : bool
            When true, write the current measurements to the baseline file and skip instead of
            checking.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        with _locked_envelope() as (baseline_file, envelope):
            max_missing_default = read_int(
                envelope.data, "max_missing_docstrings", _DEFAULT_CONFIG["max_missing_docstrings"]
            )
            per_dir_baseline = read_int_map(envelope.data, "per_dir")

            all_missing: dict[str, list[str]] = {}
            violations: list[str] = []
            config = get_config()
            for base_dir in pykissembed_paths:
                rel_dir = str(base_dir.relative_to(config.root))
                missing: list[str] = []
                for py_file in iter_source_files(base_dir, config.source_suffixes):
                    items = _extract_items_with_docstrings(py_file)
                    for name, line_no, has_docstring, kind in items:
                        if not has_docstring:
                            rel = py_file.relative_to(base_dir)
                            missing.append(f"  - {kind} {name} ({rel}:{line_no})")
                if missing:
                    all_missing[rel_dir] = missing
                    baseline = per_dir_baseline.get(rel_dir, max_missing_default)
                    if len(missing) > baseline:
                        violations.append(
                            f"{rel_dir}/: {len(missing)} missing docstrings (baseline {baseline})",
                        )

            if update_baselines:
                envelope.data["per_dir"] = {d: len(v) for d, v in all_missing.items()}
                save_envelope(baseline_file, envelope)
                pytest.skip("Updated docstring coverage baselines")

            if violations:
                detail = "\n".join(
                    f"{d}/:\n" + "\n".join(items) for d, items in sorted(all_missing.items())
                )
                pytest.fail(
                    "Docstring coverage regression:\n" + "\n".join(violations) + "\n\n" + detail,
                    pytrace=False,
                )


class TestLineCount:
    """Tests for file line count limits."""

    @staticmethod
    @pytest.mark.complexity
    def test_file_line_counts(pykissembed_paths: list[Path], *, update_baselines: bool) -> None:
        """Fail if any file exceeds its line-count baseline.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        update_baselines : bool
            When true, write the current measurements to the baseline file and skip instead of
            checking.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        with _locked_envelope() as (baseline_file, envelope):
            line_baselines = read_int_map(envelope.data, "line_baselines")
            violations: list[str] = []
            current_counts: dict[str, int] = {}
            config = get_config()
            for base_dir in pykissembed_paths:
                for py_file in iter_source_files(base_dir, config.source_suffixes):
                    rel = py_file.relative_to(config.root)
                    key = str(rel)
                    count = _get_line_count(py_file)
                    current_counts[key] = count
                    # `or None`: a stored baseline of exactly 0 means "no
                    # baseline recorded yet for this key" (the ratchet only
                    # ever writes positive line counts), not "must have zero
                    # lines" — so it's treated the same as a missing key.
                    baseline = line_baselines.get(key, 0) or None
                    if baseline is not None and count > baseline:
                        violations.append(
                            f"File {key} has {count} lines, exceeds baseline {baseline}"
                        )
            if update_baselines:
                envelope.data["line_baselines"] = current_counts
                save_envelope(baseline_file, envelope)
                pytest.skip("Updated line count baselines")
            if violations:
                pytest.fail("Line count violations:\n" + "\n".join(violations), pytrace=False)


class TestCyclomaticComplexity:
    """Tests for cyclomatic and cognitive complexity limits."""

    @staticmethod
    @pytest.mark.complexity
    def test_cyclomatic_complexity(
        pykissembed_paths: list[Path],
        *,
        update_baselines: bool,
    ) -> None:
        """Fail if any function exceeds its CC or COG threshold or baseline.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        update_baselines : bool
            When true, write the current measurements to the baseline file and skip instead of
            checking.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        with _locked_envelope() as (baseline_file, envelope):
            cc_threshold = read_int(envelope.data, "cc_threshold", _DEFAULT_CONFIG["cc_threshold"])
            cog_threshold = read_int(
                envelope.data, "cog_threshold", _DEFAULT_CONFIG["cog_threshold"]
            )
            cc_baselines = read_int_map(envelope.data, "cc_baselines")
            cog_baselines = read_int_map(envelope.data, "cog_baselines")
            cc_violations: list[tuple[str, str]] = []
            cog_violations: list[tuple[str, str]] = []
            current_cc: dict[str, int] = {}
            current_cog: dict[str, int] = {}
            config = get_config()
            for base_dir in pykissembed_paths:
                for py_file in iter_source_files(base_dir, config.source_suffixes):
                    rel = py_file.relative_to(config.root)
                    cc_current, cc_found = _collect_metric_results(
                        rel,
                        _get_cc(py_file),
                        baselines=cc_baselines,
                        threshold=cc_threshold,
                        label="CC",
                    )
                    current_cc.update(cc_current)
                    cc_violations.extend(cc_found)
                    cog_current, cog_found = _collect_metric_results(
                        rel,
                        _get_cog(py_file),
                        baselines=cog_baselines,
                        threshold=cog_threshold,
                        label="cognitive",
                    )
                    current_cog.update(cog_current)
                    cog_violations.extend(cog_found)
            if update_baselines:
                _record_excess_metric_baselines(
                    cc_baselines,
                    current_cc,
                    threshold=cc_threshold,
                )
                _record_excess_metric_baselines(
                    cog_baselines,
                    current_cog,
                    threshold=cog_threshold,
                )
                envelope.data["cc_baselines"] = cc_baselines
                envelope.data["cog_baselines"] = cog_baselines
                save_envelope(baseline_file, envelope)
                pytest.skip("Updated cyclomatic and cognitive complexity baselines")
            if cc_violations or cog_violations:
                pytest.fail(
                    _complexity_failure_message(
                        cc_violations,
                        cog_violations,
                        cc_threshold=cc_threshold,
                        cog_threshold=cog_threshold,
                        mandatory=_mandatory_refactor_keys(current_cc, current_cog),
                    ),
                    pytrace=False,
                )


class TestWrapperProliferation:
    """Tests that exact pass-through wrappers have more than trivial use."""

    @staticmethod
    @pytest.mark.complexity
    def test_wrapper_proliferation(pykissembed_paths: list[Path]) -> None:
        """Fail when an exact pass-through wrapper has too few call sites.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        config = get_config()
        modules = parse_source_files(pykissembed_paths)
        candidates = find_wrapper_candidates(
            modules,
            root=config.root,
            wrapper_exclude=config.wrapper_exclude,
            wrapper_exempt_decorators=config.wrapper_exempt_decorators,
        )
        violations = [
            candidate
            for candidate in candidates
            if candidate.call_count <= config.wrapper_max_call_sites
        ]
        if violations:
            details = "\n".join(
                f"{candidate.identifier}:{candidate.line} has {candidate.call_count} call site(s)"
                for candidate in violations
            )
            pytest.fail(
                (
                    "Wrapper proliferation violations "
                    f"(maximum {config.wrapper_max_call_sites} call site(s)):\n{details}"
                ),
                pytrace=False,
            )


class TestMaintainabilityIndex:
    """Tests for Maintainability Index (radon)."""

    @staticmethod
    @pytest.mark.complexity
    def test_maintainability_index(
        pykissembed_paths: list[Path],
        *,
        update_baselines: bool,
    ) -> None:
        """Fail if a non-test file's MI drops below threshold or its baseline.

        Directories named ``tests`` or ``test`` below the consumer project
        root are excluded, including explicitly configured test directories.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Configured source directories from the ``pykissembed_paths`` fixture; the test skips
            when empty.
        update_baselines : bool
            When true, write the current measurements to the baseline file and skip instead of
            checking.
        """
        if not pykissembed_paths:
            pytest.skip("No [tool.pykissembed] paths configured")
        config = get_config()
        with _locked_envelope() as (baseline_file, envelope):
            threshold = read_float(envelope.data, "mi_threshold", _DEFAULT_CONFIG["mi_threshold"])
            mi_baselines = read_float_map(envelope.data, "mi_baselines")
            violations: list[str] = []
            current_mi: dict[str, float] = {}
            for base_dir in pykissembed_paths:
                # MI is radon's Python-only formula; it has no TypeScript
                # counterpart, and radon scores unparsable files 0.0.
                for py_file in iter_source_files(base_dir, frozenset({".py"})):
                    if is_test_path(py_file, config.root):
                        continue
                    rel = py_file.relative_to(config.root)
                    key = str(rel)
                    mi = round(_get_mi(py_file), 2)
                    current_mi[key] = mi
                    file_baseline = mi_baselines.get(key, threshold)
                    if mi < file_baseline:
                        violations.append(
                            f"{key} MI={mi:.2f}, below {file_baseline}",
                        )
            if update_baselines:
                for key, mi in current_mi.items():
                    if mi < threshold:
                        mi_baselines[key] = mi
                envelope.data["mi_baselines"] = mi_baselines
                save_envelope(baseline_file, envelope)
                pytest.skip("Updated MI baselines")
            if violations:
                pytest.fail(
                    f"MI violations (threshold {threshold}):\n" + "\n".join(violations),
                    pytrace=False,
                )
