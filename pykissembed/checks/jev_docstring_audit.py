"""Jev-backed docstring quality audit (model set by ``pykissembed.jev.JEV_MODEL``).

Sends each documented function/class source to the OpenRouter Decisions API
and asks a score question on an ordered 0-5 docstring rubric. The code is the
source of truth when checking docstring claims. TypeScript and JavaScript
symbols are graded on a TSDoc content rubric with the same 0-5 ladder; those
without JSDoc are skipped unless ``jev_require_jsdoc`` is set. Valid responses
are cached by the exact state and question text.

A symbol fails when its score is below ``min_score`` in
``tests/baselines/jev_docstring_audit.json``, unless the model's confidence
in that grade is at most ``LOW_CONFIDENCE``: such a grade passes with a
warning. Symbols with no docstring never reach the API -- they are failed
locally as level 0.

The check runs with the other consumer checks (marked ``jev``). Without an
OpenRouter key it grades cached responses and skips cache misses.

Notes
-----
The test-code bar was swept against the live 2026-09-27 run, with scores
converted to 0-5::

    test_min_score   flagged   noise   real kept
         3.50         148      13        135
         3.00         146      11        135
         2.75         144       9        135
         2.50         142       7        135   <- chosen
         2.00         141       6        135
"""

from __future__ import annotations

from functools import partial
from pathlib import PurePath
from typing import TYPE_CHECKING

import pytest

from pykissembed.config import get_config
from pykissembed.jev import (
    Grade,
    SymbolState,
    ask_jev,
    grade_summary,
    is_low_confidence,
    parse_grade,
    read_threshold,
    stored_model,
)
from pykissembed.jev_audit import AuditSpec, run_audit

if TYPE_CHECKING:
    from pathlib import Path
    from sqlite3 import Connection

    from pykissembed.config import PyqtestConfig

BASELINE_FILENAME = "jev_docstring_audit.json"

# Minimum expected score (on the 0-5 rubric) for a symbol to pass. The API
# returns the *expected value* of the distribution over the levels, so the bar
# is continuous: 3.00 passes and 2.99 does not. A float here is valid and lets
# the boundary be nudged without a code change.
#
# 3 is not a guess. It is the knee of a live 2026-09-27 run that graded all 392
# documented symbols (median 4.02, 0 skipped, ~$0.02), scored against the
# AST-verified verdicts from the earlier noul run. That run reported a 1-6
# scale; every number here is converted to 0-5:
#
#   min_score   flagged   precision   recall
#      2.50       126        98.4%      79.5%
#      2.90       143        92.3%      84.6%
#      3.00       146        92.5%      86.5%   <- chosen
#      3.25       151        92.1%      89.1%
#      4.00       192        75.0%      92.3%
#
# Below 2.9 precision holds but recall collapses; above 3.25 the false positives
# climb faster than the real findings. The band just under 3.0 held only three
# symbols, all three genuine, so the boundary is not perched on noise.
#
# The residual false positives are structural, not random: test classes and
# Protocol stubs score 2.2-3.1 because they have no parameters to document,
# yet a bare "Tests for X." docstring is perfectly adequate. Eight of the
# eleven are `Test*` classes, all verified conformant, which is why they get
# their own bar via DEFAULT_TEST_MIN_SCORE.
DEFAULT_MIN_SCORE = 3.0

# Test code is held to a lower bar. A `Test*` class documents a gate rather
# than a public API, and pytest fixtures routinely carry parameters that are
# self-evident from the name.
#
# The bar is LOWER than DEFAULT_MIN_SCORE because raising it backfired. The
# eight `Test*` classes here span 2.18-3.95, so a 3.5 bar failed the two that
# sit in [3.0, 3.5) -- TestCyclomaticComplexity (3.08) and TestDocstringFormat
# (3.39) -- both verified conformant by AST inspection, i.e. false positives
# by construction. The sweep in the module docstring's Notes picked the bar:
# 2.5 clears six of the seven test false positives while keeping every real
# finding: the lowest-scoring genuine defect outside tests is a 0.00 (three
# symbols with no docstring at all), so there is no recall to trade. Only
# TestJevDocstringAudit (2.18) is still flagged.
DEFAULT_TEST_MIN_SCORE = 2.5

_MIN_SCORE_KEY = "min_score"
_TEST_MIN_SCORE_KEY = "test_min_score"
_TEST_SYMBOL_PREFIX = "Test"
_LEVEL_NO_DOCTRING = 0.0

# (level, confidence); confidence is None when the reply carries none, and
# for a missing docstring, which is graded locally.


def is_test_symbol(symbol: str) -> bool:
    """Return whether a symbol name marks it as test code.

    Matches the pytest class convention only (``Test*``). A path-based rule
    was considered and dropped: this project's ``[tool.pykissembed] paths``
    covers only ``pykissembed/``, so all eight ``Test*`` classes live inside
    ``checks/`` and a ``tests/`` path rule would never fire here.

    Parameters
    ----------
    symbol : str
        Symbol name.

    Returns
    -------
    bool
        ``True`` when the test threshold applies.
    """
    return symbol.startswith(_TEST_SYMBOL_PREFIX)


# Guidance blocks handed to the model as part of the score question. Together
# they resolve the ambiguities that made the earlier per-question rubric noisy:
# an absent optional section is never a violation, a missing docstring is a
# separate case from a present-but-defective one, and optional content that
# *is* present must still be correct.

_SECTION_GUIDANCE = """\
Which sections the NumPy convention requires:

- Short summary: required. One line describing the object.
- `Parameters`: required when applicable. Document every caller-supplied
  argument, including those with defaults. Exclude implicit self/cls.
- `Returns`: required for meaningful returned values. Unnecessary for a
  function that returns only None, and for a class constructor.
- `Yields`: required for generators. Describe the yielded values.
- `Receives`: relevant to generator .send() inputs. If you include it,
  `Yields` must also be present.

Optional. Absent optional content is never a violation:
`Other Parameters`, `Raises`, `Warns`, `Warnings`, `See Also`, `Notes`,
`References`, `Examples`, and a class `Attributes` or `Methods` listing.
For a class, constructor parameters belong in the class docstring;
duplicating them in `__init__` is unnecessary. A `.. deprecated::` notice is
only required for a deprecated object, and an extended summary is only
expected when the short summary does not suffice."""

_ENTRY_SYNTAX_GUIDANCE = """\
How entries are written:

- In `Parameters` the name is required but the type is optional. Both
  `name` on its own and `name : int` are acceptable.
- In `Returns` and `Yields` the type IS required, but the name is
  optional. Both `int` on its own and `value : int` are acceptable.
- For variadic parameters keep the stars: write `*args` and `**kwargs`,
  never `args` or `kwargs`."""

_SEVERITY_GUIDANCE = """\
Rate every defect on this scale:

0 - No violation.
    A valid omission, or a requirement that does not apply. Examples:
    missing optional sections; no `Returns` for a procedure; an unnamed
    return value.
1 - Minor.
    Cosmetic only: both the meaning and the parsing stay clear. Examples:
    capitalization, punctuation, or excessive line length.
2 - Moderate.
    A local structural or completeness defect. Examples: an applicable
    parameter left undocumented; a missing return description; sections in
    the wrong order.
3 - Major.
    Documentation that substantially misleads, or a structure that cannot
    be used. Examples: incorrect units, defaults, shape, or return
    behaviour; formatting that prevents recognition of core sections."""

_STYLE_GUIDANCE = """\
Two rules that override the severity table above:

- Do not convert recommendations into requirements. Content the NumPy
  convention marks as optional must never lower the score, and its absence
  must never prevent a fully compliant verdict. Judge what is written, not
  what a stricter style guide would add.
- Validate optional content when it is present. Optionality permits
  omission; it does not excuse incorrect content. A `Raises` section naming
  the wrong exception, or an `Examples` block that does not run, is a real
  defect and is graded on its merits."""

_INSTRUCTIONS = (
    (
        "Grade the documentation of this function or class. Treat the code as "
        "the source of truth and judge only the documentation, never the code "
        "quality. Collect every Error, Inaccuracy, Omission and Deviation, rate "
        "each on the severity scale, then pick the one matching level.\n\n"
    )
    + _SECTION_GUIDANCE
    + "\n\n"
    + _ENTRY_SYNTAX_GUIDANCE
    + "\n\n"
    + _SEVERITY_GUIDANCE
    + "\n\n"
    + _STYLE_GUIDANCE
)

_SCORE_QUESTION_ID = "docstring_score"

# Ordered worst -> best. The Decisions API numbers a `score` question from 0
# for the first criterion up to len(criteria) - 1, so this tuple *is* the
# rubric and the API's score is used as the level unchanged.
#
# The API answers with the *expected value* of the distribution over these
# levels, not the argmax, so a reply is usually fractional: 3.5 means the model
# puts half its mass on a 3 and half on a 4. Confidence, not the score, says
# how sure it is.
#
# The ladder is monotone in severity: each level names the worst defect
# present and how many of it, with no gap between neighbouring levels.
#   5  no defects
#   4  1-2 Minor
#   3  3+ Minor
#   2  1-2 Moderate
#   1  3+ Moderate, or 1 Major
#   0  2+ Major, or no docstring
_SCORE_LEVELS: tuple[str, ...] = (
    # 0
    (
        "No docstring at all; or a docstring carrying at least 2 Major Errors, "
        "Inaccuracies, Omissions or Deviations."
    ),
    # 1
    (
        "Docstring present, with 1 Major Error, Inaccuracy, Omission or "
        "Deviation, or with 3 or more Moderate ones."
    ),
    # 2
    "Docstring present, with 1 or 2 Moderate Errors, Inaccuracies, Omissions or Deviations.",
    # 3
    "Docstring present, with 3 or more Minor Errors, Inaccuracies, Omissions or Deviations.",
    # 4
    "Docstring present, with only 1 or 2 Minor Errors, Inaccuracies, Omissions or Deviations.",
    # 5
    (
        "Docstring present and fully accurate with respect to the actual code (the "
        "code is the source of truth), with no Errors, Inaccuracies, Omissions or "
        "Deviations."
    ),
)

_MAX_LEVEL = float(len(_SCORE_LEVELS) - 1)

_QUESTIONS: dict[str, dict[str, object]] = {
    _SCORE_QUESTION_ID: {
        "type": "score",
        "instructions": _INSTRUCTIONS,
        "criteria": list(_SCORE_LEVELS),
    },
}

# The TSDoc rubric grades content only: eslint-plugin-tsdoc and
# eslint-plugin-jsdoc already own syntax and tag format (test_tsdoc_format),
# so a format slip must not be double-counted here. It reuses the 0-5 ladder
# above so both languages share one bar.
_TSDOC_GUIDANCE = """\
What the TSDoc comment must say:

- Summary: required. The first paragraph says what the declaration does.
- `@param`: required for each parameter whose meaning is not obvious from
  its name and type. The signature already carries the types, so a type in
  braces is never required.
- `@returns`: required when the returned value needs explaining.
  Unnecessary for `void`, `Promise<void>`, a self-evident value, a class,
  or a React component that returns JSX.
- `@throws`: required when the code deliberately throws (or rejects) an
  error it does not catch; errors that merely propagate need no tag.
- `@remarks`: expected when the code has side effects the summary does not
  mention, such as I/O, mutation of an argument, navigation, or global state.

Optional. Absent optional content is never a violation: `@example`,
`@see`, `@defaultValue`, `@typeParam`, and `@deprecated` (unless the code
is deprecated). Props already documented on a component's props type need
not be repeated. The comment may be written in any natural language: grade
its accuracy and completeness, never the language it is written in."""

_TSDOC_SEVERITY_GUIDANCE = """\
Rate every defect on this scale:

0 - No violation.
    A valid omission, or a requirement that does not apply. Examples:
    missing optional tags; no `@returns` for a procedure or component.
1 - Minor.
    Cosmetic only: the meaning stays clear. Examples: capitalization,
    punctuation, awkward wording.
2 - Moderate.
    A local completeness defect. Examples: a non-obvious parameter left
    undocumented; a missing `@throws` or `@remarks` the code calls for.
3 - Major.
    Documentation that substantially misleads. Examples: a summary that
    describes different behaviour; wrong units, defaults, or return values;
    a documented parameter the code does not have.

Validate optional content when it is present: an `@example` that would not
compile, or an `@see` naming the wrong symbol, is a real defect."""

_INSTRUCTIONS_TS = (
    (
        "Grade the TSDoc comment of this TypeScript or JavaScript function, method, "
        "component or class. Treat the code as the source of truth and judge only "
        "the documentation's content, never the code quality or the comment's tag "
        "syntax. Collect every Error, Inaccuracy, Omission and Deviation, rate each "
        "on the severity scale, then pick the one matching level.\n\n"
    )
    + _TSDOC_GUIDANCE
    + "\n\n"
    + _TSDOC_SEVERITY_GUIDANCE
)

_QUESTIONS_TS: dict[str, dict[str, object]] = {
    _SCORE_QUESTION_ID: {
        "type": "score",
        "instructions": _INSTRUCTIONS_TS,
        "criteria": list(_SCORE_LEVELS),
    },
}


def _is_python(state: SymbolState) -> bool:
    """Return whether *state* comes from a Python file.

    Parameters
    ----------
    state : SymbolState
        The symbol being graded.

    Returns
    -------
    bool
        ``True`` for ``.py`` files; anything else is TypeScript/JavaScript.
    """
    return PurePath(state.file_key).suffix == ".py"


def _is_audited(state: SymbolState, config: PyqtestConfig) -> bool:
    """Return whether the docstring audit covers *state*.

    Parameters
    ----------
    state : SymbolState
        The symbol under consideration.
    config : PyqtestConfig
        Project configuration; ``jev_require_jsdoc`` decides the TypeScript case.

    Returns
    -------
    bool
        ``True`` for every Python symbol and every documented TypeScript symbol.
        An undocumented TypeScript symbol is audited, and fails at level 0, only
        when ``jev_require_jsdoc`` is set. Otherwise the docstring-coverage gate
        (all symbols, per directory) and the TSDoc gate (exports, per file) own
        missing JSDoc, since this audit has no ratchet of its own.
    """
    return state.has_docstring or _is_python(state) or config.jev_require_jsdoc


def _evaluate_symbol(level: float, min_score: float) -> bool:
    """Return whether an expected level clears the configured minimum.

    Parameters
    ----------
    level : float
        The expected 0-5 level returned by Jev, or
        :data:`_LEVEL_NO_DOCTRING` for a symbol with no docstring. Fractional
        values arise because the API reports an expected value, not an
        argmax, so a level of 2.9 can be a docstring the model is 90% sure
        is a 3 and 10% sure is a 2.
    min_score : float
        Minimum passing level from the baseline envelope.

    Returns
    -------
    bool
        ``True`` when the docstring passes. Higher is better, so the
        comparison is ``>=``.
    """
    return level >= min_score


_parse_grade = partial(parse_grade, question_id=_SCORE_QUESTION_ID, n_levels=len(_SCORE_LEVELS))


_read_threshold = partial(read_threshold, max_level=_MAX_LEVEL)


def _read_min_score(data: object) -> float:
    """Read the default minimum passing level, falling back to the default.

    Parameters
    ----------
    data : object
        Baseline payload; untrusted shape.

    Returns
    -------
    float
        The ``min_score`` value from the envelope.
    """
    return _read_threshold(data, _MIN_SCORE_KEY, DEFAULT_MIN_SCORE)


def _min_score_for(state: SymbolState, data: object) -> float:
    """Return the bar that applies to *state* given a baseline payload.

    Parameters
    ----------
    state : SymbolState
        The symbol being graded.
    data : object
        Baseline payload; untrusted shape.

    Returns
    -------
    float
        ``test_min_score`` for test code, otherwise ``min_score``.
    """
    # The Test* convention is pytest's: a TS component named TestimonialCard
    # is library code, and TS test files are never extracted at all.
    if _is_python(state) and is_test_symbol(state.symbol):
        return _read_threshold(data, _TEST_MIN_SCORE_KEY, DEFAULT_TEST_MIN_SCORE)
    return _read_threshold(data, _MIN_SCORE_KEY, DEFAULT_MIN_SCORE)


def _format_symbol_failure(state: SymbolState, grade: Grade, min_score: float) -> str:
    """Render one symbol's below-the-bar line with its expected rubric level.

    Parameters
    ----------
    state : SymbolState
        The symbol scoring below its bar.
    grade : Grade
        The expected 0-5 level awarded by Jev (usually fractional) and the
        model's confidence in it.
    min_score : float
        The minimum passing level.

    Returns
    -------
    str
        A single ``file:line symbol(kind) — level X/5, confidence C
        (need M): text`` line; the confidence part is omitted when unknown.
    """
    summary = grade_summary(grade, _SCORE_LEVELS, f"{min_score:g}")
    return f"{state.file_key}:{state.lineno} {state.symbol}({state.kind}) — {summary}"


def _questions_for(state: SymbolState) -> dict[str, dict[str, object]]:
    """Return the rubric question for the language of one symbol.

    Parameters
    ----------
    state : SymbolState
        The symbol to grade.

    Returns
    -------
    dict[str, dict[str, object]]
        The Python or the TypeScript question payload.
    """
    return _QUESTIONS if _is_python(state) else _QUESTIONS_TS


def symbol_grade(state: SymbolState, *, api_key: str | None, conn: Connection) -> Grade | None:
    """Return the 0-5 rubric level of one symbol and its confidence.

    Parameters
    ----------
    state : SymbolState
        The symbol to grade.
    api_key : str | None
        OpenRouter key, or ``None`` to read cached responses only.
    conn : Connection
        Shared Jev response cache connection.

    Returns
    -------
    Grade | None
        ``(level, confidence)`` from cache or the API; ``(0.0, None)`` for a
        symbol with no docstring, which never reaches the API; ``None`` when
        no valid grade is available.
    """
    if not state.has_docstring:
        return _LEVEL_NO_DOCTRING, None
    return ask_jev(state, _questions_for(state), parse=_parse_grade, api_key=api_key, conn=conn)


def grading_model(state: SymbolState, conn: Connection) -> str | None:
    """Return the model behind a grade from :func:`symbol_grade`.

    Parameters
    ----------
    state : SymbolState
        The graded symbol.
    conn : Connection
        Shared Jev response cache connection.

    Returns
    -------
    str | None
        The model's name, or ``None`` when no model graded the symbol: it has
        no docstring or no stored grade.
    """
    return stored_model(state, _questions_for(state), conn) if state.has_docstring else None


def is_failing(grade: Grade, min_score: float) -> bool:
    """Return whether a grade fails the gate at *min_score*.

    Parameters
    ----------
    grade : Grade
        ``(level, confidence)`` of one symbol.
    min_score : float
        The bar that applies to the symbol.

    Returns
    -------
    bool
        ``True`` when the level is below the bar and the confidence is not
        low enough to excuse it.
    """
    level, confidence = grade
    return not _evaluate_symbol(level, min_score) and not is_low_confidence(confidence)


# Public re-export for tools that apply the gate's own thresholds.
min_score_for = _min_score_for


def _docstring_failure_line(state: SymbolState, grade: Grade, baseline_data: object) -> str | None:
    """Render a docstring grade below the bar for its symbol type.

    Parameters
    ----------
    state : SymbolState
        Graded function or class.
    grade : Grade
        ``(level, confidence)`` of the symbol.
    baseline_data : object
        Baseline payload containing the library and test thresholds.

    Returns
    -------
    str | None
        The report line, or ``None`` when the level clears the bar.
    """
    min_score = _min_score_for(state, baseline_data)
    if _evaluate_symbol(grade[0], min_score):
        return None
    return _format_symbol_failure(state, grade, min_score)


def _docstring_bar_text(baseline_data: object) -> tuple[str, str]:
    """Describe a miss of the docstring audit's library and test bars.

    Parameters
    ----------
    baseline_data : object
        Baseline payload containing the library and test thresholds.

    Returns
    -------
    tuple[str, str]
        The miss description and the note naming both bars.
    """
    base_min = _read_min_score(baseline_data)
    test_min = _read_threshold(baseline_data, _TEST_MIN_SCORE_KEY, DEFAULT_TEST_MIN_SCORE)
    return (
        "below the minimum",
        f", need level {base_min:g} for library code and {test_min:g} for tests",
    )


_AUDIT = AuditSpec(
    label="Jev docstring audit",
    baseline_filename=BASELINE_FILENAME,
    baseline_kind="jev_docstring_audit",
    default_thresholds={
        _MIN_SCORE_KEY: DEFAULT_MIN_SCORE,
        _TEST_MIN_SCORE_KEY: DEFAULT_TEST_MIN_SCORE,
    },
    symbol_kinds=frozenset({"function", "class"}),
    empty_message="No auditable functions or classes found",
    include=_is_audited,
    grade=symbol_grade,
    failure_line=_docstring_failure_line,
    bar_text=_docstring_bar_text,
    failure_verb="scored ",
    failure_footer=(
        f" Adjust {_MIN_SCORE_KEY!r} / {_TEST_MIN_SCORE_KEY!r} in "
        f"{BASELINE_FILENAME} to change the bars."
    ),
)


class TestJevDocstringAudit:
    """Jev-judged docstring quality on a 0-5 rubric (consumer check)."""

    @staticmethod
    @pytest.mark.jev
    def test_jev_docstring_audit(
        pykissembed_paths: list[Path],
        *,
        update_baselines: bool,
        cached_only: bool,
    ) -> None:
        """Audit function and class docstrings against the 0-5 rubric.

        An absent docstring receives level zero locally. Documented symbols
        use Jev grades, with a separate minimum for pytest-style classes. A
        grade below its minimum fails the test unless its confidence is at
        most ``LOW_CONFIDENCE``; those are reported in a warning instead.

        Parameters
        ----------
        pykissembed_paths : list[Path]
            Source directories whose functions and classes are audited.
        update_baselines : bool
            Save the default library and test docstring thresholds, then skip grading.
        cached_only : bool
            Use stored Jev decisions without requesting grades for cache misses.
        """
        run_audit(
            _AUDIT,
            pykissembed_paths,
            get_config,
            update_baselines=update_baselines,
            cached_only=cached_only,
        )
