"""Focused tests for the Jev-backed docstring audit check (mocked transport)."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import requests

from pykissembed import jev
from pykissembed._typed_json import is_json_list, is_json_object
from pykissembed.checks import jev_docstring_audit
from pykissembed.config import LANGUAGE_SUFFIXES, PyqtestConfig, reset_config_cache

if TYPE_CHECKING:
    from pathlib import Path

# The rubric uses the API's 0-indexed levels directly.
_PASS_LEVEL = 5
_MIN_SCORE = 3


def _answers_response(level: int = _PASS_LEVEL, confidence: float = 1) -> dict[str, object]:
    """Build a Decisions API body for a rubric *level*.

    Parameters
    ----------
    level : int
        0-indexed rubric level to simulate.
    confidence : float
        Confidence the canned answer reports.

    Returns
    -------
    dict[str, object]
        A well-formed ``score`` answer payload.
    """
    return {
        "answers": {
            "docstring_score": {
                "type": "score",
                "score": level,
                "legend": {
                    str(i): text
                    for i, text in enumerate(jev_docstring_audit._SCORE_LEVELS)  # ruff:ignore[private-member-access]
                },
                "probabilities": {str(i): (1.0 if i == level else 0.0) for i in range(6)},
                "confidence": confidence,
            },
        },
    }


class _Response:
    """Minimal Decisions API response double."""

    def __init__(self, payload: object, status_code: int = 200) -> None:
        self.payload: object = payload
        self.status_code: int = status_code

    def raise_for_status(self) -> None:
        """Model a successful HTTP status.

        Raises
        ------
        requests.exceptions.HTTPError
            When the canned status code is 4xx or 5xx.
        """
        if self.status_code < 400:
            return
        response = requests.Response()
        response.status_code = self.status_code
        raise requests.exceptions.HTTPError(response=response)

    def json(self) -> object:
        """Return the canned payload.

        Returns
        -------
        object
            The canned Decisions API body.
        """
        return self.payload


def _post_returning(payload: dict[str, object]) -> object:
    """Return a ``requests.post`` double that always yields *payload*.

    Parameters
    ----------
    payload : dict[str, object]
        Canned Decisions API body.

    Returns
    -------
    object
        A callable suitable for monkeypatching ``requests.post``.
    """

    def post(*_args: object, **_kwargs: object) -> _Response:
        return _Response(payload)

    return post


def _no_sleep(_seconds: float) -> None:
    """Replace ``time.sleep`` so that retries do not wait.

    Parameters
    ----------
    _seconds : float
        Ignored delay.
    """


def _parse_docstring_score(payload: object) -> float | None:
    """Read the docstring rubric level from a Jev answer.

    Returns
    -------
    float | None
        The 0-5 level, or ``None`` for a malformed answer.
    """
    grade = jev_docstring_audit._parse_grade(payload)  # ruff:ignore[private-member-access]
    return None if grade is None else grade[0]


def _write_module(path: Path, name: str = "module.py") -> Path:
    """Write a documented function module under *path*.

    Parameters
    ----------
    path : Path
        Directory receiving the module.
    name : str
        Module filename.

    Returns
    -------
    Path
        The written module path.
    """
    module = path / name
    _ = module.write_text(
        (
            '"""Module docstring."""\n\n\ndef greet(name: str) -> str:\n'
            '    """Greet someone.\n\n    Parameters\n    ----------\n'
            "    name : str\n        Who to greet.\n\n    Returns\n    -------\n"
            '    str\n        Greeting.\n    """\n    # Explain the greeting choice.\n'
            '    return "hello " + name\n'
        ),
        encoding="utf-8",
    )
    return module


def _run_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the Jev audit check against a single documented module.

    Parameters
    ----------
    tmp_path : Path
        Test workspace root.
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    """
    src = tmp_path / "src"
    src.mkdir()
    _ = _write_module(src)
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    reset_config_cache()
    monkeypatch.setattr(jev_docstring_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)
    jev_docstring_audit.TestJevDocstringAudit.test_jev_docstring_audit(
        [src],
        update_baselines=False,
        cached_only=False,
    )


def _run_typescript_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, require_jsdoc: bool
) -> list[str]:
    """Run the audit on one documented and one undocumented TS function.

    Parameters
    ----------
    tmp_path : Path
        Test workspace root.
    monkeypatch : pytest.MonkeyPatch
        Pytest monkeypatch fixture.
    require_jsdoc : bool
        The ``jev_require_jsdoc`` setting under test.

    Returns
    -------
    list[str]
        Symbols sent to Jev; the audit's failure propagates as an exception.
    """
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "a.ts").write_text(
        (
            "/** Doubles a number. */\nexport function twice(x: number) { return 2 * x; }\n\n"
            "export function bare() { return 1; }\n"
        ),
        encoding="utf-8",
    )
    config = PyqtestConfig(
        paths=["src"], languages=["typescript"], jev_require_jsdoc=require_jsdoc, root=tmp_path
    )
    reset_config_cache()
    monkeypatch.setattr(jev_docstring_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    sent: list[str] = []

    def post(*_args: object, json: dict[str, dict[str, str]], **_kwargs: object) -> _Response:
        sent.append(json["state"]["symbol"])
        return _Response(_answers_response(_PASS_LEVEL))

    monkeypatch.setattr(requests, "post", post)
    jev_docstring_audit.TestJevDocstringAudit.test_jev_docstring_audit(
        [src], update_baselines=False, cached_only=False
    )
    return sent


def test_undocumented_typescript_symbols_are_skipped_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing JSDoc is left to the coverage and TSDoc gates; the rest is graded."""
    assert _run_typescript_audit(tmp_path, monkeypatch, require_jsdoc=False) == ["twice"]


def test_require_jsdoc_fails_undocumented_typescript_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With ``jev_require_jsdoc`` a missing JSDoc is level 0, as a missing docstring is."""
    with pytest.raises(pytest.fail.Exception) as failure:
        _ = _run_typescript_audit(tmp_path, monkeypatch, require_jsdoc=True)
    message = str(failure.value)
    assert "src/a.ts:4 bare(function) — level 0.00/5" in message
    assert "twice" not in message


def test_failure_header_names_bars_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure message opens with the audit's exact summary line."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(1)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    with pytest.raises(pytest.fail.Exception) as failure:
        _run_check(tmp_path, monkeypatch)

    prefix, summary = str(failure.value).splitlines()[0].split(" symbol(s) ", maxsplit=1)
    assert prefix.startswith("Jev docstring audit: ")
    assert summary == (
        f"scored below the minimum (0 ungraded; model {jev.JEV_MODELS_LABEL}, "
        "need level 3 for library code and 2.5 for tests). "
        "Adjust 'min_score' / 'test_min_score' in jev_docstring_audit.json "
        "to change the bars."
    )


def test_perfect_score_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A level-5 score clears the default minimum without failure."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(_PASS_LEVEL)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    _run_check(tmp_path, monkeypatch)


def test_minor_issues_score_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 4 (one or two very minor EIOD) is the intended pass band."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(4)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    _run_check(tmp_path, monkeypatch)


def test_important_errors_fail_with_level_in_message(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 2 fails and the message names the level and the required bar."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(2)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    with pytest.raises(pytest.fail.Exception) as exc_info:
        _run_check(tmp_path, monkeypatch)

    message = str(exc_info.value)
    assert "level 2.00/5, confidence 1.00" in message
    assert "need 3" in message
    assert "Moderate Errors" in message


def test_level_three_passes_at_the_minimum(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 3 clears the bar, so the pass band is 3-5 inclusive."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(3)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    _run_check(tmp_path, monkeypatch)


def test_level_two_is_the_first_failing_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Level 2 is one below the bar and therefore the first failure."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(2)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    with pytest.raises(pytest.fail.Exception) as exc_info:
        _run_check(tmp_path, monkeypatch)

    assert "level 2.00/5" in str(exc_info.value)


@pytest.mark.parametrize("confidence", [0.2, 0.1, 0.0])
def test_low_confidence_failure_passes_with_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    confidence: float,
) -> None:
    """A below-the-bar grade at confidence <= 0.2 warns instead of failing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(1, confidence)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    with pytest.warns(UserWarning, match="low confidence") as record:
        _run_check(tmp_path, monkeypatch)

    assert "greet(function) — level 1.00/5" in str(record[0].message)


def test_confidence_just_above_the_cutoff_still_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only confidence at or below 0.2 excuses a failing grade."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(_answers_response(1, 0.21)))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    with pytest.raises(pytest.fail.Exception, match=r"confidence 0\.21"):
        _run_check(tmp_path, monkeypatch)


def test_missing_confidence_never_excuses_a_failure() -> None:
    """An answer without a confidence is graded on its level alone."""
    payload = {"answers": {"docstring_score": {"score": 1}}}

    grade = jev_docstring_audit._parse_grade(payload)  # ruff:ignore[private-member-access]

    assert grade == (1.0, None)
    assert grade is not None
    assert jev_docstring_audit.is_failing(grade, _MIN_SCORE) is True


def test_missing_docstring_short_circuits_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Undocumented symbols fail locally without any Jev call."""
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "module.py").write_text("def bare():\n    return 1\n", encoding="utf-8")
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    reset_config_cache()
    monkeypatch.setattr(jev_docstring_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")

    def _boom(*_args: object, **_kwargs: object) -> object:
        msg = "network must not be used for missing docstrings"
        raise AssertionError(msg)

    monkeypatch.setattr(requests, "post", _boom)

    with pytest.raises(pytest.fail.Exception) as exc_info:
        jev_docstring_audit.TestJevDocstringAudit.test_jev_docstring_audit(
            [src],
            update_baselines=False,
            cached_only=False,
        )

    message = str(exc_info.value)
    assert "level 0.00/5" in message
    assert "confidence" not in message
    assert "No docstring at all" in message


def test_missing_api_key_skips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No key in env or .env skips instead of failing."""
    src = tmp_path / "src"
    src.mkdir()
    _ = _write_module(src)
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    reset_config_cache()
    monkeypatch.setattr(jev_docstring_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(pytest.skip.Exception, match="OPENROUTER_API_KEY"):
        jev_docstring_audit.TestJevDocstringAudit.test_jev_docstring_audit(
            [src],
            update_baselines=False,
            cached_only=False,
        )


def test_malformed_answers_are_skipped_not_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed Jev reply skips the symbol instead of failing the gate."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning({"answers": {}}))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    # The reply is unparseable, so the symbol is never graded: the gate must
    # neither fail nor skip the run, but it does warn that it graded nothing.
    with pytest.warns(UserWarning, match="ungraded"):
        _run_check(tmp_path, monkeypatch)


def test_overload_stubs_are_excluded_from_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overload stubs never reach the Jev transport."""
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "module.py").write_text(
        "from typing import overload\n\n\n@overload\ndef f(x: int) -> int:\n    ...\n",
        encoding="utf-8",
    )
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    reset_config_cache()
    monkeypatch.setattr(jev_docstring_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)

    states = jev._extract_symbol_states(  # ruff:ignore[private-member-access]
        src, root=tmp_path
    )

    assert states == []


def test_test_directories_are_excluded_from_state(tmp_path: Path) -> None:
    """Code under ``tests/`` or ``test/`` is never audited."""
    for name in ("tests", "test", "pkg"):
        (tmp_path / name).mkdir()
        _ = (tmp_path / name / "m.py").write_text("def f():\n    pass\n", encoding="utf-8")

    states = jev.extract_symbol_states(tmp_path, root=tmp_path)

    assert [state.file_key for state in states] == ["pkg/m.py"]


def test_typescript_states_carry_their_jsdoc(tmp_path: Path) -> None:
    """A TS symbol's state starts with its JSDoc; TS test files are skipped."""
    (tmp_path / "__tests__").mkdir()
    _ = (tmp_path / "a.ts").write_text(
        (
            "/** Doubles a number. */\nexport function twice(x: number) { return 2 * x; }\n\n"
            "export function bare() { return 1; }\n"
        ),
        encoding="utf-8",
    )
    _ = (tmp_path / "a.test.ts").write_text("export function t() {}\n", encoding="utf-8")
    _ = (tmp_path / "__tests__" / "b.ts").write_text("export function u() {}\n", encoding="utf-8")

    states = jev.extract_symbol_states(
        tmp_path, root=tmp_path, suffixes=LANGUAGE_SUFFIXES["typescript"]
    )

    assert [(s.file_key, s.symbol, s.lineno, s.has_docstring) for s in states] == [
        ("a.ts", "twice", 2, True),
        ("a.ts", "bare", 4, False),
    ]
    assert states[0].source.startswith("/** Doubles a number. */\nfunction twice")
    # The default stays Python-only, so docfix and old callers never see TS.
    assert jev.extract_symbol_states(tmp_path, root=tmp_path) == []


def test_typescript_symbols_get_the_tsdoc_rubric_and_library_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rubric follows the file's language; ``Test*`` names in TS are library code."""
    asked: list[dict[str, dict[str, object]]] = []

    def fake_ask(
        _state: jev.SymbolState, questions: dict[str, dict[str, object]], **_kwargs: object
    ) -> jev.Grade:
        asked.append(questions)
        return (5.0, 1.0)

    monkeypatch.setattr(jev_docstring_audit, "ask_jev", fake_ask)
    states = [
        jev.SymbolState(
            file_key=name,
            symbol="TestimonialCard",
            kind="function",
            lineno=1,
            source="",
            has_docstring=True,
        )
        for name in ("pkg/a.py", "src/a.tsx")
    ]
    with closing(sqlite3.connect(":memory:")) as conn:
        for state in states:
            _ = jev_docstring_audit.symbol_grade(state, api_key=None, conn=conn)

    python_rubric, ts_rubric = (q["docstring_score"]["instructions"] for q in asked)
    assert isinstance(python_rubric, str)
    assert isinstance(ts_rubric, str)
    assert "NumPy" in python_rubric
    assert "TSDoc" in ts_rubric
    assert "NumPy" not in ts_rubric
    assert asked[0]["docstring_score"]["criteria"] == asked[1]["docstring_score"]["criteria"]
    python_bar, ts_bar = (jev_docstring_audit.min_score_for(state, {}) for state in states)
    assert python_bar == pytest.approx(jev_docstring_audit.DEFAULT_TEST_MIN_SCORE)
    assert ts_bar == pytest.approx(jev_docstring_audit.DEFAULT_MIN_SCORE)


def test_request_targets_decisions_api_with_score_question(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The transport posts one `score` question carrying the 6-level rubric."""
    calls: list[dict[str, object]] = []

    def fake_post(
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
    ) -> _Response:
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _Response(_answers_response(_PASS_LEVEL))

    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    _run_check(tmp_path, monkeypatch)

    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://openrouter.ai/api/alpha/decisions"
    body = call["json"]
    assert is_json_object(body)
    assert body["model"] == jev.JEV_MODEL
    state = body["state"]
    assert isinstance(state, dict)
    assert "source" in state
    assert "lineno" not in state
    questions = body["questions"]
    assert is_json_object(questions)
    assert set(questions) == {"docstring_score"}
    question = questions["docstring_score"]
    assert is_json_object(question)
    assert question["type"] == "score"
    # `score` questions take criteria as an ordered list, not a dict.
    criteria = question["criteria"]
    assert is_json_list(criteria)
    assert len(criteria) == 6
    headers = call["headers"]
    assert isinstance(headers, dict)
    assert headers["Authorization"] == "Bearer openrouter-test-key-long-enough"


def test_parse_score_answer_is_the_level() -> None:
    """The API's 0-indexed score is the rubric level, unshifted."""
    parse = _parse_docstring_score

    for level in range(6):
        assert parse(_answers_response(level)) == pytest.approx(float(level))

    assert parse(None) is None
    assert parse({"answers": {}}) is None
    assert parse({"answers": {"docstring_score": {"type": "score"}}}) is None
    assert parse({"answers": {"docstring_score": {"score": True}}}) is None
    assert parse({"answers": {"docstring_score": {"score": "3"}}}) is None
    assert parse({"answers": {"docstring_score": {"score": -1}}}) is None
    assert parse({"answers": {"docstring_score": {"score": 99}}}) is None


def test_parse_score_accepts_fractional_expected_values() -> None:
    """The score is the expected value of the distribution, not the argmax.

    A reply of ``{0: 0, 1: 0.10, 2: 0.30, 3: 0.60, 4: 0, 5: 0}`` has the
    wire score ``0*0 + 1*0.1 + 2*0.3 + 3*0.6 == 2.5``, which is a level 2.5
    -- not a level 2 or a level 3.
    """
    parse = _parse_docstring_score

    assert parse({"answers": {"docstring_score": {"score": 2.5}}}) == pytest.approx(2.5)
    # The documented example: probabilities {"0":0,"1":0,"2":1} with score 1.99.
    assert parse({"answers": {"docstring_score": {"score": 1.99}}}) == pytest.approx(1.99)
    # A whole-number score is still accepted, so an argmax-style reply works.
    assert parse({"answers": {"docstring_score": {"score": 5}}}) == pytest.approx(5.0)


def test_fractional_level_decides_pass_and_fail_at_the_boundary() -> None:
    """The bar is inclusive, so 3.0 passes and 2.99 fails."""
    evaluate = jev_docstring_audit._evaluate_symbol  # ruff:ignore[private-member-access]

    assert evaluate(3.0, 3.0) is True
    assert evaluate(2.99, 3.0) is False
    assert evaluate(3.01, 3.0) is True


def test_out_of_range_score_is_skipped_not_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A score outside the rubric is treated as malformed, not a failure."""
    payload = _answers_response(_PASS_LEVEL)
    answers = payload["answers"]
    assert is_json_object(answers)
    entry = answers["docstring_score"]
    assert isinstance(entry, dict)
    entry["score"] = 99

    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")
    monkeypatch.setattr(requests, "post", _post_returning(payload))
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=_no_sleep))

    # A score of 99 is outside the 0-5 wire range, so it is rejected as
    # malformed and the symbol goes ungraded rather than failing the gate.
    with pytest.warns(UserWarning, match="ungraded"):
        _run_check(tmp_path, monkeypatch)


def test_evaluate_symbol_passes_at_or_above_minimum() -> None:
    """Higher is better, so the bar is inclusive at ``min_score``."""
    evaluate = jev_docstring_audit._evaluate_symbol  # ruff:ignore[private-member-access]

    assert evaluate(5, _MIN_SCORE) is True
    assert evaluate(4, _MIN_SCORE) is True
    assert evaluate(3, _MIN_SCORE) is True
    assert evaluate(2, _MIN_SCORE) is False
    assert evaluate(0, _MIN_SCORE) is False
    # A stricter bar rejects the level-3 band entirely.
    assert evaluate(3, 4) is False


def test_read_min_score_defaults_and_clamps() -> None:
    """A missing, mistyped, or out-of-range value falls back or clamps."""
    read = jev_docstring_audit._read_min_score  # ruff:ignore[private-member-access]

    assert read({}) == 3
    assert read(None) == 3
    assert read({"min_score": 4}) == 4
    assert read({"min_score": -1}) == 0
    assert read({"min_score": 99}) == 5
    assert read({"min_score": True}) == 3
    assert read({"min_score": "4"}) == 3


def test_test_symbol_detection_matches_test_prefix_only() -> None:
    """Test code is detected by the pytest ``Test*`` class-name convention."""
    is_test = jev_docstring_audit.is_test_symbol

    assert is_test("TestLineCount") is True
    assert is_test("Test") is True
    assert is_test("TestWrapperProliferation") is True
    assert is_test("check") is False
    assert is_test("test_something") is False
    # Prefix match, not substring: a name merely containing "Test" is library code.
    assert is_test("Testify") is True
    assert is_test("latest") is False


def test_test_bar_is_reduced_below_the_library_bar() -> None:
    """Test code is held to the lower, deliberately relaxed bar.

    Raising it to 3.5 was measured and failed two verified-conformant test
    classes, so the bar sits below DEFAULT_MIN_SCORE instead.
    """
    assert jev_docstring_audit.DEFAULT_TEST_MIN_SCORE < jev_docstring_audit.DEFAULT_MIN_SCORE


def test_min_score_for_selects_the_test_bar_by_name() -> None:
    """Each symbol gets the bar that matches its category."""
    min_for = jev_docstring_audit._min_score_for  # ruff:ignore[private-member-access]

    lib = jev.SymbolState(
        file_key="pykissembed/cli.py",
        symbol="check",
        kind="function",
        lineno=1,
        source="",
        has_docstring=True,
    )
    tst = jev.SymbolState(
        file_key="pykissembed/checks/code_complexity.py",
        symbol="TestLineCount",
        kind="class",
        lineno=1,
        source="",
        has_docstring=True,
    )

    assert min_for(lib, {}) == pytest.approx(jev_docstring_audit.DEFAULT_MIN_SCORE)
    assert min_for(tst, {}) == pytest.approx(jev_docstring_audit.DEFAULT_TEST_MIN_SCORE)
    # The envelope overrides both, per category.
    data = {"min_score": 4.0, "test_min_score": 2.5}
    assert min_for(lib, data) == pytest.approx(4.0)
    assert min_for(tst, data) == pytest.approx(2.5)
    # A malformed override falls back to that category's own default.
    assert min_for(lib, {"min_score": "x"}) == pytest.approx(jev_docstring_audit.DEFAULT_MIN_SCORE)
    assert min_for(tst, {"test_min_score": "x"}) == pytest.approx(
        jev_docstring_audit.DEFAULT_TEST_MIN_SCORE
    )


def test_rubric_is_monotone_in_severity() -> None:
    """The ladder is contiguous: every severity count maps to one level."""
    levels = jev_docstring_audit._SCORE_LEVELS  # ruff:ignore[private-member-access]

    assert len(levels) == 6
    # Level 0 covers both "no docstring" and the worst severity count.
    assert "No docstring at all" in levels[0]
    assert "2 Major" in levels[0]
    # Each level from 1 up names the count of defects that produces it.
    assert "1 Major" in levels[1]
    assert "3 or more Moderate" in levels[1]
    assert "1 or 2 Moderate" in levels[2]
    assert "3 or more Minor" in levels[3]
    assert "1 or 2 Minor" in levels[4]
    assert "no Errors, Inaccuracies, Omissions or Deviations" in levels[5]
    # Level 5 keeps the escape hatch for comment-free code.
    assert "fully accurate" in levels[5]


def test_guidance_uses_the_three_tier_severity_scale() -> None:
    """Instructions define 0-3 severity and the Minor/Moderate/Major terms."""
    instructions = jev_docstring_audit._INSTRUCTIONS  # ruff:ignore[private-member-access]

    for tier in ("0 - No violation", "1 - Minor", "2 - Moderate", "3 - Major"):
        assert tier in instructions
    assert "Treat the code as the source of truth" in instructions


def test_guidance_states_entry_syntax_rules() -> None:
    """Return/yield types required, parameter types optional, stars preserved."""
    instructions = jev_docstring_audit._INSTRUCTIONS  # ruff:ignore[private-member-access]

    assert "the name is required but the type is optional" in instructions
    assert "the type IS required, but the name is" in instructions
    assert "`*args` and `**kwargs`" in instructions


def test_guidance_forbids_upgrading_recommendations_to_requirements() -> None:
    """Optional content must neither lower the score nor block compliance."""
    instructions = jev_docstring_audit._INSTRUCTIONS  # ruff:ignore[private-member-access]

    assert "Do not convert recommendations into requirements" in instructions
    assert "never lower the score" in instructions
    assert "Absent optional content is never a violation" in instructions
    assert "never prevent a fully compliant verdict" in instructions


def test_guidance_requires_present_optional_content_to_be_correct() -> None:
    """Optionality permits omission but does not excuse wrong content."""
    instructions = jev_docstring_audit._INSTRUCTIONS  # ruff:ignore[private-member-access]

    assert "Validate optional content when it is present" in instructions
    assert "does not excuse incorrect content" in instructions


def test_guidance_lists_required_and_optional_sections() -> None:
    """Required and optional sections are both spelled out."""
    instructions = jev_docstring_audit._INSTRUCTIONS  # ruff:ignore[private-member-access]

    for section in (
        "`Parameters`",
        "`Returns`",
        "`Yields`",
        "`Receives`",
        "`Raises`",
        "`Examples`",
        ".. deprecated::",
    ):
        assert section in instructions
    assert "Exclude implicit self/cls" in instructions
