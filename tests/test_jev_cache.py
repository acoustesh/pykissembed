"""Response-cache behavior for the shared Jev transport and consumer checks."""

from __future__ import annotations

import io
import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import requests

from pykissembed import jev
from pykissembed.checks import jev_comment_audit
from pykissembed.config import PyqtestConfig

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Callable
    from pathlib import Path

_MAIN = jev.JEV_MODEL
_FALLBACK = jev.JEV_FALLBACK_MODEL
_QUESTIONS: dict[str, dict[str, object]] = {"score": {"type": "score", "criteria": ["bad", "good"]}}


class _Response:
    """Minimal Decisions response with a configurable decoded body."""

    def __init__(self, payload: object) -> None:
        self.payload: object = payload

    def json(self) -> object:
        """Return the canned response body.

        Returns
        -------
        object
            Decoded response.
        """
        return self.payload


def _http_response(status_code: int, body: bytes) -> requests.Response:
    """Build a real response, so its status and body are read by requests itself.

    Returns
    -------
    requests.Response
        Response with the given status and undecoded body.
    """
    response = requests.Response()
    response.status_code = status_code
    response.raw = io.BytesIO(body)
    return response


class _Transport:
    """``requests.post`` double that gives each outcome once and records the requests."""

    def __init__(self, *outcomes: object) -> None:
        self.outcomes: list[object] = list(outcomes)
        self.models: list[object] = []
        self.questions: list[dict[str, object]] = []

    def __call__(
        self, _url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float
    ) -> object:
        """Record the request, then raise or return the next outcome.

        Returns
        -------
        object
            The next reply; running out of outcomes fails the test.
        """
        assert headers["Authorization"].startswith("Bearer ")
        assert timeout == jev.REQUEST_TIMEOUT
        self.models.append(json["model"])
        self.questions.append({key: value for key, value in json.items() if key != "model"})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _scored() -> _Response:
    """Build a usable reply.

    Returns
    -------
    _Response
        Reply scoring the test question 1.
    """
    return _Response({"answers": {"score": {"score": 1}}})


def _unusable() -> _Response:
    """Build a reply without a score.

    Returns
    -------
    _Response
        Reply that no parser accepts.
    """
    return _Response({"answers": {}})


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the pauses between attempts instead of waiting.

    Returns
    -------
    list[float]
        Seconds the client asked to wait, in order.
    """
    recorded: list[float] = []
    monkeypatch.setattr(jev, "time", SimpleNamespace(sleep=recorded.append))
    return recorded


def _miss_reason(tmp_path: Path, *, api_key: str | None = "test-key") -> str:
    """Ask for one grade that cannot be given.

    Returns
    -------
    str
        The reason reported for the missing grade.
    """
    with (
        closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn,
        pytest.raises(jev.UngradedError) as exc_info,
    ):
        _ = jev.require_grade(
            _state(),
            _QUESTIONS,
            parse=lambda payload: jev.parse_score(payload, "score", 2),
            api_key=api_key,
            conn=conn,
        )
    return str(exc_info.value)


def _state(source: str = "def f():\n    return 1\n", *, lineno: int = 1) -> jev.SymbolState:
    """Build one symbol for cache tests.

    Returns
    -------
    jev.SymbolState
        Source state with a configurable line number.
    """
    return jev.SymbolState(
        file_key="src/module.py",
        symbol="f",
        kind="function",
        lineno=lineno,
        source=source,
        has_docstring=False,
    )


def _ask(
    conn: sqlite3.Connection,
    state: jev.SymbolState,
    *,
    questions: dict[str, dict[str, object]] = _QUESTIONS,
    api_key: str | None = "test-key",
) -> float | None:
    """Ask Jev using the test score question.

    Returns
    -------
    float | None
        Zero-based score when valid.
    """
    return jev.ask_jev(
        state,
        questions,
        parse=lambda payload: jev.parse_score(payload, "score", 2),
        api_key=api_key,
        conn=conn,
    )


def _row_count(conn: sqlite3.Connection) -> int:
    """Count stored responses.

    Returns
    -------
    int
        Number of cache rows.
    """
    row: tuple[int] | None = next(conn.execute("SELECT count(*) FROM jev_responses"), None)
    assert row is not None
    return int(row[0])


def _failed_reply(status_code: int, error_code: int) -> Callable[[], object]:
    """Build a factory of failed replies, because a real body is read only once.

    Returns
    -------
    Callable[[], object]
        Makes a reply with the given status and OpenRouter error code.
    """
    body = json.dumps({"error": {"code": error_code, "message": "failed"}}).encode()
    return lambda: _http_response(status_code, body)


@pytest.mark.parametrize(
    ("failure", "retry"),
    [
        (_failed_reply(429, 429), True),
        (_failed_reply(503, 503), True),
        (_failed_reply(408, 408), True),
        (_failed_reply(200, 408), True),
        (requests.Timeout, True),
        (requests.ConnectionError, True),
        (requests.exceptions.ChunkedEncodingError, True),
        (_failed_reply(400, 400), False),
        (_failed_reply(404, 404), False),
        (requests.exceptions.InvalidURL, False),
    ],
    ids=[
        "rate-limit",
        "server-error",
        "api-timeout",
        "late-api-timeout",
        "timeout",
        "dropped-connection",
        "cut-off-reply",
        "bad-request",
        "unknown-model",
        "invalid-url",
    ],
)
def test_main_model_is_asked_again_only_when_that_may_help(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pauses: list[float],
    failure: Callable[[], object],
    *,
    retry: bool,
) -> None:
    """A temporary failure repeats the main model; a permanent one moves on at once."""
    transport = _Transport(failure(), _scored())
    monkeypatch.setattr(requests, "post", transport)
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) == 1
        assert _row_count(conn) == 1
    assert transport.models == [_MAIN, _MAIN if retry else _FALLBACK]
    assert pauses == ([1.0] if retry else [])


@pytest.mark.parametrize(
    "failures",
    [
        [requests.Timeout(), requests.Timeout(), requests.Timeout(), requests.Timeout()],
        [_unusable(), _unusable(), _unusable(), _unusable()],
        [_unusable(), requests.Timeout(), _unusable(), requests.Timeout()],
    ],
    ids=["timeouts", "unusable", "mixed"],
)
def test_fallback_is_asked_after_three_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pauses: list[float],
    failures: list[object],
) -> None:
    """The second model is asked once the first failed four times, whatever the mix."""
    transport = _Transport(*failures, _scored())
    monkeypatch.setattr(requests, "post", transport)
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) == 1
        # The transport is empty now, so a second request would fail the test.
        assert _ask(conn, _state()) == 1
        assert _ask(conn, _state(), api_key=None) == 1
        assert conn.execute("SELECT model FROM jev_responses").fetchall() == [(_FALLBACK,)]
    assert transport.models == [_MAIN, _MAIN, _MAIN, _MAIN, _FALLBACK]
    # Both models must judge the same source by the same rubric.
    assert (
        transport.questions == [{"state": jev.state_payload(_state()), "questions": _QUESTIONS}] * 5
    )
    assert pauses == [1.0, 2.0, 4.0]


def test_main_model_grade_is_stored_under_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pauses: list[float]
) -> None:
    """A grade from the last retry still belongs to the main model."""
    transport = _Transport(_unusable(), _unusable(), _unusable(), _scored())
    monkeypatch.setattr(requests, "post", transport)
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) == 1
        assert conn.execute("SELECT model FROM jev_responses").fetchall() == [(_MAIN,)]
    assert transport.models == [_MAIN] * 4
    assert pauses == [1.0, 2.0, 4.0]


def test_unchanged_state_hits_cache_and_source_or_comment_edits_miss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repeated state is free; code and comment changes each query again."""
    calls: list[dict[str, object]] = []

    def post(_url: str, **kwargs: object) -> _Response:
        calls.append(kwargs)
        return _Response({"answers": {"score": {"score": 1}}})

    monkeypatch.setattr(requests, "post", post)
    state = _state()
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, state) == 1
    # Reopening the database models a second pytest run, not just a second
    # lookup through the same connection.
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, state) == 1
        assert len(calls) == 1
        commented = replace(state, source="def f():\n    # explain\n    return 1\n")
        assert _ask(conn, commented) == 1
        changed = replace(commented, source="def f():\n    # explain\n    return 2\n")
        assert _ask(conn, changed) == 1
        assert len(calls) == 3
        assert _row_count(conn) == 3


def test_questions_and_model_invalidate_but_line_shift_does_not(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the sent state and model/question payload participate in the key."""
    calls = 0

    def post(_url: str, **_kwargs: object) -> _Response:
        nonlocal calls
        calls += 1
        return _Response({"answers": {"score": {"score": 1}}})

    monkeypatch.setattr(requests, "post", post)
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        state = _state()
        assert _ask(conn, state) == 1
        assert _ask(conn, replace(state, lineno=20)) == 1
        assert calls == 1
        questions: dict[str, dict[str, object]] = {
            "score": {"type": "score", "criteria": ["very bad", "good"]}
        }
        assert _ask(conn, state, questions=questions) == 1
        monkeypatch.setattr(jev, "JEV_MODEL", "typesafe/jev-next")
        assert _ask(conn, state, questions=questions) == 1
        assert calls == 3
        assert _row_count(conn) == 3


@pytest.mark.usefixtures("pauses")
def test_malformed_reply_is_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid score shapes are never stored, so each run asks both models again."""
    calls = 0

    def post(_url: str, **_kwargs: object) -> _Response:
        nonlocal calls
        calls += 1
        return _Response({"answers": {}})

    monkeypatch.setattr(requests, "post", post)
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) is None
        assert calls == 5
        assert _ask(conn, _state()) is None
        assert calls == 10
        assert _row_count(conn) == 0


@pytest.mark.usefixtures("pauses")
@pytest.mark.parametrize(
    ("status_code", "body", "attempts", "reason"),
    [
        (
            429,
            {"error": {"code": 429, "message": "Provider returned error"}},
            4,
            "OpenRouter error 429 (Too Many Requests): Provider returned error",
        ),
        (503, None, 4, "OpenRouter error 503 (Service Unavailable)"),
        (599, None, 4, "OpenRouter error 599"),
        (
            402,
            {"error": {"code": 402, "message": "Insufficient credits"}},
            1,
            "OpenRouter error 402 (Payment Required): Insufficient credits",
        ),
        (
            200,
            {"error": {"code": 502, "message": "Provider\n  disconnected"}},
            4,
            "OpenRouter error 502 (Bad Gateway): Provider disconnected",
        ),
        (
            200,
            {"error": {"code": 403, "message": "Flagged input"}},
            1,
            "OpenRouter error 403 (Forbidden): Flagged input",
        ),
        (
            200,
            {"error": {"message": "Model refused"}},
            4,
            "the answer has no usable score: Model refused",
        ),
        (
            200,
            {"error": {"code": "overloaded", "message": "Slow down"}},
            4,
            "the answer has no usable score: Slow down",
        ),
        (200, {"error": "slow down"}, 4, "the answer has no usable score"),
        (200, ["slow down"], 4, "the answer has no usable score"),
        (200, {"answers": {}}, 4, "the answer has no usable score"),
        (200, None, 4, "the answer has no usable score"),
    ],
    ids=[
        "rate-limit",
        "no-message",
        "unknown-status",
        "no-credits",
        "late-temporary-error",
        "late-permanent-error",
        "error-without-code",
        "text-code",
        "text-error",
        "list-body",
        "no-score",
        "not-json",
    ],
)
def test_missing_grade_names_its_cause(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    body: object,
    attempts: int,
    reason: str,
) -> None:
    """Each kind of failed reply is retried as it deserves and explained per model."""
    raw = b"<html>not json</html>" if body is None else json.dumps(body).encode()
    transport = _Transport(*(_http_response(status_code, raw) for _ in range(attempts + 1)))
    monkeypatch.setattr(requests, "post", transport)
    tried = f" (tried {attempts} times)" if attempts > 1 else ""
    assert _miss_reason(tmp_path) == f"{_MAIN}: {reason}{tried}; {_FALLBACK}: {reason}"
    assert transport.models == [_MAIN] * attempts + [_FALLBACK]


@pytest.mark.usefixtures("pauses")
def test_each_model_reports_its_own_last_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The report covers the last failure of both models, including timeouts."""
    transport = _Transport(
        _unusable(), _unusable(), _unusable(), requests.Timeout(), _http_response(404, b"")
    )
    monkeypatch.setattr(requests, "post", transport)
    assert _miss_reason(tmp_path) == (
        f"{_MAIN}: no reply within 60s (tried 4 times); "
        f"{_FALLBACK}: OpenRouter error 404 (Not Found)"
    )


def test_long_error_message_is_clipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider cannot flood the report with its error text."""
    body = json.dumps({"error": {"code": 400, "message": "x" * 5000}}).encode()
    monkeypatch.setattr(
        requests, "post", _Transport(_http_response(400, body), _http_response(400, body))
    )
    main, fallback = _miss_reason(tmp_path).split("; ")
    assert main.removeprefix(f"{_MAIN}: ") == fallback.removeprefix(f"{_FALLBACK}: ")
    assert len(main.removeprefix(f"{_MAIN}: ")) == 250


@pytest.mark.parametrize("padding", [0, 180, 190, 199])
def test_error_message_never_quotes_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, padding: int
) -> None:
    """A key echoed by the API is removed, even where the message is clipped."""
    message = "x" * padding + " Invalid key SECRET-openrouter-key"
    body = json.dumps({"error": {"code": 401, "message": message}}).encode()
    monkeypatch.setattr(
        requests, "post", _Transport(_http_response(401, body), _http_response(401, body))
    )
    reason = _miss_reason(tmp_path, api_key="SECRET-openrouter-key")
    assert "OpenRouter error 401 (Unauthorized)" in reason
    assert "SECRET" not in reason


def test_key_is_loaded_without_surrounding_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stray space would stop the key from being recognised in an API message."""
    monkeypatch.setenv(jev.API_KEY_ENV, " test-key \n")
    assert jev.load_api_key() == "test-key"


def test_stored_model_names_the_model_behind_a_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Callers can tell a fallback grade from a main-model grade."""
    monkeypatch.setattr(requests, "post", _Transport(_http_response(400, b""), _scored()))
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert jev.stored_model(_state(), _QUESTIONS, conn) is None
        assert _ask(conn, _state()) == 1
        assert jev.stored_model(_state(), _QUESTIONS, conn) == _FALLBACK


def test_request_failure_never_quotes_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid-header error quotes the key, so only its type is reported."""
    error = requests.exceptions.InvalidHeader("Bearer test-key")
    monkeypatch.setattr(requests, "post", _Transport(error, error))
    assert _miss_reason(tmp_path) == (
        f"{_MAIN}: request failed (InvalidHeader); {_FALLBACK}: request failed (InvalidHeader)"
    )


def test_unreadable_error_body_is_still_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error body nested too deeply to decode cannot crash the report."""
    body = b"[" * 200_000
    monkeypatch.setattr(
        requests, "post", _Transport(_http_response(400, body), _http_response(400, body))
    )
    assert _miss_reason(tmp_path) == (
        f"{_MAIN}: OpenRouter error 400 (Bad Request); "
        f"{_FALLBACK}: OpenRouter error 400 (Bad Request)"
    )


def test_missing_requests_package_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An installation without requests is reported instead of raising."""

    def unavailable() -> None:
        raise ImportError

    monkeypatch.setattr(jev, "requests_api", unavailable)
    assert _miss_reason(tmp_path) == "the requests package is unavailable"


@pytest.mark.parametrize("stored", ['{"answers":{}}', "not json"])
def test_unreadable_stored_answer_is_a_miss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str
) -> None:
    """A stored answer without a score is replaced when a key is available."""
    monkeypatch.setattr(requests, "post", _Transport(_scored(), _scored()))
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) == 1
        _ = conn.execute("UPDATE jev_responses SET response = ?", (stored,))
        conn.commit()
    assert _miss_reason(tmp_path, api_key=None) == "no stored grade"
    with closing(jev.open_cache(PyqtestConfig(root=tmp_path))) as conn:
        assert _ask(conn, _state()) == 1
        assert _ask(conn, _state(), api_key=None) == 1
        assert _row_count(conn) == 1


def test_cached_response_is_parsed_again_without_post(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parser correction can reuse the original response body."""
    calls = 0

    def post(_url: str, **_kwargs: object) -> _Response:
        nonlocal calls
        calls += 1
        return _Response({"answers": {"score": {"score": 1}}})

    monkeypatch.setattr(requests, "post", post)
    state = _state()
    config = PyqtestConfig(root=tmp_path)
    with closing(jev.open_cache(config)) as conn:
        assert _ask(conn, state) == 1
    with closing(jev.open_cache(config)) as conn:
        assert jev.ask_jev(
            state, _QUESTIONS, parse=lambda _payload: 0.5, api_key=None, conn=conn
        ) == pytest.approx(0.5)
    assert calls == 1


def test_no_key_grades_cached_failure_and_skips_uncached_symbol(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline checks still report cached failures and count ungraded misses."""
    src = tmp_path / "src"
    src.mkdir()
    module = src / "module.py"
    _ = module.write_text("def cached():\n    return 1\n", encoding="utf-8")
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    state = jev._extract_symbol_states(src, root=tmp_path)[0]  # ruff:ignore[private-member-access]

    def post(*_args: object, **_kwargs: object) -> _Response:
        return _Response({"answers": {"comment_score": {"score": 1}}})

    with closing(jev.open_cache(config)) as conn:
        monkeypatch.setattr(requests, "post", post)
        assert (
            jev.ask_jev(
                state,
                jev_comment_audit._QUESTIONS,  # ruff:ignore[private-member-access]
                parse=lambda payload: jev.parse_score(payload, "comment_score", 5),
                api_key="test-key",
                conn=conn,
            )
            == 1
        )
    _ = module.write_text(
        "def cached():\n    return 1\n\ndef uncached():\n    return 2\n", encoding="utf-8"
    )
    monkeypatch.setattr(jev_comment_audit, "get_config", lambda: config)
    monkeypatch.setattr(jev, "get_config", lambda: config)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def no_post(*_args: object, **_kwargs: object) -> _Response:
        msg = "offline audit must not send requests"
        raise AssertionError(msg)

    monkeypatch.setattr(requests, "post", no_post)
    with pytest.raises(pytest.fail.Exception) as exc_info:
        jev_comment_audit.TestJevCommentAudit.test_jev_comment_audit(
            [src], update_baselines=False, cached_only=False
        )
    message = str(exc_info.value)
    assert "cached" in message
    assert "1 ungraded" in message
    assert "uncached" not in message


def test_cached_only_never_posts_even_with_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The consumer passes no API key to the transport in cached-only mode."""
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "module.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    config = PyqtestConfig(paths=["src"], root=tmp_path)
    monkeypatch.setattr(jev_comment_audit, "get_config", lambda: config)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def no_post(*_args: object, **_kwargs: object) -> _Response:
        msg = "cached-only must not send requests"
        raise AssertionError(msg)

    monkeypatch.setattr(requests, "post", no_post)
    with pytest.raises(pytest.skip.Exception, match=r"1 symbol\(s\) ungraded"):
        jev_comment_audit.TestJevCommentAudit.test_jev_comment_audit(
            [src], update_baselines=False, cached_only=True
        )
