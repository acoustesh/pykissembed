"""Shared Jev symbol extraction, response parsing, and local response cache."""

from __future__ import annotations

import ast
import json
import math
import os
import sqlite3
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import responses as http_phrases
from typing import TYPE_CHECKING

import pytest

from pykissembed import lang_ts
from pykissembed._http_retry import is_retryable_http_error as _is_retryable_http_error
from pykissembed._http_retry import is_retryable_status as _is_retryable_status
from pykissembed._typed_json import load_json
from pykissembed.config import get_config
from pykissembed.paths import is_test_path, iter_source_files, warn_non_utf8
from pykissembed.similarity.ast_helpers import compute_content_hash
from pykissembed.similarity.embeddings import is_str_object_dict, requests_api
from pykissembed.wrapper_analysis import decorator_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from pykissembed.config import PyqtestConfig

JEV_MODEL = "perplexity/pplx-decider-v1.3:free"
# Asked once, and only after every attempt with ``JEV_MODEL`` has failed.
JEV_FALLBACK_MODEL = "perplexity/pplx-decider-flash-v1.3:free"
JEV_MODELS_LABEL = f"{JEV_MODEL} or fallback {JEV_FALLBACK_MODEL}"
DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
API_KEY_ENV = "OPENROUTER_API_KEY"
REQUEST_TIMEOUT = 60.0
# A below-the-bar grade held at or below this confidence passes an audit with
# a warning instead of failing it. Live grades this low spread their
# probability across distant levels (e.g. 0.26 on the worst level and 0.19 on
# the best), so the expected value says little about the code.
LOW_CONFIDENCE = 0.2
RETRY_DELAYS = (1.0, 2.0, 4.0)
# OpenRouter reports its own timeouts as 408.
_RETRY_STATUSES = frozenset({408})
MAX_STATE_CHARS = 12000
_MAX_REASON_CHARS = 250
_PY_ONLY = frozenset({".py"})

type Grade = tuple[float, float | None]


@dataclass(frozen=True, slots=True)
class SymbolState:
    """One auditable function/class with its source text."""

    # The line is retained for diagnostics, but deliberately omitted from
    # the remote state so moving a definition does not invalidate its grade.
    file_key: str
    symbol: str
    kind: str
    lineno: int
    source: str
    has_docstring: bool


def _is_overload_stub(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether *node* carries a bare or dotted ``overload`` decorator.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        Function definition to inspect for an ``overload`` decorator.

    Returns
    -------
    bool
        Whether the function is an overload stub.
    """
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Name | ast.Attribute):
            continue
        name = decorator_name(decorator)
        tail = None if name is None else name.rsplit(".", maxsplit=1)[-1]
        if tail == "overload":
            return True
    return False


def _python_states(py_file: Path, rel: str) -> list[SymbolState]:
    """Return the auditable states of one Python file.

    Parameters
    ----------
    py_file : Path
        File to parse.
    rel : str
        Its project-relative file key.

    Returns
    -------
    list[SymbolState]
        One per function/class definition, ``@overload`` stubs excluded;
        nothing for an unreadable or unparsable file.
    """
    try:
        source = py_file.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(py_file, exc)
        return []
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return []
    return [
        state_for(node, source, rel)
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        or (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not _is_overload_stub(node)
        )
    ]


def _typescript_states(path: Path, rel: str) -> list[SymbolState]:
    """Return the auditable states of one TypeScript/JavaScript file.

    Parameters
    ----------
    path : Path
        File to parse.
    rel : str
        Its project-relative file key.

    Returns
    -------
    list[SymbolState]
        One per named function, method, or class, with its JSDoc block
        prepended to the source, as a Python docstring sits inside it.
    """
    return [
        SymbolState(
            file_key=rel,
            symbol=unit.name,
            kind=unit.kind,
            lineno=unit.start_line,
            source=_clip(f"{unit.jsdoc}\n{unit.text}" if unit.jsdoc else unit.text),
            has_docstring=bool(unit.jsdoc),
        )
        for unit in lang_ts.file_units(path)
    ]


def _extract_symbol_states(
    base_dir: Path, *, root: Path, suffixes: frozenset[str] = _PY_ONLY
) -> list[SymbolState]:
    """Extract auditable function/class states under *base_dir*.

    Parameters
    ----------
    base_dir : Path
        Configured source directory to scan.
    root : Path
        Project root used to build repo-relative file keys.
    suffixes : frozenset[str]
        File suffixes to audit, e.g. :attr:`PyqtestConfig.source_suffixes`.

    Returns
    -------
    list[SymbolState]
        One entry per function/class definition, in deterministic file
        order. Test files (:func:`~pykissembed.paths.is_test_path`) and
        unreadable or unparsable files contribute nothing.
    """
    states: list[SymbolState] = []
    for path in iter_source_files(base_dir, suffixes):
        if is_test_path(path, base_dir):
            continue
        try:
            rel = str(path.relative_to(root))
        except ValueError:
            rel = str(path)
        states.extend(
            _python_states(path, rel) if path.suffix == ".py" else _typescript_states(path, rel)
        )
    return states


def _clip(segment: str) -> str:
    """Truncate a symbol's source at ``MAX_STATE_CHARS``.

    Parameters
    ----------
    segment : str
        Source text sent to Jev.

    Returns
    -------
    str
        *segment*, or its head with a truncation marker.
    """
    if len(segment) > MAX_STATE_CHARS:
        return segment[:MAX_STATE_CHARS] + "\n... [truncated]"
    return segment


def state_for(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, source: str, file_key: str
) -> SymbolState:
    """Build the graded state of one definition exactly as the audits do.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition parsed from *source*.
    source : str
        Full text of the file that contains *node*.
    file_key : str
        Project-relative file key.

    Returns
    -------
    SymbolState
        The state whose payload keys the shared response cache, with the
        source segment truncated at ``MAX_STATE_CHARS``.
    """
    segment = _clip(ast.get_source_segment(source, node) or "")
    return SymbolState(
        file_key=file_key,
        symbol=node.name,
        kind="class" if isinstance(node, ast.ClassDef) else "function",
        lineno=node.lineno,
        source=segment,
        has_docstring=ast.get_docstring(node) is not None,
    )


# Public re-export. Both consumer checks need symbol extraction, and a
# private name imported across modules trips basedpyright's reportPrivateUsage.
extract_symbol_states = _extract_symbol_states


def _load_api_key() -> str | None:
    """Load the OpenRouter API key from the environment or ``.env``.

    Returns
    -------
    str | None
        The key when present and non-empty, otherwise ``None``. The
        environment always wins over the ``.env`` fallback, and only a
        ``KEY=VALUE`` line match is honored.
    """
    # Stripped, so the key matches the text an API error might quote.
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        env_file = get_config().root / ".env"
        if env_file.exists():
            try:
                lines = env_file.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                return None
            prefix = f"{API_KEY_ENV}="
            for raw_line in lines:
                stripped = raw_line.strip()
                if stripped.startswith(prefix):
                    api_key = stripped.split("=", 1)[1].strip().strip("\"'")
                    break
    return api_key or None


# Public re-export; see the note on extract_symbol_states above.
load_api_key = _load_api_key


def _answer_number(payload: object, question_id: str, field: str) -> float | None:
    """Read one finite numeric field of a question's answer.

    Parameters
    ----------
    payload : object
        Decoded response body; untrusted shape.
    question_id : str
        Question whose answer entry is read.
    field : str
        Key inside ``payload["answers"][question_id]``.

    Returns
    -------
    float | None
        The value as a float, or ``None`` when any level of the path is
        missing or not a dict, or the value is not a finite non-bool number.
    """
    if not is_str_object_dict(payload):
        return None
    answers = payload.get("answers")
    if not is_str_object_dict(answers):
        return None
    entry = answers.get(question_id)
    if not is_str_object_dict(entry):
        return None
    raw = entry.get(field)
    # bool is an int subclass, but cannot be a meaningful number here.
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def parse_score(payload: object, question_id: str, n_levels: int) -> float | None:
    """Read a zero-based expected score from a Decisions response.

    Parameters
    ----------
    payload : object
        Decoded response body.
    question_id : str
        Score question to read.
    n_levels : int
        Number of ordered criteria.

    Returns
    -------
    float | None
        Expected score in ``[0, n_levels - 1]``, or ``None`` for a malformed reply.
    """
    score = _answer_number(payload, question_id, "score")
    # The API returns an expected value, so fractional scores are valid.
    # Reject out-of-rubric values before they reach a baseline.
    if score is None or not 0 <= score <= n_levels - 1:
        return None
    return score


def parse_confidence(payload: object, question_id: str) -> float | None:
    """Read the model's confidence in its answer to one question.

    Parameters
    ----------
    payload : object
        Decoded response body.
    question_id : str
        Question to read.

    Returns
    -------
    float | None
        Confidence in ``[0, 1]``, or ``None`` when absent or out of range.
    """
    confidence = _answer_number(payload, question_id, "confidence")
    if confidence is None or not 0 <= confidence <= 1:
        return None
    return confidence


def parse_noul(payload: object, question_id: str) -> float | None:
    """Read the probability of "yes" from one yes/no answer.

    Parameters
    ----------
    payload : object
        Decoded response body.
    question_id : str
        Yes/no question to read.

    Returns
    -------
    float | None
        Probability in ``[0, 1]``, or ``None`` when absent or out of range.
    """
    probability = _answer_number(payload, question_id, "noul")
    if probability is None or not 0 <= probability <= 1:
        return None
    return probability


def is_low_confidence(confidence: float | None) -> bool:
    """Return whether a grade is too uncertain to fail an audit.

    Parameters
    ----------
    confidence : float | None
        The model's confidence, or ``None`` when unknown.

    Returns
    -------
    bool
        ``True`` when *confidence* is known and at most ``LOW_CONFIDENCE``;
        an unknown confidence never excuses a failure.
    """
    return confidence is not None and confidence <= LOW_CONFIDENCE


def parse_grade(payload: object, question_id: str, n_levels: int) -> Grade | None:
    """Read the level and confidence of one score answer.

    Parameters
    ----------
    payload : object
        Decoded Decisions response.
    question_id : str
        Score question to read.
    n_levels : int
        Number of ordered criteria.

    Returns
    -------
    Grade | None
        ``(level, confidence)``, or ``None`` when the score is malformed. A
        missing or out-of-range confidence alone does not invalidate the
        reply; it is reported as ``None``.
    """
    score = parse_score(payload, question_id, n_levels)
    if score is None:
        return None
    return score, parse_confidence(payload, question_id)


def read_threshold(data: object, key: str, default: float, max_level: float) -> float:
    """Read one minimum passing level, falling back to *default*.

    Parameters
    ----------
    data : object
        Baseline payload; untrusted shape.
    key : str
        Envelope key to read.
    default : float
        Value used when *key* is absent or unusable.
    max_level : float
        Highest level of the rubric.

    Returns
    -------
    float
        The configured minimum level, clamped into ``[0, max_level]`` so a
        hand-edited file cannot demand a level outside the rubric.
    """
    mapping = data if is_str_object_dict(data) else {}
    raw = mapping.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return float(default)
    value = float(raw)
    if not math.isfinite(value):
        return float(default)
    return max(0.0, min(max_level, value))


def grade_summary(grade: Grade, levels: Sequence[str], need: str) -> str:
    """Render a grade as ``level X/N, confidence C (need M): text``.

    Parameters
    ----------
    grade : Grade
        ``(level, confidence)`` of one symbol.
    levels : Sequence[str]
        Rubric text per whole level, worst first.
    need : str
        Pass condition as shown to the reader.

    Returns
    -------
    str
        The summary; the confidence part is omitted when unknown. The text is
        taken from the nearest whole level, since the rubric is written per
        level.
    """
    level, confidence = grade
    top = len(levels) - 1
    sureness = "" if confidence is None else f", confidence {confidence:.2f}"
    text = levels[round(min(top, max(0.0, level)))]
    return f"level {level:.2f}/{top}{sureness} (need {need}): {text}"


def report_audit(
    label: str,
    *,
    failures: list[str],
    uncertain: list[str],
    ungraded: int,
    graded: int,
    api_key: str | None,
    uncertain_detail: str,
    failure_header: str,
) -> None:
    """Warn, fail or skip an audit from its graded symbol lines.

    Parameters
    ----------
    label : str
        Audit name prefixed to every message.
    failures : list[str]
        Lines for symbols that failed the bar.
    uncertain : list[str]
        Lines for failing grades excused by low confidence.
    ungraded : int
        Symbols with no available grade.
    graded : int
        Symbols that received a grade.
    api_key : str | None
        OpenRouter key; without one, a run that graded nothing is skipped.
    uncertain_detail : str
        Phrase completing "symbol(s) ... passed on low confidence".
    failure_header : str
        First line of the failure message.
    """
    # Warnings skip this function, run_audit and the test to name pytest's call.
    # Warn before any failure so excused grades show up either way.
    if uncertain:
        warnings.warn(
            (
                f"{label}: {len(uncertain)} symbol(s) {uncertain_detail} passed on low "
                f"confidence (<= {LOW_CONFIDENCE:g}):\n"
            )
            + "\n".join(uncertain),
            UserWarning,
            stacklevel=4,
        )
    if failures:
        pytest.fail(failure_header + "\n" + "\n".join(failures), pytrace=False)
    if not api_key and not graded:
        pytest.skip(f"{API_KEY_ENV} unavailable; {ungraded} symbol(s) ungraded")
    if ungraded:
        warnings.warn(f"{label}: {ungraded} symbol(s) ungraded", UserWarning, stacklevel=4)


def state_payload(state: SymbolState) -> dict[str, str]:
    """Build the line-independent state sent to Jev.

    Parameters
    ----------
    state : SymbolState
        The symbol being graded.

    Returns
    -------
    dict[str, str]
        File, symbol, kind, and source text.
    """
    # Keep this shape identical to the POST body used below. Hashing a richer
    # local record would create misses for changes the model never sees.
    return {
        "file": state.file_key,
        "symbol": state.symbol,
        "kind": state.kind,
        "source": state.source,
    }


def canonical_json(value: object) -> str:
    """Serialize a cache key without incidental spacing or key-order changes.

    Parameters
    ----------
    value : object
        Value to serialise into a stable cache key.

    Returns
    -------
    str
        Deterministic JSON text.
    """
    # Stable key ordering and separators make equivalent payloads share a key.
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def open_cache(config: PyqtestConfig) -> sqlite3.Connection:
    """Open the shared WAL-mode Jev response cache under the baseline directory.

    Parameters
    ----------
    config : PyqtestConfig
        Active config naming the baseline directory.

    Returns
    -------
    sqlite3.Connection
        Connection to the initialized response table.
    """
    config.baseline_path.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.baseline_path / "jev_cache.sqlite3", timeout=30)
    # WAL permits readers and writers in separate pytest-xdist workers.
    _ = conn.execute("PRAGMA journal_mode=WAL")
    _ = conn.execute(
        (
            "CREATE TABLE IF NOT EXISTS jev_responses ("
            "state_hash TEXT NOT NULL, question_hash TEXT NOT NULL, "
            "model TEXT NOT NULL, response TEXT NOT NULL, updated_at TEXT NOT NULL, "
            "PRIMARY KEY (state_hash, question_hash))"
        ),
    )
    conn.commit()
    # ponytail: Unused rows are small; add pruning if this file grows materially.
    return conn


class UngradedError(RuntimeError):
    """Jev gave no usable grade; the message says why in one line."""


def _json_body(response: object) -> object:
    """Decode a response body, treating anything but JSON as empty.

    Parameters
    ----------
    response : object
        HTTP response, or a test double with a ``json`` method.

    Returns
    -------
    object
        The decoded body, or ``None`` when there is none to decode.
    """
    decode = getattr(response, "json", None)
    try:
        return decode() if callable(decode) else None
    except (ValueError, RecursionError):
        # Also used while reporting a failure, where nothing may escape.
        return None


def _describe_error(code: int, message: str) -> str:
    """Name an OpenRouter error by its code and the best available text.

    Parameters
    ----------
    code : int
        HTTP status, or the code of an error body sent with status 200.
    message : str
        OpenRouter's own message; may be empty.

    Returns
    -------
    str
        One-line reason. The standard phrase is included because OpenRouter's
        message can be as vague as "Provider returned error".
    """
    phrase = http_phrases.get(code)
    name = f"OpenRouter error {code}" + (f" ({phrase})" if phrase else "")
    return f"{name}: {message}" if message else name


def _error_body(payload: object) -> tuple[int | None, str]:
    """Read the code and message of an OpenRouter error body.

    Parameters
    ----------
    payload : object
        Decoded response body; untrusted shape.

    Returns
    -------
    tuple[int | None, str]
        The error code, or ``None`` when absent, and its text on one line.
    """
    error = payload.get("error") if is_str_object_dict(payload) else None
    if not is_str_object_dict(error):
        return None, ""
    code, message = error.get("code"), error.get("message")
    text = " ".join(message.split()) if isinstance(message, str) else ""
    return code if isinstance(code, int) else None, text


def _explain_exception(exc: Exception, timeout_error: type[Exception]) -> str:
    """Describe a failed request without quoting the exception itself.

    Parameters
    ----------
    exc : Exception
        Failure raised while sending the request.
    timeout_error : type[Exception]
        Timeout exception type of the HTTP client.

    Returns
    -------
    str
        One-line reason.
    """
    if isinstance(exc, timeout_error):
        return f"no reply within {REQUEST_TIMEOUT:g}s"
    response = getattr(exc, "response", None)
    status: object = getattr(response, "status_code", None)
    if not isinstance(status, int):
        # Name the type only: an invalid-header error quotes the API key.
        return f"request failed ({type(exc).__name__})"
    return _describe_error(status, _error_body(_json_body(response))[1])


def _may_recover(exc: Exception, timeout_error: type[Exception]) -> bool:
    """Classify a failed request as worth sending again.

    Parameters
    ----------
    exc : Exception
        Failure raised while sending the request.
    timeout_error : type[Exception]
        Timeout exception type of the HTTP client.

    Returns
    -------
    bool
        Whether it is a timeout, a dropped connection, a rate limit or a
        server failure.
    """
    # requests also raises a stalled or cut-off reply as a connection failure.
    # Its errors for a malformed URL or header are ValueErrors: those are final.
    dropped = (
        isinstance(exc, OSError)
        and not isinstance(exc, ValueError)
        and getattr(exc, "response", None) is None
    )
    return dropped or _is_retryable_http_error(exc, timeout_error, extra_statuses=_RETRY_STATUSES)


def _send_question(post: Callable[..., object], body: dict[str, object], api_key: str) -> object:
    """Send one Decisions request and decode its reply.

    Parameters
    ----------
    post : Callable[..., object]
        The HTTP client's ``post`` function; it raises on transport failures.
    body : dict[str, object]
        Complete Decisions request.
    api_key : str
        OpenRouter key.

    Returns
    -------
    object
        The decoded reply, or ``None`` when it is not JSON.
    """
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    response = post(DECISIONS_URL, headers=headers, json=body, timeout=REQUEST_TIMEOUT)
    raise_for_status = getattr(response, "raise_for_status", None)
    if callable(raise_for_status):
        _ = raise_for_status()
    return _json_body(response)


def _request_answer[T](
    post: Callable[..., object],
    timeout_error: type[Exception],
    body: dict[str, object],
    *,
    parse: Callable[[object], T | None],
    api_key: str,
    delays: Iterable[float],
) -> tuple[T, str]:
    """Request one decision from one model, asking again while that may help.

    Parameters
    ----------
    post : Callable[..., object]
        The HTTP client's ``post`` function.
    timeout_error : type[Exception]
        Timeout exception type of the HTTP client.
    body : dict[str, object]
        Complete Decisions request.
    parse : Callable[[object], T | None]
        Consumer-specific parser; ``None`` marks an answer as unusable.
    api_key : str
        OpenRouter key.
    delays : Iterable[float]
        Seconds to wait before each further attempt; empty allows only one.

    Returns
    -------
    tuple[T, str]
        The parsed answer and the response text to store.

    Raises
    ------
    UngradedError
        If no attempt returns a usable answer.
    """
    waits = iter(delays)
    attempts = 0
    while True:
        attempts += 1
        try:
            payload = _send_question(post, body, api_key)
            answer = parse(payload)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            reason = _explain_exception(exc, timeout_error)
            retry = _may_recover(exc, timeout_error)
        else:
            if answer is not None:
                return answer, canonical_json(payload)
            # OpenRouter sends status 200 with an error body when a request
            # fails after it was accepted.
            code, message = _error_body(payload)
            if code is None:
                reason = "the answer has no usable score" + (f": {message}" if message else "")
                retry = True
            else:
                reason = _describe_error(code, message)
                retry = _is_retryable_status(code, _RETRY_STATUSES)
        delay = next(waits, None) if retry else None
        if delay is None:
            # Remove the key before clipping, which could leave part of it.
            reason = reason.replace(api_key, "[API key]")[:_MAX_REASON_CHARS]
            raise UngradedError(reason + (f" (tried {attempts} times)" if attempts > 1 else ""))
        time.sleep(delay)


def _ask_models[T](
    state: dict[str, str],
    questions: dict[str, dict[str, object]],
    *,
    parse: Callable[[object], T | None],
    api_key: str,
) -> tuple[T, str, str]:
    """Ask the main model and, only once it has failed, the fallback model.

    Parameters
    ----------
    state : dict[str, str]
        Source to grade, as sent to the API.
    questions : dict[str, dict[str, object]]
        Complete Decisions question payload.
    parse : Callable[[object], T | None]
        Consumer-specific parser; ``None`` marks an answer as unusable.
    api_key : str
        OpenRouter key.

    Returns
    -------
    tuple[T, str, str]
        The parsed answer, the response text to store, and the model that gave it.

    Raises
    ------
    UngradedError
        If neither model returns a usable answer; the message covers both.
    """
    try:
        post, timeout_error, _ = requests_api()
    except (ImportError, TypeError) as exc:
        msg = "the requests package is unavailable"
        raise UngradedError(msg) from exc
    reasons: list[str] = []
    for model, delays in ((JEV_MODEL, RETRY_DELAYS), (JEV_FALLBACK_MODEL, ())):
        try:
            answer, response_text = _request_answer(
                post,
                timeout_error,
                {"model": model, "state": state, "questions": questions},
                parse=parse,
                api_key=api_key,
                delays=delays,
            )
        except UngradedError as exc:
            reasons.append(f"{model}: {exc}")
        else:
            return answer, response_text, model
    raise UngradedError("; ".join(reasons))


def _cache_key(payload: dict[str, str], questions: dict[str, dict[str, object]]) -> tuple[str, str]:
    """Return the cache key of one question about one state.

    Parameters
    ----------
    payload : dict[str, str]
        State as sent to the API.
    questions : dict[str, dict[str, object]]
        Complete Decisions question payload.

    Returns
    -------
    tuple[str, str]
        ``(state_hash, question_hash)``.
    """
    # The model belongs in the question key: a model upgrade re-grades every
    # symbol even when source and rubric text stay exactly the same.
    return (
        compute_content_hash(canonical_json(payload)),
        compute_content_hash(canonical_json({"model": JEV_MODEL, "questions": questions})),
    )


def _stored_answer(key: tuple[str, str], conn: sqlite3.Connection) -> tuple[object, object] | None:
    """Look up one stored answer.

    Parameters
    ----------
    key : tuple[str, str]
        The result of :func:`_cache_key`.
    conn : sqlite3.Connection
        Shared response cache.

    Returns
    -------
    tuple[object, object] | None
        The response text and the model that gave it, or ``None`` on a miss.

    Raises
    ------
    TypeError
        If the connection returns rows in another form than plain tuples.
    """
    fetchone: Callable[[], object] = conn.execute(
        "SELECT response, model FROM jev_responses WHERE state_hash = ? AND question_hash = ?", key
    ).fetchone
    match fetchone():
        case None:
            return None
        case (object() as response, object() as model):
            return response, model
        case row:
            # Never a miss: that would pay for the same answer again.
            msg = f"unexpected cache row: {row!r}"
            raise TypeError(msg)


def stored_model(
    state: SymbolState, questions: dict[str, dict[str, object]], conn: sqlite3.Connection
) -> str | None:
    """Return which model gave the stored grade of one symbol.

    Parameters
    ----------
    state : SymbolState
        Graded source.
    questions : dict[str, dict[str, object]]
        Complete Decisions question payload.
    conn : sqlite3.Connection
        Shared response cache.

    Returns
    -------
    str | None
        ``JEV_MODEL`` or ``JEV_FALLBACK_MODEL``; ``None`` without a stored grade.
    """
    answer = _stored_answer(_cache_key(state_payload(state), questions), conn)
    return None if answer is None else str(answer[1])


def require_grade[T](
    state: SymbolState,
    questions: dict[str, dict[str, object]],
    *,
    parse: Callable[[object], T | None],
    api_key: str | None,
    conn: sqlite3.Connection,
) -> T:
    """Grade one symbol from cache, or query and cache a valid Jev response.

    Parameters
    ----------
    state : SymbolState
        Source to grade.
    questions : dict[str, dict[str, object]]
        Complete Decisions question payload.
    parse : Callable[[object], T | None]
        Consumer-specific parser; ``None`` marks a response as invalid, and
        only responses it accepts are cached.
    api_key : str | None
        OpenRouter key; ``None`` allows cache hits only.
    conn : sqlite3.Connection
        Shared response cache.

    Returns
    -------
    T
        Parsed result.

    Raises
    ------
    UngradedError
        If a response is unavailable or invalid.
    """
    payload = state_payload(state)
    key = _cache_key(payload, questions)
    row = _stored_answer(key, conn)
    if row is not None:
        # Parse the raw response on every read, so a parser correction does not
        # require another paid request for the same state and question. A stored
        # answer that no longer parses counts as a miss and is asked for again.
        try:
            stored = parse(load_json(str(row[0])))
        except json.JSONDecodeError:
            stored = None
        if stored is not None:
            return stored
    if not api_key:
        # The cache is read before the key is checked, so offline and
        # cache-only runs still grade every cached symbol.
        msg = "no stored grade"
        raise UngradedError(msg)
    answer, response_text, model = _ask_models(payload, questions, parse=parse, api_key=api_key)
    # Each paid, valid response is durable before the next symbol; an
    # interrupted audit therefore keeps completed work. A fallback grade is
    # stored under the same key, so later runs give the same result; only the
    # model column tells them apart.
    _ = conn.execute(
        (
            "INSERT OR REPLACE INTO jev_responses "
            "(state_hash, question_hash, model, response, updated_at) VALUES (?, ?, ?, ?, ?)"
        ),
        (*key, model, response_text, datetime.now(UTC).isoformat()),
    )
    conn.commit()
    return answer


def ask_jev[T](
    state: SymbolState,
    questions: dict[str, dict[str, object]],
    *,
    parse: Callable[[object], T | None],
    api_key: str | None,
    conn: sqlite3.Connection,
) -> T | None:
    """Grade one symbol like :func:`require_grade`, without the reason for a miss.

    Parameters
    ----------
    state : SymbolState
        Source to grade.
    questions : dict[str, dict[str, object]]
        Complete Decisions question payload.
    parse : Callable[[object], T | None]
        Consumer-specific parser; ``None`` marks a response as invalid.
    api_key : str | None
        OpenRouter key; ``None`` allows cache hits only.
    conn : sqlite3.Connection
        Shared response cache.

    Returns
    -------
    T | None
        Parsed result, or ``None`` if a response is unavailable or invalid.
    """
    try:
        return require_grade(state, questions, parse=parse, api_key=api_key, conn=conn)
    except UngradedError:
        return None
