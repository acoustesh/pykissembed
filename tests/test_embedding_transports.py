"""Focused tests for cloud embedding transport normalization."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import requests

from pykissembed._typed_json import is_json_list
from pykissembed.similarity import embeddings, populate_embeddings
from pykissembed.similarity.types import FunctionInfo

if TYPE_CHECKING:
    from collections.abc import Callable

_TEST_KEY = "transport-test-key-long-enough"


class _Response:
    """Minimal requests response double."""

    def __init__(self, data: list[object], status_code: int = 200) -> None:
        self.data: list[object] = data
        self.status_code: int = status_code

    def raise_for_status(self) -> None:
        """Raise like requests for an error status.

        Raises
        ------
        requests.exceptions.HTTPError
            If the status is 400 or above.
        """
        if self.status_code >= 400:
            response = requests.Response()
            response.status_code = self.status_code
            raise requests.exceptions.HTTPError(response=response)

    def json(self) -> dict[str, object]:
        """Return the response body.

        Returns
        -------
        dict[str, object]
            OpenAI-style embedding response.
        """
        return {"data": self.data}


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Set provider keys and record retry delays instead of waiting.

    Returns
    -------
    list[float]
        Delay of each retry so far.
    """
    for name in ("OPENROUTER_API_KEY", "JINA_API_KEY"):
        monkeypatch.setenv(name, _TEST_KEY)
    delays: list[float] = []
    monkeypatch.setattr(embeddings, "time", SimpleNamespace(sleep=delays.append))
    return delays


def _stub_post(
    monkeypatch: pytest.MonkeyPatch, respond: Callable[[str, list[str]], _Response]
) -> list[list[str]]:
    """Answer ``requests.post`` with *respond* and record each batch sent.

    Returns
    -------
    list[list[str]]
        Input texts of every request so far.
    """
    batches: list[list[str]] = []

    def post(_url: str, *, json: dict[str, object], **_kwargs: object) -> _Response:
        sent = json["input"]
        assert is_json_list(sent)
        texts = [text for text in sent if isinstance(text, str)]
        assert texts == sent
        batches.append(texts)
        return respond(str(json["model"]), texts)

    monkeypatch.setattr(requests, "post", post)
    return batches


def _items(count: int) -> list[object]:
    return [{"index": index, "embedding": [float(index), 1.0]} for index in range(count)]


def test_openrouter_normalizes_all_vector_components_to_float(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integral JSON components remain valid in the live in-memory cache."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "openrouter-test-key-long-enough")

    def post(*_args: object, **_kwargs: object) -> _Response:
        return _Response([{"embedding": [0, 1.25, -2]}])

    monkeypatch.setattr(requests, "post", post)

    result = embeddings.get_embeddings_batch(
        ["synthetic input"],
        provider="qwen",
        max_retries=1,
    )

    assert result == [[0.0, 1.25, -2.0]]
    assert embeddings.is_embedding_cache({"hash": result[0]})


@pytest.mark.usefixtures("sleeps")
@pytest.mark.parametrize("provider", ["codestral", "qwen", "jina"])
def test_bearer_response_is_restored_to_input_order(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """Vectors follow the documented ``index``, not their position in the response."""
    _ = _stub_post(monkeypatch, lambda _model, texts: _Response(_items(len(texts))[::-1]))
    result = embeddings.get_embeddings_batch(["a", "b", "c"], provider=provider, max_retries=1)
    assert result == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]


@pytest.mark.usefixtures("sleeps")
def test_bearer_response_without_indices_keeps_its_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter documents ``index`` as optional, so its absence is not an error."""
    data: list[object] = [{"embedding": [2.0]}, {"embedding": [1.0]}]
    _ = _stub_post(monkeypatch, lambda _model, _texts: _Response(data))
    assert embeddings.get_embeddings_batch(["a", "b"], provider="qwen", max_retries=1) == [
        [2.0],
        [1.0],
    ]


@pytest.mark.usefixtures("sleeps")
@pytest.mark.parametrize("indices", [(0, 0), (0, 2), (1, 2), (0, None), (0, True), (0, "1")])
def test_bearer_response_rejects_invalid_indices(
    monkeypatch: pytest.MonkeyPatch, indices: tuple[object, object]
) -> None:
    """Indices that do not cover the batch cannot be matched to inputs."""
    data: list[object] = [{"index": index, "embedding": [1.0]} for index in indices]
    _ = _stub_post(monkeypatch, lambda _model, _texts: _Response(data))
    with pytest.raises(ValueError, match="invalid indices for 2 embeddings"):
        _ = embeddings.get_embeddings_batch(["a", "b"], provider="qwen", max_retries=1)


@pytest.mark.usefixtures("sleeps")
@pytest.mark.parametrize("provider", ["codestral", "qwen", "jina"])
@pytest.mark.parametrize("received", [0, 2, 4])
def test_wrong_vector_count_is_rejected(
    monkeypatch: pytest.MonkeyPatch, provider: str, received: int
) -> None:
    """A response must hold exactly one vector per input text."""
    batches = _stub_post(monkeypatch, lambda _model, _texts: _Response(_items(received)))
    with pytest.raises(ValueError, match=f"returned {received} embeddings for 3 inputs"):
        _ = embeddings.get_embeddings_batch(["a", "b", "c"], provider=provider, max_retries=3)
    assert len(batches) == 1


@pytest.mark.parametrize("provider", ["openai", "gemini"])
@pytest.mark.parametrize("received", [0, 1, 3])
def test_wrong_vector_count_is_rejected_for_sdk_providers(
    monkeypatch: pytest.MonkeyPatch, provider: str, received: int
) -> None:
    """The shared loop checks the count for providers without their own check."""

    def build_caller(
        *_args: object, **_kwargs: object
    ) -> tuple[Callable[[list[str]], list[list[float]]], Callable[[Exception], bool]]:
        return lambda _texts: [[1.0]] * received, lambda _exc: False

    monkeypatch.setattr(embeddings, "_build_provider_caller", build_caller)
    with pytest.raises(ValueError, match=f"returned {received} embeddings for 2 inputs"):
        _ = embeddings.get_embeddings_batch(["a", "b"], provider=provider, max_retries=1)


@pytest.mark.usefixtures("sleeps")
def test_vector_counts_are_checked_per_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """A short batch fails at once instead of being evened out by a long one."""
    counts = iter([31, 33])
    batches = _stub_post(monkeypatch, lambda _model, _texts: _Response(_items(next(counts))))
    with pytest.raises(ValueError, match="returned 31 embeddings for 32 inputs"):
        _ = embeddings.get_embeddings_batch(["text"] * 64, provider="qwen", max_retries=1)
    assert len(batches) == 1


@pytest.mark.parametrize("provider", ["qwen", "jina"])
@pytest.mark.parametrize(
    ("status_code", "retried"),
    [
        (400, True),
        (408, True),
        (429, True),
        (503, True),
        (401, False),
        (402, False),
        (403, False),
        (404, False),
    ],
)
def test_bearer_retries_only_recoverable_statuses(
    monkeypatch: pytest.MonkeyPatch,
    sleeps: list[float],
    provider: str,
    status_code: int,
    *,
    retried: bool,
) -> None:
    """A rejected key or empty balance fails at once; transient statuses retry."""
    batches = _stub_post(monkeypatch, lambda _model, _texts: _Response([], status_code))
    with pytest.raises(requests.exceptions.HTTPError):
        _ = embeddings.get_embeddings_batch(["text"], provider=provider, max_retries=3)
    assert len(batches) == (3 if retried else 1)
    assert sleeps == ([1.0, 2.0] if retried else [])


@pytest.mark.parametrize("provider", ["qwen", "jina"])
def test_bearer_retries_timeouts(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float], provider: str
) -> None:
    """A timeout carries no status but is still transient."""

    def time_out(_model: str, _texts: list[str]) -> _Response:
        raise requests.exceptions.Timeout

    _ = _stub_post(monkeypatch, time_out)
    with pytest.raises(requests.exceptions.Timeout):
        _ = embeddings.get_embeddings_batch(["text"], provider=provider, max_retries=3)
    assert sleeps == [1.0, 2.0]


@pytest.mark.usefixtures("sleeps")
def test_short_response_does_not_discard_other_providers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """One provider's short response skips it and keeps the vectors already fetched."""

    def respond(model: str, texts: list[str]) -> _Response:
        return _Response(_items(len(texts) - ("qwen" in model)))

    _ = _stub_post(monkeypatch, respond)
    functions = [
        FunctionInfo(
            name=name,
            file="sample.py",
            start_line=1,
            end_line=2,
            loc=2,
            hash=name,
            text=name,
            ast_text=name,
        )
        for name in ("a", "b")
    ]
    baselines: dict[str, object] = {}
    for provider in ("codestral-ast", "qwen-ast", "jina-ast"):
        populate = populate_embeddings.get_provider_populator(provider)
        assert populate is not None
        assert populate(baselines, functions) == (0 if provider == "qwen-ast" else 2)

    assert not baselines.get("qwen_ast_embeddings")
    assert baselines["codestral_ast_embeddings"] == {"a": [0.0, 1.0], "b": [1.0, 1.0]}
    assert "returned 1 embeddings for 2 inputs" in capsys.readouterr().out
