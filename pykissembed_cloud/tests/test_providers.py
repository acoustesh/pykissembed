"""Unit tests for the OpenRouter-routed cloud providers.

These tests do not hit the network. The ``openai.OpenAI`` client is
monkeypatched to return a fake embedding object that mimics the shape
of an OpenAI ``CreateEmbeddingResponse``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, NotRequired, TypedDict, Unpack

import pytest
from pykissembed.providers import Provider

from pykissembed_cloud import dotenv as _dotenv
from pykissembed_cloud.dotenv import find_dotenv as _real_find_dotenv
from pykissembed_cloud.providers.gemini import GeminiProvider
from pykissembed_cloud.providers.jina import JinaProvider
from pykissembed_cloud.providers.openai import OpenAIProvider
from pykissembed_cloud.providers.qwen import QwenProvider

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pykissembed_cloud.providers._openai_compat import OpenAICompatProvider


pytestmark = pytest.mark.usefixtures("_isolate_dotenv")


class _Request(TypedDict):
    """The fields a provider may send to ``embeddings.create``."""

    input: list[str]
    model: str
    extra_body: NotRequired[dict[str, object]]


def _always_finding(path: Path | None) -> Callable[[Path | None], Path | None]:
    """Build a ``find_dotenv`` stub that ignores where the search starts.

    Returns
    -------
    Callable[[Path | None], Path | None]
        Stub returning *path* on every call.
    """

    def find(start: Path | None = None) -> Path | None:
        del start
        return path

    return find


@pytest.fixture
def _isolate_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from the real ``.env`` lookup.

    The repo has a real ``.env`` file at the project root. Without
    isolation, every test would trigger a filesystem walk that finds
    it. The module's ``usefixtures`` marker requests this fixture for every test:

    1. Resets the module-level "loaded once" cache.
    2. Stubs ``find_dotenv`` to return ``None`` by default, so no
       ``.env`` is found unless a test explicitly overrides the stub.
    """
    _dotenv.reset_cache()
    monkeypatch.setattr(_dotenv, "find_dotenv", _always_finding(None))


ALL_PROVIDERS = (OpenAIProvider, GeminiProvider, QwenProvider, JinaProvider)
ALL_PROVIDER_INSTANCES = (OpenAIProvider(), GeminiProvider(), QwenProvider(), JinaProvider())


class TestAttributes:
    """Static-attribute sanity checks for each provider."""

    @staticmethod
    @pytest.mark.parametrize(
        ("provider", "expected_name", "expected_model"),
        [
            (OpenAIProvider, "openai", "openai/text-embedding-3-large"),
            (GeminiProvider, "gemini", "google/gemini-embedding-2"),
            (QwenProvider, "qwen", "qwen/qwen3-embedding-8b"),
            (JinaProvider, "jina", "jina-code-embeddings-1.5b"),
        ],
    )
    def test_identity_attributes(
        provider: type[Provider],
        expected_name: str,
        expected_model: str,
    ) -> None:
        """Each provider exposes the documented identity attributes."""
        inst = provider()
        assert inst.name == expected_name
        assert inst.model_id == expected_model
        assert inst.schema_version == "1"
        assert inst.max_tokens > 0
        assert inst.batch_size > 0

    @staticmethod
    @pytest.mark.parametrize("provider", ALL_PROVIDER_INSTANCES)
    def test_satisfies_provider_protocol(provider: Provider) -> None:
        """Each provider structurally satisfies the pykissembed Provider Protocol."""
        assert isinstance(provider, Provider)


class TestIsConfigured:
    """Tests for ``is_configured`` based on each provider's own API-key env var."""

    @staticmethod
    @pytest.mark.parametrize("provider", ALL_PROVIDER_INSTANCES)
    def test_unconfigured_when_key_missing(
        provider: Provider,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """is_configured() returns False when no provider key is set."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("JINA_API_KEY", raising=False)
        assert provider.is_configured() is False

    @staticmethod
    @pytest.mark.parametrize("provider", ALL_PROVIDER_INSTANCES)
    def test_configured_when_key_present(
        provider: OpenAICompatProvider,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """is_configured() returns True when the provider's own key is set."""
        monkeypatch.setenv(provider.api_key_env, "sk-fake")
        assert provider.is_configured() is True


class TestEmbed:
    """Tests for ``embed()`` — request shape and response parsing."""

    @staticmethod
    def test_raises_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
        """embed() raises a clear RuntimeError without an API key."""
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
            _ = OpenAIProvider().embed(["hello"])

    @staticmethod
    def test_single_batch_request_shape(monkeypatch: pytest.MonkeyPatch) -> None:
        """A small input is sent in one batch with the right model id."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")

        captured: dict[str, object] = {}

        class _FakeEmbeddings:
            @staticmethod
            def create(**kwargs: Unpack[_Request]) -> object:
                assert set(kwargs) == {"input", "model"}
                captured["input"] = kwargs["input"]
                captured["model"] = kwargs["model"]
                return _FakeResponse([[0.1, 0.2, 0.3] for _ in kwargs["input"]])

        class _FakeClient:
            def __init__(self, *, base_url: str, api_key: str) -> None:
                captured["base_url"] = base_url
                captured["api_key"] = api_key
                self.embeddings: _FakeEmbeddings = _FakeEmbeddings()

        import openai as openai_module

        monkeypatch.setattr(openai_module, "OpenAI", _FakeClient)

        vectors = OpenAIProvider().embed(["alpha", "beta"])
        assert len(vectors) == 2
        assert vectors[0] == [0.1, 0.2, 0.3]
        assert captured["model"] == "openai/text-embedding-3-large"
        assert captured["input"] == ["alpha", "beta"]
        assert captured["base_url"] == "https://openrouter.ai/api/v1/"
        assert captured["api_key"] == "sk-or-fake"

    @staticmethod
    def test_gemini_prefixes_inputs_with_task(monkeypatch: pytest.MonkeyPatch) -> None:
        """gemini-embedding-2 selects the task via a text prefix on each input."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")
        sent: list[str] = []

        class _FakeEmbeddings:
            @staticmethod
            def create(**kwargs: Unpack[_Request]) -> object:
                sent.extend(kwargs["input"])
                return _FakeResponse([[0.0] for _ in kwargs["input"]])

        class _FakeClient:
            def __init__(self, *, base_url: str, api_key: str) -> None:
                self.embeddings: _FakeEmbeddings = _FakeEmbeddings()

        import openai as openai_module

        monkeypatch.setattr(openai_module, "OpenAI", _FakeClient)

        _ = GeminiProvider().embed(["alpha"])
        assert sent == ["task: sentence similarity | query: alpha"]

    @staticmethod
    def test_jina_uses_native_endpoint_and_extra_body(monkeypatch: pytest.MonkeyPatch) -> None:
        """Jina embeds against api.jina.ai with JINA_API_KEY and its extra_body."""
        monkeypatch.setenv("JINA_API_KEY", "jina-fake")

        captured: dict[str, object] = {}

        class _FakeEmbeddings:
            @staticmethod
            def create(**kwargs: Unpack[_Request]) -> object:
                assert set(kwargs) == {"input", "model", "extra_body"}
                captured.update(kwargs)
                return _FakeResponse([[0.5, 0.5] for _ in kwargs["input"]])

        class _FakeClient:
            def __init__(self, *, base_url: str, api_key: str) -> None:
                captured["base_url"] = base_url
                captured["api_key"] = api_key
                self.embeddings: _FakeEmbeddings = _FakeEmbeddings()

        import openai as openai_module

        monkeypatch.setattr(openai_module, "OpenAI", _FakeClient)

        vectors = JinaProvider().embed(["def f(): ..."])
        assert len(vectors) == 1
        assert captured["base_url"] == "https://api.jina.ai/v1/"
        assert captured["api_key"] == "jina-fake"
        assert captured["input"] == ["def f(): ..."]
        assert captured["model"] == "jina-code-embeddings-1.5b"
        assert captured["extra_body"] == {"task": "code2code.passage", "truncate": False}

    @staticmethod
    def test_batches_inputs_larger_than_batch_size(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Inputs are split into ``batch_size`` chunks and re-assembled."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")

        # Qwen has the smallest batch_size (32); use it for the chunking test.
        provider = QwenProvider()
        n = provider.batch_size + 5
        inputs = [f"text-{i}" for i in range(n)]

        calls: list[list[str]] = []

        class _FakeEmbeddings:
            def create(self, **kwargs: Unpack[_Request]) -> object:
                assert set(kwargs) == {"input", "model"}
                assert kwargs["model"] == provider.model_id
                calls.append(kwargs["input"])
                return _FakeResponse([[0.0] for _ in kwargs["input"]])

        class _FakeClient:
            def __init__(self, *, base_url: str, api_key: str) -> None:
                self.embeddings: _FakeEmbeddings = _FakeEmbeddings()

        import openai as openai_module

        monkeypatch.setattr(openai_module, "OpenAI", _FakeClient)

        vectors = provider.embed(inputs)
        assert len(vectors) == n
        assert len(calls) == 2
        assert len(calls[0]) == provider.batch_size
        assert len(calls[1]) == 5
        # Order preserved
        assert calls[0] + calls[1] == inputs
        assert all(v == [0.0] for v in vectors)

    @staticmethod
    @pytest.mark.parametrize(
        ("response", "expected"),
        [
            (SimpleNamespace(data=[SimpleNamespace(embedding=[1, 0.5])]), [[1.0, 0.5]]),
            (SimpleNamespace(data=[SimpleNamespace(embedding=None)]), []),
            (SimpleNamespace(data=None), []),
            (SimpleNamespace(), []),
        ],
        ids=["integers", "no-vector", "null-data", "no-data"],
    )
    def test_incomplete_replies_give_no_vector(
        monkeypatch: pytest.MonkeyPatch, response: object, expected: list[list[float]]
    ) -> None:
        """Only the vectors present in the reply are returned, as floats."""
        assert _embed_with_reply(monkeypatch, response) == expected

    @staticmethod
    @pytest.mark.parametrize("component", ["0.5", None])
    def test_non_numeric_vector_is_rejected(
        monkeypatch: pytest.MonkeyPatch, component: object
    ) -> None:
        """A vector is never shortened by dropping the parts that are not numbers."""
        response = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, component])])
        with pytest.raises(TypeError, match="non-numeric vector"):
            _ = _embed_with_reply(monkeypatch, response)

    @staticmethod
    def test_empty_input_returns_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
        """``embed([])`` short-circuits to an empty list — no API call."""
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")

        called = {"n": 0}

        class _FakeEmbeddings:
            def create(self, **kwargs: Unpack[_Request]) -> object:
                assert set(kwargs) == {"input", "model"}
                called["n"] += 1
                return _FakeResponse([])

        class _FakeClient:
            def __init__(self, *, base_url: str, api_key: str) -> None:
                self.embeddings: _FakeEmbeddings = _FakeEmbeddings()

        import openai as openai_module

        monkeypatch.setattr(openai_module, "OpenAI", _FakeClient)
        assert OpenAIProvider().embed([]) == []
        assert called["n"] == 0


@dataclass(slots=True)
class _FakeItem:
    """A single fake embedding row matching the OpenAI shape."""

    embedding: list[float]


class _FakeResponse:
    """A fake ``CreateEmbeddingResponse`` exposing ``.data``."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self.data: list[_FakeItem] = [_FakeItem(v) for v in vectors]


def _embed_with_reply(monkeypatch: pytest.MonkeyPatch, response: object) -> list[list[float]]:
    """Embed one text while the API gives *response*.

    Returns
    -------
    list[list[float]]
        The vectors read from the reply.
    """

    def create(**_kwargs: Unpack[_Request]) -> object:
        return response

    def client(**_kwargs: str) -> object:
        return SimpleNamespace(embeddings=SimpleNamespace(create=create))

    import openai as openai_module

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-fake")
    monkeypatch.setattr(openai_module, "OpenAI", client)
    return OpenAIProvider().embed(["alpha"])


class TestEntryPoints:
    """Verify the providers are discoverable via the entry-point group."""

    @staticmethod
    def test_entry_points_register_cloud_providers() -> None:
        """The entry-point group declares each cloud provider."""
        from importlib import metadata

        eps = {ep.name: ep.value for ep in metadata.entry_points(group="pykissembed.providers")}
        assert eps.get("openai") == "pykissembed_cloud.providers.openai:OpenAIProvider"
        assert eps.get("gemini") == "pykissembed_cloud.providers.gemini:GeminiProvider"
        assert eps.get("qwen") == "pykissembed_cloud.providers.qwen:QwenProvider"
        assert eps.get("jina") == "pykissembed_cloud.providers.jina:JinaProvider"
        assert "local" not in eps


class TestDotenv:
    """Tests for the lazy .env loader."""

    @staticmethod
    def test_parse_simple_key_value() -> None:
        """A bare ``KEY=value`` line parses cleanly."""
        assert _dotenv.parse_dotenv("FOO=bar") == {"FOO": "bar"}

    @staticmethod
    def test_parse_handles_quotes_and_comments() -> None:
        """Surrounding quotes are stripped; comments and blanks are ignored."""
        text = "# a comment\n\nFOO=\"bar\"\nBAZ='qux'\n  spaced = value  \nNOPE_no_equals\n"
        assert _dotenv.parse_dotenv(text) == {
            "FOO": "bar",
            "BAZ": "qux",
            "spaced": "value",
        }

    @staticmethod
    def test_find_dotenv_walks_up(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``find_dotenv`` walks up parent directories until it finds a ``.env``."""
        # Note: the module's ``_isolate_dotenv`` stub is *replaced* here
        # with the real implementation so the walk actually happens.
        monkeypatch.setattr(_dotenv, "find_dotenv", _real_find_dotenv)
        _ = (tmp_path / ".env").write_text("OPENROUTER_API_KEY=test", encoding="utf-8")
        child = tmp_path / "child" / "grandchild"
        child.mkdir(parents=True)
        monkeypatch.chdir(child)
        found = _dotenv.find_dotenv()
        assert found == (tmp_path / ".env")

    @staticmethod
    def test_find_dotenv_returns_none_when_missing(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``find_dotenv`` returns ``None`` when no ``.env`` exists on the walk."""
        monkeypatch.setattr(_dotenv, "find_dotenv", _real_find_dotenv)
        isolated = tmp_path / "no_env_here"
        isolated.mkdir()
        monkeypatch.chdir(isolated)
        # Walk up to / which definitely has no .env
        assert _dotenv.find_dotenv(isolated) is None

    @staticmethod
    def test_load_into_environ_picks_up_file(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``load_into_environ`` populates the env from a .env file."""
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=sk-from-file", encoding="utf-8")
        monkeypatch.setattr(_dotenv, "find_dotenv", _always_finding(dotenv))
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        loaded = _dotenv.load_into_environ(("OPENROUTER_API_KEY",), start=tmp_path)
        assert loaded == dotenv
        import os

        assert os.environ["OPENROUTER_API_KEY"] == "sk-from-file"

    @staticmethod
    def test_explicit_env_wins_over_file(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An explicit env var is preserved when the file has a different value."""
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=from-file", encoding="utf-8")
        monkeypatch.setattr(_dotenv, "find_dotenv", _always_finding(dotenv))
        monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
        _ = _dotenv.load_into_environ(("OPENROUTER_API_KEY",), start=tmp_path)
        import os

        assert os.environ["OPENROUTER_API_KEY"] == "from-env"

    @staticmethod
    def test_ensure_loaded_is_idempotent(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``ensure_loaded`` only loads the file once per start path."""
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=once", encoding="utf-8")
        calls = {"n": 0}

        def _spy(_start: Path | None = None) -> Path | None:
            calls["n"] += 1
            return dotenv

        monkeypatch.setattr(_dotenv, "find_dotenv", _spy)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        _ = _dotenv.ensure_loaded(start=tmp_path)
        _ = _dotenv.ensure_loaded(start=tmp_path)
        _ = _dotenv.ensure_loaded(start=tmp_path)
        assert calls["n"] == 1

    @staticmethod
    def test_ensure_loaded_re_runs_after_reset_cache_for(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``reset_cache_for(start)`` allows re-loading the same start path.

        Regression test for the original bug: a single global ``_loaded``
        bool meant tests could not exercise the .env lookup again with
        a new tmp file at the same path. The cache must be keyed by
        ``start`` so a targeted reset re-triggers the load.

        Verifies the *call count* on the underlying ``find_dotenv`` spy
        rather than the resolved path, which keeps the test independent
        of cwd / monkeypatched walk behaviour.
        """
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=once", encoding="utf-8")
        calls = {"n": 0}

        def _spy(_start: Path | None = None) -> Path | None:
            calls["n"] += 1
            return dotenv

        monkeypatch.setattr(_dotenv, "find_dotenv", _spy)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        start = tmp_path
        # First call walks; subsequent calls with the same start are cached.
        _ = _dotenv.ensure_loaded(start=start)
        _ = _dotenv.ensure_loaded(start=start)
        _ = _dotenv.ensure_loaded(start=start)
        assert calls["n"] == 1

        # Resetting the cache for *start* should allow one more walk.
        _dotenv.reset_cache_for(start)
        _ = _dotenv.ensure_loaded(start=start)
        assert calls["n"] == 2

        # Without a second reset, the new entry is cached again.
        _ = _dotenv.ensure_loaded(start=start)
        assert calls["n"] == 2

        # And a different start is cached independently — resetting one
        # must not affect the other.
        other_start = tmp_path / "other"
        other_start.mkdir()
        _ = _dotenv.ensure_loaded(start=other_start)
        _ = _dotenv.ensure_loaded(start=other_start)
        assert calls["n"] == 3
        _dotenv.reset_cache_for(start)
        _ = _dotenv.ensure_loaded(start=start)  # walks again
        _ = _dotenv.ensure_loaded(start=other_start)  # still cached
        assert calls["n"] == 4

    @staticmethod
    def test_reset_cache_wipes_everything(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``reset_cache()`` (no arg) wipes every cached start."""
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=initial", encoding="utf-8")
        calls = {"n": 0}

        def _spy(start: Path | None = None) -> Path | None:
            del start
            calls["n"] += 1
            return dotenv

        monkeypatch.setattr(_dotenv, "find_dotenv", _spy)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

        _ = _dotenv.ensure_loaded(start=tmp_path)  # cached
        _ = _dotenv.ensure_loaded(start=tmp_path)  # cached
        assert calls["n"] == 1
        _dotenv.reset_cache()
        _ = _dotenv.ensure_loaded(start=tmp_path)  # re-walked
        assert calls["n"] == 2

    @staticmethod
    def test_is_configured_loads_dotenv(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``is_configured()`` triggers the lazy .env load."""
        dotenv = tmp_path / ".env"
        _ = dotenv.write_text("OPENROUTER_API_KEY=sk-from-file", encoding="utf-8")
        monkeypatch.setattr(_dotenv, "find_dotenv", _always_finding(dotenv))
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        assert OpenAIProvider().is_configured() is True
        import os

        assert os.environ["OPENROUTER_API_KEY"] == "sk-from-file"
