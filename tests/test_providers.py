"""Tests for the Provider Protocol + registry."""

from __future__ import annotations

from importlib import metadata
from typing import TYPE_CHECKING

import pytest

import pykissembed.providers.registry as reg_mod
from pykissembed.providers import REGISTRY, Provider
from pykissembed.providers.registry import cache_key

if TYPE_CHECKING:
    from collections.abc import Sequence


class _TestProvider:
    """Small provider implementation used to exercise the public registry."""

    name: str = "test"
    model_id: str = "test/model"
    schema_version: str = "1"
    max_tokens: int = 256
    batch_size: int = 32

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one deterministic vector per input text.

        Returns
        -------
        list[list[float]]
            One length-derived vector for each input text.
        """
        return [[float(len(text))] for text in texts]

    def is_configured(self) -> bool:
        """Return whether this synthetic provider is ready.

        Returns
        -------
        bool
            Always ``True`` for this test implementation.
        """
        return True


class TestRegistry:
    """Tests for the ProviderRegistry."""

    def setup_method(self) -> None:
        """Start each test with an empty registry."""
        REGISTRY.clear()

    def teardown_method(self) -> None:
        """Restore the registry after each test."""
        REGISTRY.clear()

    @staticmethod
    def test_register_and_get() -> None:
        """register() then get() returns the same instance."""
        p = _TestProvider()
        assert isinstance(p, Provider)
        REGISTRY.register(p)
        assert REGISTRY.get("test") is p

    @staticmethod
    def test_register_overwrites() -> None:
        """Re-registering the same name overwrites the prior entry."""
        a = _TestProvider()
        b = _TestProvider()
        b.schema_version = "2"
        REGISTRY.register(a)
        REGISTRY.register(b)
        assert REGISTRY.get("test") is b
        registered = REGISTRY.get("test")
        assert isinstance(registered, _TestProvider)
        assert registered.schema_version == "2"

    @staticmethod
    def test_discover_handles_broken_entry_point(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A broken entry-point load is skipped silently."""

        class _BrokenEP:
            name: str = "broken"
            value: str = "no.such.module:thing"

            def load(self) -> None:
                msg = "boom"
                raise ImportError(msg)

        eps = [_BrokenEP()]

        def entry_points(*, group: str | None = None) -> list[_BrokenEP]:
            del group
            return eps

        monkeypatch.setattr(
            metadata,
            "entry_points",
            entry_points,
        )
        with pytest.warns(RuntimeWarning, match="failed to load provider"):
            registry = reg_mod.discover_all()
        assert len(registry) == 0
        assert "broken" not in registry

    @staticmethod
    def test_discover_isolates_provider_constructor_failure(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A provider constructor failure does not hide healthy extensions."""

        class _BrokenProvider:
            def __init__(self) -> None:
                msg = "constructor boom"
                raise RuntimeError(msg)

        class _EP:
            def __init__(self, name: str, value: object) -> None:
                self.name: str = name
                self.value: object = value

            def load(self) -> object:
                return self.value

        healthy = _TestProvider()

        def entry_points(*, group: str | None = None) -> list[_EP]:
            del group
            return [_EP("broken", _BrokenProvider), _EP("healthy", healthy)]

        monkeypatch.setattr(
            metadata,
            "entry_points",
            entry_points,
        )

        with pytest.warns(RuntimeWarning, match="constructor boom"):
            registry = reg_mod.discover_all()

        assert registry.get("test") is healthy

    @staticmethod
    def test_discover_lets_first_entry_point_override(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When two entry points share a name, the first-listed one wins.

        This matches the user-override semantics: a user-installed provider
        should override an earlier registration when its entry point is listed
        first in the metadata. ``discover()`` iterates entry points in
        **reverse** so the first one (override) is registered last,
        overwriting the second (stub).
        """

        class _StubProvider:
            name: str = "custom"
            model_id: str = "stub-model"
            schema_version: str = "1"
            max_tokens: int = 256
            batch_size: int = 32

            def embed(self, texts: Sequence[str]) -> list[list[float]]:
                del texts
                return []

            def is_configured(self) -> bool:
                return True

        class _OverrideProvider:
            name: str = "custom"
            model_id: str = "override-model"
            schema_version: str = "2"
            max_tokens: int = 512
            batch_size: int = 16

            def embed(self, texts: Sequence[str]) -> list[list[float]]:
                del texts
                return []

            def is_configured(self) -> bool:
                return True

        class _EP:
            def __init__(self, name: str, value: object) -> None:
                self.name: str = name
                self.value: object = value
                self.group: str = "pykissembed.providers"

            def load(self) -> object:
                # Return the instance directly so ``isinstance(instance, Provider)`` works
                return self.value

        eps = [
            _EP("custom", _OverrideProvider()),  # listed first → wins
            _EP("custom", _StubProvider()),
        ]

        def entry_points(*, group: str | None = None) -> list[_EP]:
            del group
            return eps

        REGISTRY.clear()
        monkeypatch.setattr(
            metadata,
            "entry_points",
            entry_points,
        )
        _ = reg_mod.discover_all()
        winner = REGISTRY.get("custom")
        assert isinstance(winner, _OverrideProvider)
        assert winner.model_id == "override-model"
        REGISTRY.clear()


class TestCacheKey:
    """Tests for the cache-key formatter."""

    @staticmethod
    def test_cache_key_format() -> None:
        """Cache keys include name, model, schema_version, and content hash."""
        p = _TestProvider()
        key = cache_key(p, "abc123")
        assert key == "test|test/model|1|abc123"

    @staticmethod
    def test_cache_key_differs_per_content() -> None:
        """Different content hashes produce different cache keys."""
        p = _TestProvider()
        assert cache_key(p, "a") != cache_key(p, "b")

    @staticmethod
    def test_cache_key_differs_per_schema_version() -> None:
        """Different schema versions produce different cache keys."""
        p = _TestProvider()
        v1 = cache_key(p, "h")
        p.schema_version = "2"
        v2 = cache_key(p, "h")
        assert v1 != v2
