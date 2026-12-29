"""Shared fixtures for pykissembed's own tests (and downstream consumers)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pykissembed.baselines_engine import BaselineEnvelope, save_envelope
from pykissembed.config import PyqtestConfig, load_config

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pykissembed.baselines_engine import JsonValue


# pytest offers these fixtures only to tests collected from inside the package,
# such as pykissembed/checks. The repository's own tests/ folder cannot see them.


# Session scope is safe because PyqtestConfig is frozen: no test can change it.
@pytest.fixture(scope="session")
def pykissembed_config() -> PyqtestConfig:
    """Load the ``[tool.pykissembed]`` config.

    Returns
    -------
    PyqtestConfig
        Configuration loaded via :func:`load_config` for the current
        working directory.
    """
    return load_config()


@pytest.fixture
def baseline_factory(tmp_path: Path) -> Callable[..., Path]:
    """Return a factory that writes a v1 envelope to a temp file.

    Parameters
    ----------
    tmp_path : Path
        Per-test temporary directory the factory writes envelopes under.

    Returns
    -------
    Callable[..., Path]
        A ``_make(kind, data, *, name="baseline.json")`` callable that
        writes a v1 envelope under ``tmp_path`` and returns its path.
    """

    def _make(kind: str, data: Mapping[str, JsonValue], *, name: str = "baseline.json") -> Path:
        """Write a v1 envelope under ``tmp_path`` and return its path.

        Parameters
        ----------
        kind : str
            Envelope ``kind`` value.
        data : Mapping[str, JsonValue]
            Envelope payload; copied into a new dict before saving.
        name : str
            File name to create under ``tmp_path``.

        Returns
        -------
        Path
            Path of the written baseline file.
        """
        path = tmp_path / name
        # The envelope needs a real dict, but callers may pass any Mapping.
        # save_envelope checks the schema, so an invalid payload fails here.
        save_envelope(path, BaselineEnvelope(kind=kind, data=dict(data)))
        return path

    return _make
