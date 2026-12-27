"""Tests for :mod:`pykissembed.vscode_settings`."""

from __future__ import annotations

import re
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

from pykissembed._typed_json import is_json_list, is_json_object, load_json
from pykissembed.vscode_settings import sync_vscode_launch, sync_vscode_settings

if TYPE_CHECKING:
    from pathlib import Path

_DESIRED_ARGS = ["tests"]


def _tolerant_load(text: str) -> dict[str, object]:
    """Parse JSONC (comments + trailing commas) for assertions only.

    Returns
    -------
    dict[str, object]
        Parsed settings data.

    Raises
    ------
    ValueError
        If the parsed settings are not an object with string keys.
    """
    no_line_comments = re.sub(r"//[^\n]*", "", text)
    no_block_comments = re.sub(r"/\*.*?\*/", "", no_line_comments, flags=re.DOTALL)
    no_trailing_commas = re.sub(r",(\s*[}\]])", r"\1", no_block_comments)
    parsed = load_json(no_trailing_commas)
    if not is_json_object(parsed):
        msg = "VS Code settings must be a JSON object with string keys"
        raise ValueError(msg)
    return parsed


def _config_names(text: str) -> list[object]:
    """Read the name of every debug configuration in *text*, a ``launch.json``.

    Returns
    -------
    list[object]
        Configuration names, in file order.
    """
    configs = _tolerant_load(text)["configurations"]
    assert is_json_list(configs)
    names: list[object] = []
    for config in configs:
        assert is_json_object(config)
        names.append(config["name"])
    return names


class TestCreatesFile:
    """When .vscode/settings.json (or .vscode/ itself) is missing."""

    @staticmethod
    def test_creates_vscode_dir_and_settings_file(tmp_path: Path) -> None:
        """No .vscode/ directory at all -> both are created with desired keys."""
        messages = sync_vscode_settings(tmp_path, force=False)

        settings_path = tmp_path / ".vscode" / "settings.json"
        assert settings_path.exists()
        data = _tolerant_load(settings_path.read_text())
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert data["python.testing.pytestEnabled"] is True
        assert any("pytestArgs" in m for m in messages)
        assert any("pytestEnabled" in m for m in messages)

    @staticmethod
    def test_creates_settings_file_when_vscode_dir_already_exists(tmp_path: Path) -> None:
        """.vscode/ exists but has no settings.json -> file is created."""
        (tmp_path / ".vscode").mkdir()

        _ = sync_vscode_settings(tmp_path, force=False)

        settings_path = tmp_path / ".vscode" / "settings.json"
        data = _tolerant_load(settings_path.read_text())
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert data["python.testing.pytestEnabled"] is True


class TestInsertsMissingKeys:
    """Existing settings.json without the pykissembed keys."""

    @staticmethod
    def test_inserts_missing_keys_preserving_comments_and_trailing_comma(
        tmp_path: Path,
    ) -> None:
        """Unrelated keys, a // comment, and a trailing comma all survive untouched."""
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        settings_path = vscode_dir / "settings.json"
        original = dedent(
            """\
            {
              // keep me
              "editor.formatOnSave": true,
            }
            """,
        )
        _ = settings_path.write_text(original)

        messages = sync_vscode_settings(tmp_path, force=False)

        text = settings_path.read_text()
        assert "// keep me" in text
        assert '"editor.formatOnSave": true' in text
        data = _tolerant_load(text)
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert data["python.testing.pytestEnabled"] is True
        assert data["editor.formatOnSave"] is True
        assert any("Added" in m and "pytestArgs" in m for m in messages)


class TestAlreadyInSync:
    """Existing settings.json already has the desired values."""

    @staticmethod
    def test_noop_when_already_in_sync(tmp_path: Path) -> None:
        """File content is left byte-for-byte identical."""
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        settings_path = vscode_dir / "settings.json"
        original = dedent(
            """\
            {
              "python.testing.pytestArgs": ["tests"],
              "python.testing.pytestEnabled": true
            }
            """,
        )
        _ = settings_path.write_text(original)

        messages = sync_vscode_settings(tmp_path, force=False)

        assert settings_path.read_text() == original
        assert any("already in sync" in m for m in messages)


class TestConflictingValues:
    """Existing settings.json has different values for the pykissembed keys."""

    @staticmethod
    def _write_conflicting(tmp_path: Path) -> Path:
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        settings_path = vscode_dir / "settings.json"
        original = dedent(
            """\
            {
              "foo": "bar",
              "python.testing.pytestArgs": ["tests", "-v", "--tb=short"],
              "python.testing.pytestEnabled": true
            }
            """,
        )
        _ = settings_path.write_text(original)
        return settings_path

    def test_conflict_without_force_leaves_file_untouched(self, tmp_path: Path) -> None:
        """No --force -> conflicting key is left alone, warning is returned."""
        settings_path = self._write_conflicting(tmp_path)
        original = settings_path.read_text()

        messages = sync_vscode_settings(tmp_path, force=False)

        assert settings_path.read_text() == original
        assert any("pytestArgs" in m and "--force" in m for m in messages)

    def test_conflict_with_force_overwrites_only_target_keys(self, tmp_path: Path) -> None:
        """--force -> conflicting keys are overwritten, unrelated keys survive."""
        settings_path = self._write_conflicting(tmp_path)

        _ = sync_vscode_settings(tmp_path, force=True)

        text = settings_path.read_text()
        assert '"foo": "bar"' in text
        data = _tolerant_load(text)
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert data["python.testing.pytestEnabled"] is True
        assert data["foo"] == "bar"


_LEGACY_ARGS = [
    '["tests", "--pykissembed-all"]',
    '["tests", "--pykissembed-all", "--cached-only"]',
]


class TestLegacyGeneratedArgs:
    """VS Code pytest args generated by earlier releases (forced ``--pykissembed-all``)."""

    @staticmethod
    def _write_legacy_settings(tmp_path: Path, legacy_args: str) -> Path:
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        settings_path = vscode_dir / "settings.json"
        text = (
            "{\n"
            '  "editor.formatOnSave": true,\n'
            f'  "python.testing.pytestArgs": {legacy_args},\n'
            '  "python.testing.pytestEnabled": true\n'
            "}\n"
        )
        _ = settings_path.write_text(text)
        return settings_path

    @pytest.mark.parametrize("legacy_args", _LEGACY_ARGS)
    def test_legacy_generated_args_are_migrated_without_force(
        self, tmp_path: Path, legacy_args: str
    ) -> None:
        """Normal sync drops the legacy generated ``--pykissembed-all`` argument."""
        settings_path = self._write_legacy_settings(tmp_path, legacy_args)

        messages = sync_vscode_settings(tmp_path, force=False)

        data = _tolerant_load(settings_path.read_text())
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert any("Migrated" in message and "pykissembed-all" in message for message in messages)

    @pytest.mark.parametrize("legacy_args", _LEGACY_ARGS)
    def test_force_replaces_legacy_args_only(self, tmp_path: Path, legacy_args: str) -> None:
        """Forced sync migrates pytest args while preserving unrelated settings."""
        settings_path = self._write_legacy_settings(tmp_path, legacy_args)

        _ = sync_vscode_settings(tmp_path, force=True)

        data = _tolerant_load(settings_path.read_text())
        assert data["python.testing.pytestArgs"] == _DESIRED_ARGS
        assert data["editor.formatOnSave"] is True


class TestUnparseableFile:
    """Existing settings.json that can't be understood even tolerantly."""

    @staticmethod
    def test_unparseable_file_left_untouched_with_warning(tmp_path: Path) -> None:
        """A broken file is never touched -- warn instead of risking corruption."""
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        settings_path = vscode_dir / "settings.json"
        original = "{ this is not valid json at all ["
        _ = settings_path.write_text(original)

        messages = sync_vscode_settings(tmp_path, force=False)

        assert settings_path.read_text() == original
        assert any("Could not parse" in m for m in messages)


class TestSyncLaunch:
    """``.vscode/launch.json`` gets pykissembed's debug configurations merged in."""

    @staticmethod
    def test_creates_launch_file(tmp_path: Path) -> None:
        """A missing launch.json is created with all three configurations."""
        _ = sync_vscode_launch(tmp_path)

        assert _config_names((tmp_path / ".vscode" / "launch.json").read_text()) == [
            "Pytest: debug test",
            "pykissembed: all gates",
            "pykissembed: docstring and comment audits",
        ]

    @staticmethod
    def test_merges_into_jsonc_keeping_existing_and_is_idempotent(tmp_path: Path) -> None:
        """Existing configs and comments survive; a second sync changes nothing."""
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        launch_path = vscode_dir / "launch.json"
        _ = launch_path.write_text(
            dedent(
                """\
                {
                    // keep me
                    "version": "0.2.0",
                    "configurations": [
                        {"name": "Mine", "type": "debugpy", "request": "launch",
                         "purpose": ["debug-test"]},
                    ]
                }
                """
            )
        )

        _ = sync_vscode_launch(tmp_path)
        merged = launch_path.read_text()
        _ = sync_vscode_launch(tmp_path)

        assert launch_path.read_text() == merged
        assert "// keep me" in merged
        # The existing debug-test config wins, so ours is not added.
        assert _config_names(merged) == [
            "pykissembed: all gates",
            "pykissembed: docstring and comment audits",
            "Mine",
        ]

    @staticmethod
    def test_unparseable_launch_left_untouched(tmp_path: Path) -> None:
        """A broken launch.json is never touched."""
        vscode_dir = tmp_path / ".vscode"
        vscode_dir.mkdir()
        launch_path = vscode_dir / "launch.json"
        _ = launch_path.write_text("{ nope [")

        messages = sync_vscode_launch(tmp_path)

        assert launch_path.read_text() == "{ nope ["
        assert any("leaving it untouched" in m for m in messages)
