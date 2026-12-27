"""Tests for the typed access to decoded JSON."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import pykissembed
from pykissembed._typed_json import is_json_list, is_json_object, is_object_dict, load_json


@pytest.mark.parametrize("text", ['{"a": [1, null]}', b'{"a": [1, null]}'])
def test_load_json_decodes_text_and_bytes(text: str | bytes) -> None:
    """The typed alias decodes like ``json.loads``."""
    assert load_json(text) == {"a": [1, None]}


@pytest.mark.parametrize(
    ("value", "any_dict", "json_object", "json_list"),
    [
        ({}, True, True, False),
        ({"a": 1}, True, True, False),
        ({"a": 1, 2: 3}, True, False, False),
        ([], False, False, True),
        ([{"a": 1}, None], False, False, True),
        (("a", 1), False, False, False),
        ("text", False, False, False),
        (None, False, False, False),
    ],
)
def test_guards_accept_only_what_they_claim(
    value: object, *, any_dict: bool, json_object: bool, json_list: bool
) -> None:
    """A dict with other keys is no JSON object, and a tuple is no JSON list."""
    assert is_object_dict(value) is any_dict
    assert is_json_object(value) is json_object
    assert is_json_list(value) is json_list


def test_no_module_shadows_the_standard_library() -> None:
    """Module names stay clear of the standard library's.

    The package folder can be first on ``sys.path``. A ``_json.py`` in it was
    imported in place of the standard library's own ``_json`` on Python 3.12.
    """
    folder = Path(pykissembed.__file__).parent
    names = {path.stem for path in folder.iterdir() if path.is_dir() or path.suffix == ".py"}
    assert "_typed_json" in names
    assert names.isdisjoint(sys.stdlib_module_names)
