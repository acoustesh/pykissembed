"""Typed access to decoded JSON.

``json.loads`` returns ``Any`` and ``isinstance(value, dict)`` says nothing about
the keys and values, so neither gives a type checker anything to work with. These
helpers start from ``object`` and only claim what they have checked.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, TypeGuard

if TYPE_CHECKING:
    from collections.abc import Callable

# The same function, typed so that callers have to check what they decoded.
load_json: Callable[[str | bytes], object] = json.loads


def is_object_dict(value: object) -> TypeGuard[dict[object, object]]:
    """Return whether *value* is a dict, assuming nothing about its contents.

    Parameters
    ----------
    value : object
        Value to test.

    Returns
    -------
    bool
        ``True`` for a dict with any keys and values.
    """
    return isinstance(value, dict)


def is_json_object(value: object) -> TypeGuard[dict[str, object]]:
    """Return whether *value* is a dict whose keys are all strings.

    Parameters
    ----------
    value : object
        Decoded JSON or TOML, or any other untrusted value.

    Returns
    -------
    bool
        ``True`` for a JSON object; its values still have to be checked.
    """
    return is_object_dict(value) and all(isinstance(key, str) for key in value)


def is_json_list(value: object) -> TypeGuard[list[object]]:
    """Return whether *value* is a list, assuming nothing about its items.

    Parameters
    ----------
    value : object
        Decoded JSON or TOML, or any other untrusted value.

    Returns
    -------
    bool
        ``True`` for a list; its items still have to be checked.
    """
    return isinstance(value, list)
