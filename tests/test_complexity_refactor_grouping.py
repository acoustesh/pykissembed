"""Tests for grouping complexity violations into mandatory and not-necessary refactors."""

from pykissembed.checks.code_complexity import (
    _complexity_failure_message,
    _mandatory_refactor_keys,
)


def test_violations_grouped_by_mandatory_refactor() -> None:
    """A method over both limits is mandatory even when only its CC regressed."""
    current_cc = {"src/a.py:big": 30, "src/a.py:small": 22}
    current_cog = {"src/a.py:Cls::big": 40, "src/a.py:small": 50}
    mandatory = _mandatory_refactor_keys(current_cc, current_cog)
    assert mandatory == {"src/a.py:big"}

    message = _complexity_failure_message(
        [
            ("src/a.py:big", "src/a.py:3 - big() CC=30, exceeds 20"),
            ("src/a.py:small", "src/a.py:9 - small() CC=22, exceeds 20"),
        ],
        [("src/a.py:small", "src/a.py:9 - small() cognitive=50, exceeds 23")],
        cc_threshold=20,
        cog_threshold=23,
        mandatory=mandatory,
    )
    mandatory_part, not_necessary_part = message.split("Refactoring NOT necessary")
    assert mandatory_part.startswith("MANDATORY refactoring")
    assert "pykissembed-refactor" in mandatory_part
    assert "big()" in mandatory_part
    assert "small()" not in mandatory_part
    assert "small() CC=22" in not_necessary_part
    assert "small() cognitive=50" in not_necessary_part
    assert "big()" not in not_necessary_part
