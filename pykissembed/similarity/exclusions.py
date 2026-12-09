"""Structural exclusions for similarity comparisons.

Shared between the pair/neighbor violation check
(``pykissembed.similarity.checks``) and the refactor-priority recommendation
(``pykissembed.similarity.refactor_index``). Both consult the same rule so a
method is never treated as a genuine near-duplicate of the class that
encloses it.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePath
from typing import TYPE_CHECKING

from pykissembed.config import get_config

if TYPE_CHECKING:
    from pykissembed.similarity.types import FunctionInfo

_EXCLUSION_PAIR_SIZE = 2
# Python `class X` and TypeScript `class X` / `abstract class X`.
# ponytail: a decorated TypeScript class starts with `@` and is missed;
# match past decorators if that shows up as a false positive.
_CLASS_START = re.compile(r"(?:abstract\s+)?class\s")


def is_excluded_pair(
    func_a: FunctionInfo,
    func_b: FunctionInfo,
    excluded_file_pairs: list[list[str]],
    excluded_function_pairs: list[list[str]],
    class_function_proximity: int = 0,
) -> bool:
    """Check whether a pair is configured or structurally excluded.

    Parameters
    ----------
    func_a, func_b : FunctionInfo
        The pair under comparison.
    excluded_file_pairs : list[list[str]]
        Two-element substring pairs matched against the two files' names.
    excluded_function_pairs : list[list[str]]
        Two-element substring pairs matched against the two functions'
        ``"{file}:{name}"`` keys.
    class_function_proximity : int
        Maximum non-blank, non-comment source lines allowed between an
        enclosing class and a nearby function for the pair to be treated
        as structurally related.

    Returns
    -------
    bool
        True if the pair is excluded, False otherwise.
    """
    # Check file-level exclusions
    for pair in excluded_file_pairs:
        if len(pair) != _EXCLUSION_PAIR_SIZE:
            continue
        pattern_a, pattern_b = pair
        if (pattern_a in func_a.file and pattern_b in func_b.file) or (
            pattern_b in func_a.file and pattern_a in func_b.file
        ):
            return True

    # Check function-level exclusions
    func_a_key = f"{func_a.file}:{func_a.name}"
    func_b_key = f"{func_b.file}:{func_b.name}"
    for pair in excluded_function_pairs:
        if len(pair) != _EXCLUSION_PAIR_SIZE:
            continue
        pattern_a, pattern_b = pair
        if (pattern_a in func_a_key and pattern_b in func_b_key) or (
            pattern_b in func_a_key and pattern_a in func_b_key
        ):
            return True

    # Python and TypeScript cannot share an implementation, so a
    # cross-language near-duplicate is nothing a refactor can act on.
    if (PurePath(func_a.file).suffix == ".py") != (PurePath(func_b.file).suffix == ".py"):
        return True

    return _is_class_member_pair(func_a, func_b, class_function_proximity)


def _is_class_member_pair(
    func_a: FunctionInfo, func_b: FunctionInfo, class_function_proximity: int
) -> bool:
    """Return whether a class and a function sit together in one file.

    Parameters
    ----------
    func_a, func_b : FunctionInfo
        The pair under comparison.
    class_function_proximity : int
        Maximum non-blank, non-comment source lines allowed between the two.

    Returns
    -------
    bool
        True when one is a class that contains, or sits within the allowed
        distance of, the other.
    """
    # A class naturally contains its methods' source. Comparing the class
    # block with one of those methods produces a structural false positive;
    # nearby class/function pairs have the same property in small test files.
    is_class_a = bool(_CLASS_START.match(func_a.text.lstrip()))
    is_class_b = bool(_CLASS_START.match(func_b.text.lstrip()))
    if func_a.file != func_b.file or is_class_a == is_class_b:
        return False

    first, second = sorted((func_a, func_b), key=lambda func: func.start_line)
    if first.end_line >= second.start_line:
        return class_function_proximity >= 0

    source_file = Path(first.file)
    if not source_file.is_absolute():
        source_file = get_config().root / source_file
    try:
        source_lines = source_file.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False

    comment_starts = ("#",) if source_file.suffix == ".py" else ("//", "/*", "*")
    code_lines_between = sum(
        bool(stripped := line.strip()) and not stripped.startswith(comment_starts)
        for line in source_lines[first.end_line : second.start_line - 1]
    )
    return code_lines_between <= class_function_proximity
