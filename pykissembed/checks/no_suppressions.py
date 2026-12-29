"""Reject static-analysis suppressions, typing casts and ``Any`` in consumer source.

The check scans every source file of the configured languages under the
consumer project root, including standalone scripts outside the configured
pykissembed source paths. Test, environment, dependency, build, VCS, and
tool-cache directories are excluded. Comments are tokenized (or parsed, for
TypeScript) so directive-like text in strings and docstrings is not reported,
while typing casts are resolved from their actual imports.

``typing.Any`` is reported wherever it is imported or used, under any name and
inside quoted annotations. The built-in function ``any`` is reported only where
it stands for a type, as in ``x: any`` or ``dict[str, any]``; calling it is fine.

TypeScript's equivalents are ``@ts-ignore``/``@ts-expect-error``/``@ts-nocheck``,
``eslint-disable*`` and ``biome-ignore`` comments, and casts that erase the
type: ``x as any``, ``<any>x`` and ``x as unknown as T``. TypeScript's explicit
``: any`` annotations are not casts and are left to the lint gate.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import PurePath
from typing import TYPE_CHECKING

import pytest

from pykissembed import lang_ts
from pykissembed.config import get_config
from pykissembed.paths import is_test_path

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from tree_sitter import Node

_EXCLUDED_DIR_NAMES = frozenset({
    ".basedpyright",
    ".eggs",
    ".env",
    ".git",
    ".hg",
    ".mypy_cache",
    ".nox",
    ".pykissembed_cache",
    ".pyright",
    ".pytest_cache",
    ".ruff_cache",
    ".svn",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "site-packages",
    # Tests are exempt by policy: a suppression in a test is usually pinning
    # deliberately-broken input, not hiding a real diagnostic.
    "tests",
    "__tests__",
    "venv",
})
_TYPE_IGNORE_PATTERN = re.compile(r"\btype\s*:\s*ignore\b", re.IGNORECASE)
_NOQA_PATTERN = re.compile(r"\bnoqa\b", re.IGNORECASE)
_RUFF_IGNORE_PATTERN = re.compile(r"\bruff\s*:\s*ignore\b", re.IGNORECASE)
_PYRIGHT_IGNORE_PATTERN = re.compile(r"\bpyright\s*:\s*ignore\b", re.IGNORECASE)
_TY_IGNORE_PATTERN = re.compile(r"\bty\s*:\s*ignore\b", re.IGNORECASE)
_MYPY_IGNORE_PATTERN = re.compile(r"\bmypy\s*:\s*ignore-errors\b", re.IGNORECASE)
_TYPING_MODULES = frozenset({"typing", "typing_extensions"})
_BUILTIN_MODULES = frozenset({"builtins"})
_TS_DIRECTIVES = (
    (re.compile(r"@ts-ignore\b"), "ts-ignore"),
    (re.compile(r"@ts-expect-error\b"), "ts-expect-error"),
    (re.compile(r"@ts-nocheck\b"), "ts-nocheck"),
    (re.compile(r"\beslint-disable"), "eslint-disable"),
    (re.compile(r"\bbiome-ignore\b"), "biome-ignore"),
)
# An `as` cast's named children are its value and its target type;
# `x as const` has only the value.
_VALUE_AND_TYPE = 2
_PY_ONLY = frozenset({".py"})


@dataclass(frozen=True, order=True, slots=True)
class _Violation:
    """One forbidden suppression directive, typing cast or ``Any``."""

    path: str
    line: int
    column: int
    kind: str
    source: str


def _iter_project_files(root: Path, suffixes: frozenset[str]) -> Iterator[Path]:
    """Yield project source files outside excluded directories.

    Unlike :func:`pykissembed.paths.iter_source_files`, dunder files such as
    ``__init__.py`` are scanned: a suppression there hides diagnostics too.

    Parameters
    ----------
    root
        Consumer project root.
    suffixes
        Source suffixes of the configured languages.

    Yields
    ------
    Path
        Source files in deterministic path order. TypeScript declaration
        files (``.d.ts``) and colocated tests (``*.test.ts``) are skipped.
    """
    found: list[Path] = []
    for directory, dirnames, filenames in root.walk():
        # Pruned in place, so excluded trees such as node_modules are never
        # entered. Only *directory* names are matched: a module named
        # `tests.py` or `build.py` is still scanned.
        dirnames[:] = [
            d for d in dirnames if d not in _EXCLUDED_DIR_NAMES and not d.startswith(".")
        ]
        found.extend(directory / name for name in filenames if PurePath(name).suffix in suffixes)
    for path in sorted(found):
        if path.suffix != ".py" and (path.name.endswith(".d.ts") or is_test_path(path, root)):
            continue
        yield path


def _comment_violations(source: str, relative_path: str) -> list[_Violation]:
    """Return suppression directives found in *source*'s comments.

    Parameters
    ----------
    source
        Full text of the Python file.
    relative_path
        Project-relative path recorded on each violation.

    Returns
    -------
    list[_Violation]
        One entry per directive match, in token order.
    """
    violations: list[_Violation] = []
    # Scanning COMMENT tokens rather than raw lines is what keeps directive-like
    # text inside strings and docstrings from being reported as a violation.
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        # No break: one comment carrying both directives is reported twice, so
        # fixing it means removing both rather than rediscovering the second.
        for pattern, kind in (
            (_TYPE_IGNORE_PATTERN, "type-ignore"),
            (_NOQA_PATTERN, "noqa"),
            (_RUFF_IGNORE_PATTERN, "ruff-ignore"),
            (_PYRIGHT_IGNORE_PATTERN, "pyright-ignore"),
            (_TY_IGNORE_PATTERN, "ty-ignore"),
            (_MYPY_IGNORE_PATTERN, "mypy-ignore-errors"),
        ):
            if pattern.search(token.string):
                violations.append(
                    _Violation(
                        path=relative_path,
                        line=token.start[0],
                        # tokenize columns are 0-based; editors count from 1.
                        column=token.start[1] + 1,
                        kind=kind,
                        source=token.line.strip(),
                    )
                )
    return violations


def _violation_at(
    node: ast.expr | ast.alias, kind: str, relative_path: str, source_lines: list[str]
) -> _Violation:
    """Record one forbidden syntax node with its location and source line.

    Parameters
    ----------
    node
        The offending node.
    kind
        Name of the forbidden construct.
    relative_path
        Project-relative path recorded on the violation.
    source_lines
        The file's lines, used to quote the offending source.

    Returns
    -------
    _Violation
        The violation at the node's first line and column.
    """
    return _Violation(
        path=relative_path,
        line=node.lineno,
        # ast columns are 0-based; editors count from 1.
        column=node.col_offset + 1,
        kind=kind,
        source=source_lines[node.lineno - 1].strip(),
    )


def _from_import_names(node: ast.ImportFrom, target: str) -> set[str]:
    """Return the local names one ``from ... import ...`` binds to *target*.

    Parameters
    ----------
    node
        An ``ImportFrom`` already known to name the module that has *target*.
    target
        Name defined by that module.

    Returns
    -------
    set[str]
        Local names that refer to *target*; empty when the statement imports
        something else.
    """
    names: set[str] = set()
    for alias in node.names:
        if alias.name == target:
            names.add(alias.asname or alias.name)
        elif alias.name == "*":
            # A star import binds the target without ever naming it.
            names.add(target)
    return names


def _names_for(tree: ast.Module, target: str, modules: frozenset[str]) -> tuple[set[str], set[str]]:
    """Collect the names under which *target* is reachable in *tree*.

    Parameters
    ----------
    tree
        Parsed module to inspect.
    target
        Name defined by *modules*, such as ``cast``.
    modules
        Modules that define *target*.

    Returns
    -------
    tuple[set[str], set[str]]
        ``(direct_names, module_names)`` — bare names bound to *target*, and
        names bound to one of the *modules* for qualified ``module.target`` use.
    """
    direct_names: set[str] = set()
    module_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            module_names.update(
                alias.asname or alias.name for alias in node.names if alias.name in modules
            )
        elif isinstance(node, ast.ImportFrom) and node.module in modules:
            direct_names.update(_from_import_names(node, target))
    return direct_names, module_names


def _refers_to(node: ast.expr, target: str, names: tuple[set[str], set[str]]) -> bool:
    """Return whether *node* is a bare or qualified reference to *target*.

    Parameters
    ----------
    node
        Expression to inspect.
    target
        Name looked for on a module, such as ``cast``.
    names
        The result of :func:`_names_for` for *target*.

    Returns
    -------
    bool
        Whether the expression names the target directly, or through its module
        or any alias of it, e.g. ``typing.cast`` or ``import typing as t; t.cast``.
    """
    direct_names, module_names = names
    if isinstance(node, ast.Name):
        return node.id in direct_names
    return (
        isinstance(node, ast.Attribute)
        and node.attr == target
        and isinstance(node.value, ast.Name)
        and node.value.id in module_names
    )


def _cast_violations(
    tree: ast.Module,
    relative_path: str,
    source_lines: list[str],
) -> list[_Violation]:
    """Return every ``typing.cast`` call site in *tree*.

    Parameters
    ----------
    tree
        Parsed module to inspect.
    relative_path
        Project-relative path recorded on each violation.
    source_lines
        The file's lines, used to quote the offending source.

    Returns
    -------
    list[_Violation]
        One entry per cast call, in AST walk order.
    """
    # Imports are collected in a walk of their own before any call is examined:
    # a function-level `from typing import cast` can appear *after* the call
    # that uses it, so a single fused pass would miss those names.
    names = _names_for(tree, "cast", _TYPING_MODULES)
    return [
        _violation_at(node, "typing.cast", relative_path, source_lines)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and _refers_to(node.func, "cast", names)
    ]


def _typing_aliases(tree: ast.Module) -> dict[str, str]:
    """Map renamed typing imports back to their original names.

    Parameters
    ----------
    tree
        Parsed module to inspect.

    Returns
    -------
    dict[str, str]
        Local name to original, e.g. ``L`` to ``Literal`` for
        ``from typing import Literal as L``.
    """
    return {
        alias.asname: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module in _TYPING_MODULES
        for alias in node.names
        if alias.asname is not None
    }


def _special_form(node: ast.expr, aliases: dict[str, str]) -> str:
    """Return the typing name *node* refers to, such as ``Literal``.

    Parameters
    ----------
    node
        A name or a dotted name; other expressions have no typing name.
    aliases
        Renamed typing imports, from :func:`_typing_aliases`.

    Returns
    -------
    str
        The original name without its module, or an empty string.
    """
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    return node.attr if isinstance(node, ast.Attribute) else ""


def _quoted_type(node: ast.Constant) -> ast.expr | None:
    """Parse a quoted annotation such as ``"list[Any]"``.

    Parameters
    ----------
    node
        A constant found where a type is expected.

    Returns
    -------
    ast.expr | None
        The quoted expression, with every node placed at the string itself, or
        ``None`` when the constant is not a string holding an expression.
    """
    if not isinstance(node.value, str):
        return None
    try:
        # Parentheses allow the line breaks a triple-quoted annotation may have.
        quoted = ast.parse(f"({node.value})", mode="eval").body
    except SyntaxError:
        return None
    for child in ast.walk(quoted):
        _ = ast.copy_location(child, node)
    return quoted


def _type_names(node: ast.expr, aliases: dict[str, str], *, quoted: bool) -> Iterator[ast.expr]:
    """Yield the names that make up one type expression.

    Parameters
    ----------
    node
        Type expression, or part of one.
    aliases
        Renamed typing imports, from :func:`_typing_aliases`.
    quoted
        Whether strings hold types; an ordinary lookup such as ``row["any"]``
        looks like a generic type but its strings are data.

    Yields
    ------
    ast.expr
        Each name or dotted name. ``Literal`` values, ``Annotated`` metadata
        and calls are not types and are skipped.
    """
    parts: list[ast.expr] = []
    if isinstance(node, ast.Name | ast.Attribute):
        yield node
    elif isinstance(node, ast.Constant):
        parsed = _quoted_type(node) if quoted else None
        parts = [parsed] if parsed is not None else []
    elif isinstance(node, ast.Subscript):
        form = _special_form(node.value, aliases)
        if form == "Annotated" and isinstance(node.slice, ast.Tuple):
            parts = node.slice.elts[:1]
        elif form != "Literal":
            parts = [node.value, node.slice]
    elif isinstance(node, ast.Tuple | ast.List):
        parts = node.elts
    elif isinstance(node, ast.BinOp):
        parts = [node.left, node.right]
    elif isinstance(node, ast.Starred):
        parts = [node.value]
    for part in parts:
        yield from _type_names(part, aliases, quoted=quoted)


def _annotations(tree: ast.Module, aliases: dict[str, str]) -> Iterator[ast.expr]:
    """Yield every expression in *tree* that Python's syntax marks as a type.

    Parameters
    ----------
    tree
        Parsed module to inspect.
    aliases
        Renamed typing imports, from :func:`_typing_aliases`.

    Yields
    ------
    ast.expr
        Parameter, return and variable annotations, ``type`` statements,
        ``TypeAlias`` values, and type-parameter bounds and defaults.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found = [node.returns]
        elif isinstance(node, ast.arg):
            found = [node.annotation]
        elif isinstance(node, ast.TypeAlias):
            found = [node.value]
        elif isinstance(node, ast.AnnAssign):
            is_alias = _special_form(node.annotation, aliases) == "TypeAlias"
            found = [node.annotation, node.value if is_alias else None]
        elif isinstance(node, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple):
            # Child expressions cover both the bound and the default.
            found = [child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr)]
        else:
            continue
        yield from (expression for expression in found if expression is not None)


def _any_violations(
    tree: ast.Module,
    relative_path: str,
    source_lines: list[str],
) -> set[_Violation]:
    """Return every ``typing.Any``, and every built-in ``any`` used as a type.

    Parameters
    ----------
    tree
        Parsed module to inspect.
    relative_path
        Project-relative path recorded on each violation.
    source_lines
        The file's lines, used to quote the offending source.

    Returns
    -------
    set[_Violation]
        One entry per location; a set because annotations are visited twice.
    """
    aliases = _typing_aliases(tree)
    typing_any = _names_for(tree, "Any", _TYPING_MODULES)
    any_functions, builtin_modules = _names_for(tree, "any", _BUILTIN_MODULES)
    builtin_any = (any_functions | {"any"}, builtin_modules)

    found: list[tuple[ast.expr | ast.alias, str]] = []
    types = [
        name
        for annotation in _annotations(tree, aliases)
        for name in _type_names(annotation, aliases, quoted=True)
    ]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in _TYPING_MODULES:
            # The import counts too: re-exporting `Any` would hide its uses.
            found.extend((alias, "typing.Any") for alias in node.names if alias.name == "Any")
        elif isinstance(node, ast.Subscript):
            # Generic types also appear outside annotations: `Json = dict[str, any]`.
            types.extend(_type_names(node, aliases, quoted=False))
        elif (
            isinstance(node, ast.Name | ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and _refers_to(node, "Any", typing_any)
        ):
            found.append((node, "typing.Any"))
    for name in types:
        if _refers_to(name, "Any", typing_any):
            found.append((name, "typing.Any"))
        elif _refers_to(name, "any", builtin_any):
            found.append((name, "builtins.any"))
    return {_violation_at(node, kind, relative_path, source_lines) for node, kind in found}


def _erased_cast(node: Node) -> str | None:
    """Return the kind of type-erasing cast *node* is, if any.

    Parameters
    ----------
    node
        A TypeScript syntax node.

    Returns
    -------
    str | None
        ``"as-any"``, ``"as-unknown-as"`` or ``"angle-any"``; ``None`` for
        every other node, including a lone ``as unknown`` and ``as const``.
    """
    children = node.named_children
    if node.type == "type_assertion":
        return "angle-any" if lang_ts.node_text(children[0]) == "<any>" else None
    if node.type != "as_expression" or len(children) != _VALUE_AND_TYPE:
        return None
    value, target = children
    if lang_ts.node_text(target) == "any":
        return "as-any"
    while value.type == "parenthesized_expression" and value.named_children:
        value = value.named_children[0]
    inner = value.named_children
    if (
        value.type == "as_expression"
        and len(inner) == _VALUE_AND_TYPE
        and lang_ts.node_text(inner[1]) == "unknown"
    ):
        return "as-unknown-as"
    return None


def _typescript_violations(source: str, suffix: str, relative_path: str) -> list[_Violation]:
    """Return suppression comments and type-erasing casts in TypeScript *source*.

    Parameters
    ----------
    source
        Full text of the TypeScript or JavaScript file.
    suffix
        File suffix, selecting the grammar.
    relative_path
        Project-relative path recorded on each violation.

    Returns
    -------
    list[_Violation]
        One entry per directive match or cast, in source order.
    """
    # Split on "\n" only, as the parser counts rows: splitlines() would also
    # break on U+2028, which is legal inside a JavaScript string.
    lines = source.split("\n")
    violations: list[_Violation] = []
    for node in lang_ts.walk(lang_ts.parse(source, suffix).root_node):
        if node.type == "comment":
            text = lang_ts.node_text(node)
            kinds = [kind for pattern, kind in _TS_DIRECTIVES if pattern.search(text)]
        else:
            cast = _erased_cast(node)
            kinds = [cast] if cast is not None else []
        row, byte_column = node.start_point
        line = lines[row]
        # tree-sitter columns count bytes; editors count characters.
        column = len(line.encode()[:byte_column].decode(errors="replace")) + 1
        violations.extend(
            _Violation(relative_path, row + 1, column, kind, line.strip()) for kind in kinds
        )
    return violations


def _scan_file(py_file: Path, *, root: Path) -> list[_Violation]:
    """Return forbidden constructs found in one Python file.

    Parameters
    ----------
    py_file
        Python source file to inspect.
    root
        Consumer project root used to render a stable relative path.

    Returns
    -------
    list[_Violation]
        Token- and syntax-aware violations sorted by source location.
    """
    if py_file.suffix != ".py":
        relative = py_file.relative_to(root).as_posix()
        source = py_file.read_text(encoding="utf-8")
        return sorted(_typescript_violations(source, py_file.suffix, relative))
    # tokenize.open honours a PEP 263 coding declaration; Path.read_text()
    # would assume UTF-8 and mis-decode files that declare another encoding.
    with tokenize.open(py_file) as source_file:
        source = source_file.read()
    relative_path = py_file.relative_to(root).as_posix()
    tree = ast.parse(source, filename=str(py_file))

    violations = _comment_violations(source, relative_path)
    source_lines = source.splitlines()
    violations.extend(_cast_violations(tree, relative_path, source_lines))
    violations.extend(_any_violations(tree, relative_path, source_lines))
    # order=True on _Violation sorts by field declaration order, so this lands
    # in (path, line, column) order without an explicit key.
    return sorted(violations)


def _find_violations(root: Path, suffixes: frozenset[str] = _PY_ONLY) -> list[_Violation]:
    """Return all forbidden constructs below a consumer project root.

    Parameters
    ----------
    root
        Consumer project root to inspect.
    suffixes
        Source suffixes of the configured languages.

    Returns
    -------
    list[_Violation]
        Violations sorted by project-relative path and source location.
    """
    violations: list[_Violation] = []
    for py_file in _iter_project_files(root, suffixes):
        violations.extend(_scan_file(py_file, root=root))
    return sorted(violations)


@pytest.mark.lint
def test_no_suppressions_or_casts() -> None:
    """Consumer production code must not hide diagnostics or erase types."""
    config = get_config()
    root = config.root.resolve()
    try:
        violations = _find_violations(root, config.source_suffixes)
    except (OSError, SyntaxError, UnicodeError, tokenize.TokenError) as exc:
        pytest.fail(
            f"Suppression/cast scan could not inspect the consumer project: {exc}",
            pytrace=False,
        )

    if not violations:
        return

    details = "\n".join(
        f"  {item.path}:{item.line}:{item.column}: {item.kind}: {item.source}"
        for item in violations
    )
    pytest.fail(
        (
            "Suppression/cast gate failed. Remove every static-analysis ignore directive, "
            "typing cast and Any type from project source. In place of Any, use a specific "
            f"type, a generic, a Protocol or object:\n{details}"
        ),
        pytrace=False,
    )
