"""Parse TypeScript and JavaScript sources into the units pykissembed measures.

tree-sitter plays the role that :mod:`ast` plays for Python: it turns a
``.ts``/``.tsx``/``.js``/``.mjs`` file into named functions and classes with
their JSDoc, executable line count, cyclomatic and cognitive complexity, and a
comment-free token text for similarity hashing.

All positions come from the syntax tree, which counts rows on newlines only:
``str.splitlines`` would also split on U+2028/U+2029, which are legal inside
JavaScript strings, and shift every later line number.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import tree_sitter_typescript
from tree_sitter import Language, Node, Parser, Tree

from pykissembed.paths import warn_non_utf8

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_TS = Language(tree_sitter_typescript.language_typescript())
_TSX = Language(tree_sitter_typescript.language_tsx())
# `.ts` must not use the TSX grammar: there `<T>x` casts and `<T>(x) => x`
# generic arrows are read as JSX. Plain JavaScript may hold JSX, so it does.
_TS_SUFFIXES = frozenset({".ts", ".mts", ".cts"})

_DECLARATIONS = frozenset({
    "function_declaration",
    "generator_function_declaration",
    "class_declaration",
    "abstract_class_declaration",
    "method_definition",
})
_CLASSES = frozenset({"class_declaration", "abstract_class_declaration"})
_FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "generator_function"})
_BINDINGS = frozenset({"variable_declarator", "public_field_definition", "pair"})
_BINDING_NAME_FIELD = {
    "variable_declarator": "name",
    "public_field_definition": "name",
    "pair": "key",
}

_BRANCHES = frozenset({
    "if_statement",
    "for_statement",
    "for_in_statement",
    "while_statement",
    "do_statement",
    "catch_clause",
    "ternary_expression",
})
_LOGICAL_OPERATORS = frozenset({"&&", "||", "??"})
_LOGICAL_ASSIGNMENTS = frozenset({"&&=", "||=", "??="})
# Cognitive complexity: structures that cost 1 + their nesting depth.
_NESTED_INCREMENTS = (_BRANCHES - {"if_statement"}) | {"switch_statement"}
# Child fields whose contents sit one nesting level deeper than the parent.
_NESTED_FIELDS = frozenset({"body", "consequence", "alternative"})
_NESTING_PARENTS = _NESTED_INCREMENTS | _FUNCTION_VALUES | {"if_statement"}


@dataclass(frozen=True, slots=True)
class Unit:
    """One named function or class, with the measurements every gate needs.

    Attributes
    ----------
    name
        Dotted qualified name, e.g. ``"Inputs.handleReopen"`` or ``"api.get"``.
    kind
        ``"function"`` or ``"class"``.
    start_line, end_line
        1-based line span of the declaration (not its JSDoc).
    text
        Declaration source.
    jsdoc
        The attached ``/** ... */`` block, or ``""``.
    signature
        Declaration source up to its body.
    comments
        Non-JSDoc comments inside the declaration, in source order.
    loc
        Lines holding at least one non-comment token.
    cc, cog
        Cyclomatic and cognitive complexity; ``0`` for classes.
    ast_text
        Space-joined non-comment tokens: insensitive to comments and layout.
    """

    name: str
    kind: str
    start_line: int
    end_line: int
    text: str
    jsdoc: str
    signature: str
    comments: tuple[str, ...]
    loc: int
    cc: int
    cog: int
    ast_text: str


def parse(source: str, suffix: str) -> Tree:
    """Parse *source* with the grammar its file suffix calls for.

    Parameters
    ----------
    source : str
        File contents.
    suffix : str
        File suffix such as ``".tsx"``; ``.ts``/``.mts``/``.cts`` select the
        TypeScript grammar, every other suffix the TSX grammar.

    Returns
    -------
    Tree
        The syntax tree. Syntax errors are recovered locally, never raised.
    """
    # A fresh Parser per call: parsers are not thread-safe, and the
    # refactor-index maps are built in worker threads.
    return Parser(_TS if suffix in _TS_SUFFIXES else _TSX).parse(source.encode())


def walk(node: Node) -> Iterator[Node]:
    """Yield *node* and every descendant in source order.

    Parameters
    ----------
    node : Node
        Subtree root.

    Yields
    ------
    Node
        Each node, pre-order. Iterative, so long ``a + b + ...`` chains
        cannot hit the recursion limit.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def node_text(node: Node | None) -> str:
    """Return the source text of *node*, or ``""`` when absent.

    Parameters
    ----------
    node : Node | None
        Node to read.

    Returns
    -------
    str
        The node's text decoded as UTF-8.
    """
    if node is None or node.text is None:
        return ""
    return node.text.decode(errors="replace")


def _binding(node: Node) -> Node | None:
    """Return the declarator, class field, or object pair naming a function value.

    Looks through one wrapping call, so ``const Panel = memo(() => ...)`` and
    ``const onSave = useCallback(async () => ..., [])`` take the bound name.

    Parameters
    ----------
    node : Node
        An arrow function or function expression.

    Returns
    -------
    Node | None
        The binding node, or ``None`` for an anonymous callback.
    """
    value = node
    parent = node.parent
    # Only a call's first argument is the wrapped function: in
    # `useCallback(fn, deps)` or `memo(Component, areEqual)` later
    # arguments are options, not the value being named.
    if (
        parent is not None
        and parent.type == "arguments"
        and parent.named_children[:1] == [node]
        and parent.parent is not None
        and parent.parent.type == "call_expression"
    ):
        value = parent.parent
        parent = value.parent
    if parent is None or parent.type not in _BINDINGS:
        return None
    # Only the bound value counts: `{[key]: x}` keys and `x = y` names are not.
    return parent if parent.child_by_field_name("value") == value else None


def _binding_name(binding: Node) -> str:
    """Return the identifier a binding introduces, without string quotes.

    Parameters
    ----------
    binding : Node
        A ``variable_declarator``, ``public_field_definition`` or ``pair``.

    Returns
    -------
    str
        The bound name; ``""`` for destructuring patterns.
    """
    target = binding.child_by_field_name(_BINDING_NAME_FIELD[binding.type])
    if target is None or target.type in {"object_pattern", "array_pattern"}:
        return ""
    return node_text(target).strip("\"'`")


def own_name(node: Node) -> str | None:
    """Return the name *node* declares, or ``None`` when it is not a unit.

    Parameters
    ----------
    node : Node
        Any syntax node.

    Returns
    -------
    str | None
        The unqualified name of a named function or class. An anonymous
        ``export default`` function is named ``"default"``.
    """
    if node.type in _DECLARATIONS:
        return node_text(node.child_by_field_name("name")) or None
    if node.type not in _FUNCTION_VALUES:
        return None
    binding = _binding(node)
    if binding is not None:
        return _binding_name(binding) or None
    # `export default () => ...` is a module's main entry point (often a
    # page component), too important to drop for want of a name.
    parent = node.parent
    return "default" if parent is not None and parent.type == "export_statement" else None


def _scope_name(node: Node) -> str | None:
    """Return the name *node* contributes to a nested unit's qualified name.

    Parameters
    ----------
    node : Node
        An ancestor of some unit.

    Returns
    -------
    str | None
        The ancestor's own unit name, or the name of a binding whose value is
        an object literal (``const api = { get() {...} }`` yields ``api``).
    """
    name = own_name(node)
    if name is not None:
        return name
    if node.type in _BINDINGS:
        value = node.child_by_field_name("value")
        if value is not None and value.type == "object":
            return _binding_name(node) or None
    return None


def _qualified_name(node: Node, name: str) -> str:
    """Prefix *name* with the names of every enclosing scope.

    Parameters
    ----------
    node : Node
        The unit node.
    name : str
        Its own name.

    Returns
    -------
    str
        Dotted name, outermost scope first.
    """
    parts = [name]
    ancestor = node.parent
    while ancestor is not None:
        # A function's own declarator yields None here (its value is the
        # function, not an object), so `const f = () => {}` is not `f.f`.
        scope = _scope_name(ancestor)
        if scope is not None:
            parts.append(scope)
        ancestor = ancestor.parent
    return ".".join(reversed(parts))


def _anchor(node: Node) -> Node:
    """Return the statement a unit's JSDoc is written above.

    Parameters
    ----------
    node : Node
        The unit node.

    Returns
    -------
    Node
        The ``export`` statement, variable declaration, or binding that
        directly follows the JSDoc block.
    """
    anchor = _binding(node) or node
    if anchor.type == "variable_declarator" and anchor.parent is not None:
        anchor = anchor.parent
    parent = anchor.parent
    return parent if parent is not None and parent.type == "export_statement" else anchor


def _jsdoc(node: Node) -> str:
    """Return the ``/** ... */`` block attached to a unit, or ``""``.

    Parameters
    ----------
    node : Node
        The unit node.

    Returns
    -------
    str
        The nearest JSDoc block before the unit's anchor. Decorators and
        ``//`` comments in between do not detach it, as in TypeScript.
    """
    previous = _anchor(node).prev_sibling
    while previous is not None and (
        previous.type == "decorator"
        or (previous.type == "comment" and not node_text(previous).startswith("/**"))
    ):
        previous = previous.prev_sibling
    if previous is not None and previous.type == "comment":
        return node_text(previous)
    return ""


def _measured(root: Node) -> Iterator[Node]:
    """Yield the nodes of *root* that count toward its own complexity.

    Parameters
    ----------
    root : Node
        A function unit.

    Yields
    ------
    Node
        Every descendant except those inside nested named units, which are
        measured on their own. Anonymous callbacks are included.
    """
    stack = list(reversed(root.children))
    while stack:
        current = stack.pop()
        if own_name(current) is not None:
            continue
        yield current
        stack.extend(reversed(current.children))


def _operator(node: Node) -> str:
    """Return the operator token of a binary or assignment expression.

    Parameters
    ----------
    node : Node
        Any syntax node.

    Returns
    -------
    str
        The ``operator`` field text, or ``""`` when *node* has none.
    """
    return node_text(node.child_by_field_name("operator"))


def _is_logical(node: Node) -> bool:
    """Return whether *node* is a short-circuit ``&&``, ``||`` or ``??`` expression.

    Parameters
    ----------
    node : Node
        Any syntax node.

    Returns
    -------
    bool
        ``True`` for a binary expression with a logical operator.
    """
    return node.type == "binary_expression" and _operator(node) in _LOGICAL_OPERATORS


def _is_decision(node: Node) -> bool:
    """Return whether *node* adds a path through its function.

    Parameters
    ----------
    node : Node
        Any syntax node.

    Returns
    -------
    bool
        ``True`` for a branch, loop, ``case``, ``catch``, ternary, or
        short-circuit operator, including ``&&=``, ``||=`` and ``??=``.
    """
    if node.type in _BRANCHES or node.type == "switch_case" or _is_logical(node):
        return True
    return (
        node.type == "augmented_assignment_expression" and _operator(node) in _LOGICAL_ASSIGNMENTS
    )


def _cyclomatic(root: Node) -> int:
    """Return McCabe complexity: one plus each decision point.

    Parameters
    ----------
    root : Node
        A function unit.

    Returns
    -------
    int
        1 plus every node of the unit for which :func:`_is_decision` holds.
    """
    return 1 + sum(1 for node in _measured(root) if _is_decision(node))


def _cognitive_increment(node: Node, nesting: int) -> int:
    """Return what *node* adds to cognitive complexity at a nesting depth.

    Parameters
    ----------
    node : Node
        Any node inside a function unit.
    nesting : int
        Structural nesting depth at *node*.

    Returns
    -------
    int
        SonarSource's increment: ``1 + nesting`` for branches and loops,
        ``1`` for ``else``, each new run of a logical operator, and a
        labelled jump, else ``0``. An ``else if`` is paid for by its ``else``.
    """
    parent = node.parent
    if node.type == "if_statement":
        return 0 if parent is not None and parent.type == "else_clause" else 1 + nesting
    if node.type in _NESTED_INCREMENTS:
        return 1 + nesting
    if node.type == "else_clause":
        return 1
    if _is_logical(node):
        # `a && b && c` is one run; `a && b || c` is two.
        continues_run = (
            parent is not None and _is_logical(parent) and _operator(parent) == _operator(node)
        )
        return 0 if continues_run else 1
    if node.type in {"break_statement", "continue_statement"}:
        return 1 if node.child_by_field_name("label") is not None else 0
    return 0


def _child_nesting(node: Node, index: int, nesting: int) -> int:
    """Return the nesting depth of ``node.children[index]``.

    Parameters
    ----------
    node : Node
        Parent node.
    index : int
        Child position.
    nesting : int
        Nesting depth at *node*.

    Returns
    -------
    int
        One deeper for the bodies of branches, loops, ``catch`` and nested
        anonymous functions. An ``else`` and the ``if`` of an ``else if``
        stay at the depth of the ``if`` they continue.
    """
    child = node.children[index]
    if node.type == "else_clause":
        return nesting if child.type == "if_statement" else nesting + 1
    if node.type == "if_statement" and child.type == "else_clause":
        return nesting
    return (
        nesting + 1
        if node.type in _NESTING_PARENTS and node.field_name_for_child(index) in _NESTED_FIELDS
        else nesting
    )


def _cognitive(root: Node) -> int:
    """Return SonarSource cognitive complexity, without the recursion term.

    Parameters
    ----------
    root : Node
        A function unit.

    Returns
    -------
    int
        Sum of :func:`_cognitive_increment` over the unit's own nodes.
    """
    total = 0
    # An explicit stack, not recursion: a long chain such as `a + b + c ...`
    # parses left-nested and can go deeper than Python's recursion limit.
    stack = [(child, 0) for child in root.children]
    while stack:
        node, nesting = stack.pop()
        # A nested named function is a unit with its own score, so it adds
        # nothing here; anonymous callbacks count toward this unit instead.
        if own_name(node) is not None:
            continue
        total += _cognitive_increment(node, nesting)
        stack.extend(
            (child, _child_nesting(node, index, nesting))
            for index, child in enumerate(node.children)
        )
    return total


def _leaves(node: Node) -> Iterator[Node]:
    """Return the tokens under *node*, skipping comments.

    Parameters
    ----------
    node : Node
        Subtree root.

    Returns
    -------
    Iterator[Node]
        Childless nodes other than comments, lazily, in source order.
    """
    return (leaf for leaf in walk(node) if leaf.child_count == 0 and leaf.type != "comment")


def _signature(node: Node) -> str:
    """Return the declaration text before its body, whitespace-collapsed.

    Parameters
    ----------
    node : Node
        The unit node.

    Returns
    -------
    str
        Text from the declaration start up to its ``body`` field, or the
        whole declaration when it has no body (expression-bodied arrows keep
        their expression as part of the signature).
    """
    # Only a block is a body to cut at; an arrow's expression body is short
    # and is what the function does, so it stays in the signature.
    body = node.child_by_field_name("body")
    end = (
        body.start_byte
        if body is not None and body.type in {"statement_block", "class_body"}
        else node.end_byte
    )
    raw = node.text or b""
    return " ".join(raw[: end - node.start_byte].decode(errors="replace").split())


def _unit(node: Node, name: str) -> Unit:
    """Measure one named function or class.

    Parameters
    ----------
    node : Node
        The unit node.
    name : str
        Its own (unqualified) name.

    Returns
    -------
    Unit
        The unit with every measurement filled in.
    """
    is_class = node.type in _CLASSES
    tokens = list(_leaves(node))
    # A token can span rows (a multi-line template string), and every row it
    # covers holds code.
    rows = {row for leaf in tokens for row in range(leaf.start_point.row, leaf.end_point.row + 1)}
    comments = tuple(
        node_text(child)
        for child in walk(node)
        if child.type == "comment" and not node_text(child).startswith("/**")
    )
    return Unit(
        name=_qualified_name(node, name),
        kind="class" if is_class else "function",
        start_line=node.start_point.row + 1,
        end_line=node.end_point.row + 1,
        text=node_text(node),
        jsdoc=_jsdoc(node),
        signature=_signature(node),
        comments=comments,
        loc=len(rows),
        cc=0 if is_class else _cyclomatic(node),
        cog=0 if is_class else _cognitive(node),
        ast_text=" ".join(node_text(leaf) for leaf in tokens),
    )


@dataclass(frozen=True, slots=True)
class ParsedFile:
    """A file's units plus where its first syntax error is, if any.

    Attributes
    ----------
    units
        Named functions and classes, in source order.
    error_line
        1-based line of the first unparsable region, or ``None``.
    """

    units: tuple[Unit, ...]
    error_line: int | None


def _first_error_line(tree: Tree) -> int | None:
    """Return the line of the first syntax error in *tree*, if any.

    Parameters
    ----------
    tree : Tree
        A parsed file.

    Returns
    -------
    int | None
        1-based line of the first ``ERROR`` or missing node, else ``None``.
    """
    if not tree.root_node.has_error:
        return None
    return next(
        (
            node.start_point.row + 1
            for node in walk(tree.root_node)
            if node.is_error or node.is_missing
        ),
        None,
    )


# ponytail: process-wide cache keyed by full source text; one entry per file,
# so a 2k-file repo holds roughly 3x its source size in memory.
@functools.lru_cache(maxsize=4096)
def analyse(source: str, suffix: str) -> ParsedFile:
    """Extract every named function and class from *source*.

    Results are cached on the source text, so the several gates that read
    the same file in one run parse it once.

    Parameters
    ----------
    source : str
        File contents.
    suffix : str
        File suffix selecting the grammar (see :func:`parse`).

    Returns
    -------
    ParsedFile
        Units in source order and the first syntax-error line. Overload
        signatures and ambient declarations have no body and are not units.
    """
    tree = parse(source, suffix)
    units: list[Unit] = []
    for node in walk(tree.root_node):
        name = own_name(node)
        if name is not None:
            units.append(_unit(node, name))
    return ParsedFile(tuple(units), _first_error_line(tree))


def function_complexities(path: Path, metric: str) -> list[tuple[str, int, int]]:
    """Return one complexity per function, shaped like the Python analysers' output.

    Parameters
    ----------
    path : Path
        TypeScript or JavaScript file.
    metric : str
        ``"cc"`` for cyclomatic complexity; anything else selects cognitive.

    Returns
    -------
    list[tuple[str, int, int]]
        ``(name, start_line, value)`` per function or method, as radon and
        complexipy report them for Python. Classes are not scored.
    """
    return [
        (unit.name, unit.start_line, unit.cc if metric == "cc" else unit.cog)
        for unit in file_units(path)
        if unit.kind == "function"
    ]


def comment_stats(source: str, suffix: str) -> tuple[int, int]:
    """Count a file's code lines and comment lines.

    Parameters
    ----------
    source : str
        File contents.
    suffix : str
        File suffix selecting the grammar (see :func:`parse`).

    Returns
    -------
    tuple[int, int]
        ``(code_lines, comment_lines)``: lines holding a token, and lines
        covered by ``//``, ``/* */`` or JSX ``{/* */}`` comments. A line with
        code and a trailing comment counts as both. JSDoc blocks are left out
        of both counts, as Python docstrings are.
    """
    code: set[int] = set()
    comments: set[int] = set()
    for node in walk(parse(source, suffix).root_node):
        rows = range(node.start_point.row, node.end_point.row + 1)
        if node.type == "comment":
            if not node_text(node).startswith("/**"):
                comments.update(rows)
        elif node.child_count == 0:
            code.update(rows)
    return len(code), len(comments)


def read_source(path: Path) -> str | None:
    """Read a source file as UTF-8, warning instead of raising on failure.

    Parameters
    ----------
    path : Path
        File to read.

    Returns
    -------
    str | None
        The contents, or ``None`` after :func:`warn_non_utf8` reports why.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        warn_non_utf8(path, exc)
        return None


def file_units(path: Path) -> tuple[Unit, ...]:
    """Return the units of one TypeScript or JavaScript file.

    Parameters
    ----------
    path : Path
        Source file.

    Returns
    -------
    tuple[Unit, ...]
        Its units; empty when the file cannot be read. A file the grammar
        cannot fully parse is still measured, with a warning naming the line,
        because units outside the damaged region remain reliable.
    """
    source = read_source(path)
    if source is None:
        return ()
    parsed = analyse(source, path.suffix)
    if parsed.error_line is not None:
        warnings.warn(
            (
                f"pykissembed: {path}:{parsed.error_line} has syntax the TypeScript grammar "
                "cannot read; measurements near it may be incomplete."
            ),
            UserWarning,
            stacklevel=2,
        )
    return parsed.units
