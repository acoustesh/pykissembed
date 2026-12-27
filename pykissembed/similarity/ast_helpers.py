"""AST helpers for extracting function information from Python files.

Ported from ``mega-scrapper/tests/similarity/ast_helpers.py``. The main
adaptation is that directory scanning uses ``pykissembed.paths.resolve_paths()``
instead of hardcoded ``MEGA_SCRAPPER_DIR``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import sys
import tokenize
from typing import TYPE_CHECKING

from pykissembed import lang_ts
from pykissembed.config import get_config
from pykissembed.paths import is_test_path, iter_source_files, resolve_paths
from pykissembed.similarity.types import FunctionInfo

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def get_function_text(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source: str,
) -> str:
    """Extract the full text of a function or class from source code.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node spanning the definition.
    source : str
        Full source text containing *node*.

    Returns
    -------
    str
        The full source text of the function or class, decorators through
        final line.
    """
    lines = source.splitlines()
    start = node.lineno - 1
    end = node.end_lineno or start + 1
    return "\n".join(lines[start:end])


def normalize_ast_tokens(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    """Produce a deterministic token sequence from a function or class AST.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node to normalise.

    Returns
    -------
    str
        The ``ast.dump`` string with field annotations and no source
        attributes, so comments and formatting do not affect the result.
        Empty-list fields are omitted on every Python version (3.13+
        omits them natively), so the string, and therefore the cache
        key hashed from it, is identical on 3.12, 3.13 and 3.14.
    """
    if sys.version_info < (3, 13):
        # Copy first: callers still need the original node's empty fields.
        node = copy.deepcopy(node)
        for child in ast.walk(node):
            fields: Iterator[tuple[str, object]] = ast.iter_fields(child)
            for name, value in fields:
                if value == []:
                    delattr(child, name)
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def compute_content_hash(text: str) -> str:
    """Compute the SHA256 hash of text content.

    Parameters
    ----------
    text : str
        Text to hash (UTF-8 encoded).

    Returns
    -------
    str
        The hex digest of the SHA256 hash.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_text_for_embedding(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source: str,
) -> str:
    """Extract signature + docstring + comment lines for text embedding.

    This extracts:
    - Decorators and function/class signature
    - Docstring (if present)
    - All lines containing # comments (with their context)

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node spanning the definition.
    source : str
        Full source text containing *node*.

    Returns
    -------
    str
        Newline-joined signature, docstring, and comment lines suitable
        for text embedding.
    """
    lines = source.splitlines()
    start_line = node.lineno  # 1-indexed
    end_line = node.end_lineno or start_line
    parts = _decorator_lines(node, lines, start_line)
    parts.extend(_signature_lines(node, lines, start_line))

    docstring = ast.get_docstring(node) or ""
    if docstring:
        parts.append(f'"""{docstring}"""')

    comment_lines = _comment_lines(lines, start_line, end_line)
    if comment_lines:
        _append_unique_comment_lines(parts, comment_lines)
    return "\n".join(parts)


def _decorator_lines(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    lines: list[str],
    start_line: int,
) -> list[str]:
    """Return source lines from each decorator through the definition line.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition whose decorators and def line should be collected.
    lines : list[str]
        All source lines of the file being scanned.
    start_line : int
        1-based line of the ``def``/``class`` keyword; decorator lines before it are collected.

    Returns
    -------
    list[str]
        Decorator lines in their original range-expansion order.
    """
    decorator_lines: list[str] = []
    # Each decorator adds every line from itself down to the def, so with
    # several decorators the later lines repeat. Keep the repeats: this text
    # feeds ``text_hash``, and deduplicating would change it and orphan the
    # cached text embeddings of every multi-decorator function.
    for decorator in node.decorator_list:
        if decorator.lineno < start_line:
            decorator_lines.extend(
                lines[line_number - 1] for line_number in range(decorator.lineno, start_line)
            )
    return decorator_lines


def _signature_lines(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    lines: list[str],
    start_line: int,
) -> list[str]:
    """Return definition lines up to, but not including, the first body node.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition whose signature lines should be collected.
    lines : list[str]
        All source lines of the file being scanned.
    start_line : int
        1-based line where the definition starts.

    Returns
    -------
    list[str]
        Source lines representing the definition signature.
    """
    signature_end = start_line
    if node.body:
        signature_end = node.body[0].lineno - 1
    return [lines[line_number - 1] for line_number in range(start_line, signature_end + 1)]


def _comment_lines(lines: list[str], start_line: int, end_line: int) -> list[str]:
    """Return tokenized comments, with text scanning for incomplete source.

    Parameters
    ----------
    lines : list[str]
        All source lines of the file being scanned.
    start_line : int
        1-based first line of the region to tokenize.
    end_line : int
        1-based last line of the region to tokenize.

    Returns
    -------
    list[str]
        Comment-bearing source lines in their original order.
    """
    func_source = "\n".join(lines[start_line - 1 : end_line])
    try:
        comment_lines: list[str] = []
        tokens = tokenize.generate_tokens(io.StringIO(func_source).readline)
        for token in tokens:
            if token.type == tokenize.COMMENT:
                # Token coordinates are relative to ``func_source``, so translate
                # them back to the file before retrieving the original line.
                actual_line_index = start_line - 1 + token.start[0] - 1
                if actual_line_index < len(lines):
                    comment_lines.append(lines[actual_line_index])
    except tokenize.TokenError:
        # Only incomplete token streams need the less precise text fallback;
        # normal tokenization avoids treating hashes inside strings as comments.
        return _fallback_comment_lines(lines, start_line, end_line)
    else:
        return comment_lines


def _fallback_comment_lines(lines: list[str], start_line: int, end_line: int) -> list[str]:
    """Return lines containing ``#`` when tokenization cannot complete.

    Parameters
    ----------
    lines : list[str]
        All source lines of the file being scanned.
    start_line : int
        1-based first line of the region to scan.
    end_line : int
        1-based last line of the region to scan.

    Returns
    -------
    list[str]
        Candidate comment lines selected by text matching.
    """
    return [
        lines[line_index]
        for line_index in range(start_line - 1, end_line)
        if line_index < len(lines) and "#" in lines[line_index]
    ]


def _append_unique_comment_lines(parts: list[str], comment_lines: list[str]) -> None:
    """Append each comment line to *parts* in place unless it is already present.

    Order is preserved. A line is skipped if an identical string is already
    in *parts*, including one appended earlier in the same call, so repeats
    within *comment_lines* are added once.

    Parameters
    ----------
    parts : list[str]
        Lines collected so far; mutated by appending.
    comment_lines : list[str]
        Candidate comment lines, compared by exact string equality.
    """
    seen = set(parts)
    for comment_line in comment_lines:
        if comment_line not in seen:
            parts.append(comment_line)
            seen.add(comment_line)


def _count_executable_lines(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source: str,
) -> int:
    """Count lines of executable code, excluding docstrings, comments, and blanks.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node spanning the definition.
    source : str
        Full source text containing *node*.

    Returns
    -------
    int
        The number of executable lines.
    """
    lines = source.splitlines()
    start = node.lineno - 1  # 0-indexed
    end = node.end_lineno or (start + 1)
    func_lines = lines[start:end]

    # Find docstring line range (relative to function start)
    docstring_lines: set[int] = set()
    if (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        ds_node = node.body[0]
        ds_start = ds_node.lineno - node.lineno  # relative to func start
        ds_end = (ds_node.end_lineno or ds_node.lineno) - node.lineno
        docstring_lines = set(range(ds_start, ds_end + 1))

    count = 0
    for i, line in enumerate(func_lines):
        stripped = line.strip()
        if not stripped:
            continue
        if i in docstring_lines:
            continue
        if stripped.startswith("#"):
            continue
        count += 1
    return count


def _extract_function_from_node(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source: str,
    file_name: str,
    min_loc: int,
) -> FunctionInfo | None:
    """Extract FunctionInfo from an AST node if it meets LOC threshold.

    ``__init__`` methods are always skipped — they are often similar by
    nature (initialization patterns).

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition node to extract.
    source : str
        Full source text containing *node*.
    file_name : str
        Display name recorded for the file.
    min_loc : int
        Minimum executable lines for inclusion.

    Returns
    -------
    FunctionInfo | None
        The extracted FunctionInfo, or None if the node is skipped.
    """
    # Skip __init__ methods - they are often similar by nature (initialization patterns)
    if node.name == "__init__":
        return None

    start = node.lineno
    end = node.end_lineno or start
    loc = _count_executable_lines(node, source)

    if loc < min_loc:
        return None

    # Full raw source text
    text = get_function_text(node, source)

    # AST-based hash (ignores comments)
    normalized = normalize_ast_tokens(node)
    ast_hash = compute_content_hash(normalized)

    # AST text for AST embeddings
    ast_text = ast.unparse(node)

    # Text for text embeddings (signature + docstring + comments)
    text_for_embedding = extract_text_for_embedding(node, source)
    text_hash = compute_content_hash(text_for_embedding)

    # Raw docstring — the natural-language intent used as the Jina nl2code query.
    docstring = ast.get_docstring(node) or ""

    return FunctionInfo(
        name=node.name,
        file=file_name,
        start_line=start,
        end_line=end,
        loc=loc,
        hash=ast_hash,
        text=text,
        text_for_embedding=text_for_embedding,
        text_hash=text_hash,
        ast_text=ast_text,
        docstring=docstring,
    )


def _jsdoc_prose(jsdoc: str) -> str:
    """Return the text of a ``/** ... */`` block without its comment markers.

    Parameters
    ----------
    jsdoc : str
        Raw JSDoc block, or ``""``.

    Returns
    -------
    str
        The block's lines with ``/**``, ``*/`` and leading ``*`` removed,
        the TypeScript counterpart of a Python docstring's text.
    """
    body = jsdoc.removeprefix("/**").removesuffix("*/")
    return "\n".join(line.strip().removeprefix("*").strip() for line in body.split("\n")).strip()


def _function_info_from_unit(unit: lang_ts.Unit, file_name: str) -> FunctionInfo:
    """Build the similarity record of one TypeScript/JavaScript unit.

    Mirrors :func:`_extract_function_from_node`: ``hash`` covers the
    comment- and layout-free token text, and ``text_for_embedding`` holds the
    signature, JSDoc, and comments.

    Parameters
    ----------
    unit : lang_ts.Unit
        Unit extracted by :mod:`pykissembed.lang_ts`.
    file_name : str
        Display name recorded for the file.

    Returns
    -------
    FunctionInfo
        The record the similarity pipeline embeds and compares.
    """
    parts = [unit.signature, *([unit.jsdoc] if unit.jsdoc else [])]
    _append_unique_comment_lines(parts, list(unit.comments))
    text_for_embedding = "\n".join(parts)
    return FunctionInfo(
        name=unit.name,
        file=file_name,
        start_line=unit.start_line,
        end_line=unit.end_line,
        loc=unit.loc,
        hash=compute_content_hash(unit.ast_text),
        text=unit.text,
        text_for_embedding=text_for_embedding,
        text_hash=compute_content_hash(text_for_embedding),
        ast_text=unit.ast_text,
        docstring=_jsdoc_prose(unit.jsdoc),
    )


def _extract_functions_from_source(
    source: str,
    file_path: Path,
    min_loc: int,
    file_prefix: str = "",
) -> list[FunctionInfo]:
    """Extract all functions/classes from source code meeting LOC threshold.

    Parameters
    ----------
    source : str
        Python source text to parse.
    file_path : Path
        Path used for error messages and display names.
    min_loc : int
        Minimum executable lines for inclusion.
    file_prefix : str
        Prefix prepended to each file's display name.

    Returns
    -------
    list[FunctionInfo]
        List of extracted FunctionInfo objects; empty when parsing fails.
    """
    functions: list[FunctionInfo] = []
    file_name = f"{file_prefix}{file_path.name}" if file_prefix else file_path.name
    if file_path.suffix != ".py":
        # Constructors are skipped like __init__: initialisation is similar by nature.
        return [
            _function_info_from_unit(unit, file_name)
            for unit in lang_ts.analyse(source, file_path.suffix).units
            if unit.loc >= min_loc and unit.name.rpartition(".")[2] != "constructor"
        ]
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return functions

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            func_info = _extract_function_from_node(node, source, file_name, min_loc)
            if func_info is not None:
                functions.append(func_info)

    return functions


def extract_function_infos(
    min_loc: int = 15,
    directory: Path | None = None,
    *,
    file_prefix: str = "",
    exclude_prefixes: tuple[str, ...] = (),
    recursive: bool = False,
) -> list[FunctionInfo]:
    """Extract functions/classes from ``*.py`` files in *directory*.

    Parameters
    ----------
    min_loc : int
        Minimum lines of code for inclusion.
    directory : Path | None
        Target directory.  Falls back to first resolved path.
    file_prefix : str
        Prefix prepended to each file's display name (e.g. ``"src/"``).
    exclude_prefixes : tuple[str, ...]
        Skip files whose name starts with any of these prefixes.
    recursive : bool
        When ``True`` use ``rglob`` to scan subdirectories recursively.

    Returns
    -------
    list[FunctionInfo]
        List of extracted FunctionInfo objects.
    """
    if directory is None:
        paths = resolve_paths()
        if not paths:
            return []
        directory = paths[0]
    files = iter_source_files(directory, get_config().source_suffixes, recursive=recursive)
    return [
        fn
        for p in files
        if not any(p.name.startswith(ep) for ep in exclude_prefixes)
        # TypeScript tests sit beside the code (`*.test.ts`, `__tests__/`);
        # Python tests already live outside the configured source paths.
        and not (p.suffix != ".py" and is_test_path(p, directory))
        for fn in _extract_functions_from_source(
            p.read_text(encoding="utf-8"),
            p,
            min_loc,
            f"{file_prefix}{p.relative_to(directory).parent!s}/"
            if recursive and p.parent != directory
            else file_prefix,
        )
    ]


def collapse_scan_directories(directories: list[Path]) -> list[Path]:
    """Resolve, deduplicate, and collapse overlapping scan roots.

    Parameters
    ----------
    directories : list[Path]
        Scan roots to resolve and deduplicate.

    Returns
    -------
    list[Path]
        Roots in caller order, excluding a child when an earlier or later
        selected parent already covers it.
    """
    # dict.fromkeys dedupes while preserving caller order, which set() would lose.
    resolved = list(dict.fromkeys(path.resolve() for path in directories))
    return [
        path
        for path in resolved
        # `path != other` is load-bearing: is_relative_to is reflexive, so
        # without it every path would match itself and the result would be empty.
        if not any(path != other and path.is_relative_to(other) for other in resolved)
    ]


def extract_function_infos_from_directories(
    directories: list[Path],
    *,
    min_loc: int,
) -> list[FunctionInfo]:
    """Extract functions from explicit roots with project-stable file identities.

    Parameters
    ----------
    directories : list[Path]
        Explicit directories to scan recursively.
    min_loc : int
        Minimum executable lines for inclusion.

    Returns
    -------
    list[FunctionInfo]
        Deduplicated functions whose in-project file names are always relative
        to the project root, independent of which parent directory was scanned.
    """
    root = get_config().root.resolve()
    all_functions: list[FunctionInfo] = []
    for base_dir in collapse_scan_directories(directories):
        rel_dir = (
            base_dir.relative_to(root).as_posix()
            if base_dir.is_relative_to(root)
            else str(base_dir)
        )
        prefix = "" if rel_dir == "." else f"{rel_dir}/"
        all_functions.extend(
            extract_function_infos(
                min_loc,
                base_dir,
                file_prefix=prefix,
                recursive=True,
            )
        )

    # Overlapping roots can yield the same function twice. Keying on the
    # project-relative file plus both content hashes means a genuine edit still
    # counts as a distinct entry, while a re-scan of the same source collapses.
    unique: dict[tuple[str, str, int, str, str], FunctionInfo] = {}
    for function in all_functions:
        identity = (
            function.file,
            function.name,
            function.start_line,
            function.hash,
            function.text_hash,
        )
        # setdefault keeps the first occurrence, so the earliest scan root in
        # caller order determines the retained FunctionInfo.
        _ = unique.setdefault(identity, function)
    return list(unique.values())


def extract_all_function_infos(min_loc: int = 15) -> list[FunctionInfo]:
    """Extract all functions and classes from ALL configured source directories.

    Scans recursively through every directory returned by
    :func:`pykissembed.paths.resolve_paths`.

    Parameters
    ----------
    min_loc : int
        Minimum executable lines for inclusion.

    Returns
    -------
        List of all extracted FunctionInfo objects.
    """
    return extract_function_infos_from_directories(resolve_paths(), min_loc=min_loc)


def extract_function_infos_from_file(file_path: Path, min_loc: int = 1) -> list[FunctionInfo]:
    """Extract all functions from a single file meeting LOC threshold.

    Parameters
    ----------
    file_path : Path
        File to parse as UTF-8 text.
    min_loc : int
        Minimum executable lines for inclusion.

    Returns
    -------
    list[FunctionInfo]
        List of extracted FunctionInfo objects.
    """
    source = file_path.read_text(encoding="utf-8")
    return _extract_functions_from_source(source, file_path, min_loc)
