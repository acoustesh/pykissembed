"""AST helpers for extracting function information from source files.

Python files are parsed with :mod:`ast`; TypeScript/JavaScript files are
parsed by :mod:`pykissembed.lang_ts` and turned into the same
:class:`FunctionInfo` records.

Ported from ``mega-scrapper/tests/similarity/ast_helpers.py``. The main
adaptation is that directory scanning uses ``pykissembed.paths.resolve_paths()``
instead of hardcoded ``MEGA_SCRAPPER_DIR``.
"""

from __future__ import annotations

import ast
import hashlib
import io
import tokenize
from typing import TYPE_CHECKING

from pykissembed import lang_ts
from pykissembed.config import get_config
from pykissembed.paths import is_test_path, iter_source_files, resolve_paths
from pykissembed.similarity.types import FunctionInfo
from pykissembed.wrapper_analysis import is_overload_stub

if TYPE_CHECKING:
    from pathlib import Path


def get_function_text(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    source: str,
) -> str:
    """Extract the source text of a function or class, without its decorators.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node spanning the definition.
    source : str
        Full source text containing *node*.

    Returns
    -------
    str
        The source lines from the ``def``/``class`` line (``node.lineno``)
        through the final line, joined with newlines. Decorator lines sit
        above ``node.lineno`` and are not included.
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
        ``ast.dump`` omits empty-list fields. Cache keys are hashed from
        this string, so its format must stay stable.
    """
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
    """Extract decorator, signature, docstring, and comment lines for text embedding.

    This extracts, in order:
    - Decorator lines, repeated when decorators are stacked (see
      :func:`_decorator_lines`)
    - Signature lines, from the ``def``/``class`` line through the end of the
      signature; a line the signature shares with the first body statement
      (a one-line definition, or ``) -> int: return a``) is kept whole, body
      included (see :func:`_signature_lines`)
    - The docstring (if present), as cleaned by :func:`ast.get_docstring`
      and wrapped in triple quotes
    - Every whole source line from the ``def``/``class`` line through the
      definition's last line that holds a ``#`` comment (see
      :func:`_comment_lines`), unless an identical line is already in the text

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        AST node spanning the definition.
    source : str
        Full source text containing *node*.

    Returns
    -------
    str
        Newline-joined decorator, signature, docstring, and comment lines
        suitable for text embedding. It includes the ``def``/``class`` line,
        so it is non-empty unless *source* holds a form feed or Unicode line
        separator: :meth:`str.splitlines` counts those as line breaks and the
        parser does not, so the lines shift and the text can be wrong or empty.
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
    """Return source lines from each decorator up to, but not including, the definition line.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition whose decorator lines should be collected.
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
    """Return definition lines from *start_line* through the end of the signature.

    The signature usually ends on the line before the first body statement.
    When that statement shares its line with the end of the signature, the
    line is returned whole, body included: the single line of a one-line
    definition such as ``def size(self) -> int: return 1``, or the closing
    line of a multi-line signature such as ``) -> int: return a``. The range
    never ends before *start_line*.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        Definition whose signature lines should be collected.
    lines : list[str]
        All source lines of the file being scanned.
    start_line : int
        1-based line of the ``def``/``class`` keyword.

    Returns
    -------
    list[str]
        ``lines[start_line - 1]`` (the ``def``/``class`` line when *lines* is
        numbered like the parser's) followed by the rest of the signature's
        lines; never empty.
    """
    signature_end = start_line
    if node.body:
        first = node.body[0]
        # Text before the first statement on its line is the end of the
        # signature (a whole one-line ``def``, or ``) -> int: return a``), so
        # that line is kept; dropping it loses signature text, or all of it
        # for a one-liner. A body on its own line leaves the signature ending
        # on the line above, so ordinary definitions keep the text, and the
        # ``text_hash``, that their cached embeddings are keyed by.
        # ``col_offset`` counts UTF-8 bytes, hence the encoded slice.
        lead = lines[first.lineno - 1].encode()[: first.col_offset]
        body_shares_line = bool(lead.strip())
        signature_end = max(start_line, first.lineno if body_shares_line else first.lineno - 1)
    return [lines[line_number - 1] for line_number in range(start_line, signature_end + 1)]


def _comment_lines(lines: list[str], start_line: int, end_line: int) -> list[str]:
    """Return the source lines holding a comment, found by tokenizing, with a text scan for incomplete source.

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
    nature (initialization patterns). So are functions that
    :func:`~pykissembed.wrapper_analysis.is_overload_stub` flags (a bare or
    dotted ``@overload`` decorator): a stub restates part of its
    implementation's signature, so keeping it would flag the pair as a
    duplicate. Both skips happen before the LOC check.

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
        The extracted FunctionInfo, or None when the node is named
        ``__init__``, is an ``@overload`` stub, or has fewer than *min_loc*
        executable lines.
    """
    # Skip __init__ methods - they are often similar by nature (initialization patterns)
    if node.name == "__init__":
        return None
    # Skip @overload stubs; a ClassDef is never checked, since
    # is_overload_stub accepts function nodes only.
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and is_overload_stub(node):
        return None

    start = node.lineno
    end = node.end_lineno or start
    loc = _count_executable_lines(node, source)

    if loc < min_loc:
        return None

    # Raw source text from the def/class line to its last line, decorators excluded
    text = get_function_text(node, source)

    # AST-based hash (ignores comments)
    normalized = normalize_ast_tokens(node)
    ast_hash = compute_content_hash(normalized)

    # AST text for AST embeddings
    ast_text = ast.unparse(node)

    # Text for text embeddings (decorators + signature + docstring + comments)
    text_for_embedding = extract_text_for_embedding(node, source)
    text_hash = compute_content_hash(text_for_embedding)

    # Docstring as cleaned by ast.get_docstring ("" when absent): the Jina
    # nl2code query, which falls back to text_for_embedding when empty.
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

    Python ``__init__`` methods and ``@overload`` stubs are skipped (see
    :func:`_extract_function_from_node`), as are TypeScript/JavaScript
    constructors.

    Parameters
    ----------
    source : str
        Source text: parsed with :mod:`ast` when *file_path* ends in ``.py``,
        otherwise by :func:`pykissembed.lang_ts.analyse`.
    file_path : Path
        Path whose suffix selects the parser and whose name is the display
        name.
    min_loc : int
        Minimum executable lines for inclusion.
    file_prefix : str
        Prefix prepended to each file's display name.

    Returns
    -------
    list[FunctionInfo]
        List of extracted FunctionInfo objects; empty when a ``.py`` source
        fails to parse.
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
    """Extract functions/classes from the source files in *directory*.

    Files are those :func:`~pykissembed.paths.iter_source_files` returns for
    the configured ``source_suffixes`` (only ``.py`` with the default
    ``languages``). Non-Python files that
    :func:`~pykissembed.paths.is_test_path` flags are skipped.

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
        When ``True`` also scan subdirectories (ignored and hidden ones are
        pruned), and add each file's directory relative to *directory* to
        its display name after *file_prefix*.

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
        # Python tests are assumed to live outside the configured source
        # paths, so .py files are not filtered here.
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

    # collapse_scan_directories already drops repeated and nested roots, so
    # this is a safety net: an entry is dropped only when file, name, start
    # line and both content hashes all match one already kept.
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
    list[FunctionInfo]
        List of all extracted FunctionInfo objects.
    """
    return extract_function_infos_from_directories(resolve_paths(), min_loc=min_loc)


def extract_function_infos_from_file(file_path: Path, min_loc: int = 1) -> list[FunctionInfo]:
    """Extract the functions and classes in one file that meet the LOC threshold.

    Skips are as in :func:`_extract_functions_from_source`. Reading is not
    guarded: a file that is not valid UTF-8 raises ``UnicodeDecodeError``,
    and one that cannot be read raises ``OSError``.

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
