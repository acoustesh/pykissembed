"""Embedding storage management with compression and atomic writes.

Ported from ``mega-scrapper/tests/similarity/storage.py``. The main
adaptation is that path constants are resolved dynamically from
``[tool.pykissembed]`` config instead of being hardcoded.
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import zlib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pykissembed.similarity.types import FunctionInfo

from pykissembed._typed_json import is_json_list, is_json_object, is_object_dict, load_json
from pykissembed.similarity.constants import (
    CODESTRAL_AST_EMBEDDINGS_FILE,
    CODESTRAL_TEXT_EMBEDDINGS_FILE,
    COMBINED_EMBEDDINGS_FILE,
    GEMINI_AST_EMBEDDINGS_FILE,
    GEMINI_TEXT_EMBEDDINGS_FILE,
    JINA_AST_PASSAGE_EMBEDDINGS_FILE,
    JINA_AST_QUERY_EMBEDDINGS_FILE,
    JINA_TEXT_PASSAGE_EMBEDDINGS_FILE,
    JINA_TEXT_QUERY_EMBEDDINGS_FILE,
    OPENAI_AST_EMBEDDINGS_FILE,
    OPENAI_TEXT_EMBEDDINGS_FILE,
    QWEN_AST_EMBEDDINGS_FILE,
    QWEN_TEXT_EMBEDDINGS_FILE,
    VOYAGE_AST_EMBEDDINGS_FILE,
    VOYAGE_TEXT_EMBEDDINGS_FILE,
    baselines_file,
    function_hashes_file,
)
from pykissembed.similarity.embeddings import (
    compute_combined_embedding,
    is_str_object_dict,
    jina_combined_members,
)


def _as_float_list(value: object, *, context: str) -> list[float]:
    """Validate and return a numeric embedding vector as ``list[float]``.

    Parameters
    ----------
    value : object
        Candidate embedding vector from untrusted JSON data.
    context : str
        Label used in error messages to identify the offending field.

    Returns
    -------
    list[float]
        Validated embedding vector with components coerced to ``float``.

    Raises
    ------
    TypeError
        If ``value`` is not a list of numeric values.
    """
    if not is_json_list(value):
        msg = f"{context} must be a list[float]"
        raise TypeError(msg)
    validated: list[float] = []
    for idx, component in enumerate(value):
        if not isinstance(component, (int, float)):
            msg = f"{context}[{idx}] must be numeric"
            raise TypeError(msg)
        validated.append(float(component))
    return validated


def _coerce_embedding_cache(value: object, *, context: str) -> TypeGuard[dict[str, list[float]]]:
    """Coerce every vector of a provider cache to ``list[float]``, in place.

    Parameters
    ----------
    value : object
        Candidate provider cache from untrusted JSON data.
    context : str
        Label used in error messages to identify the offending field.

    Returns
    -------
    bool
        ``True`` once every vector is coerced; ``False`` when *value* is not a
        dict with string keys.
    """
    if not is_str_object_dict(value):
        return False
    for key, vec in value.items():
        # Write the coerced vector back rather than discarding it: JSON stores a
        # whole-number component as int, so without this the mapping would not
        # actually match its declared list[float] type. Mutating in place (not
        # rebuilding) keeps the identity callers rely on — see
        # merge_embedding_caches, which updates the returned dict.
        value[key] = _as_float_list(vec, context=f"{context}[{key!r}]")
    return True


def _as_embedding_cache(value: object, *, context: str) -> dict[str, list[float]]:
    """Validate provider cache shape and return a typed mapping.

    Parameters
    ----------
    value : object
        Candidate provider cache from untrusted JSON data.
    context : str
        Label used in error messages to identify the offending field.

    Returns
    -------
    dict[str, list[float]]
        Typed provider cache mapping.

    Raises
    ------
    TypeError
        If ``value`` is not ``dict[str, list[float]]``.
    """
    if not _coerce_embedding_cache(value, context=context):
        msg = f"{context} must be a dict[str, list[float]]"
        raise TypeError(msg)
    return value


def _as_str_object_dict(value: object, *, context: str) -> dict[str, object]:
    """Validate a generic dict with string keys.

    Parameters
    ----------
    value : object
        Candidate mapping from untrusted JSON data.
    context : str
        Label used in error messages to identify the offending field.

    Returns
    -------
    dict[str, object]
        The same mapping, validated to have string keys.

    Raises
    ------
    TypeError
        If ``value`` is not a dict with string keys.
    """
    if not is_str_object_dict(value):
        msg = f"{context} must be a dict with str keys"
        raise TypeError(msg)
    return value


def _get_cache(baselines: dict[str, object], cache_key: str) -> dict[str, list[float]]:
    """Read a provider cache from baselines and validate its shape.

    Parameters
    ----------
    baselines : dict[str, object]
        Baselines dict holding the provider caches.
    cache_key : str
        Key of the provider cache to read; missing keys yield an empty dict.

    Returns
    -------
    dict[str, list[float]]
        Provider cache mapping keyed by hash.
    """
    return _as_embedding_cache(baselines.get(cache_key, {}), context=cache_key)


def _compress_embedding(vec: list[float]) -> str:
    """Compress a single embedding vector to base64-encoded zlib-compressed float32.

    Parameters
    ----------
    vec : list[float]
        Embedding vector to compress.

    Returns
    -------
    str
        Base64-encoded zlib-compressed float32 bytes (level 6).
    """
    # A 1536+ dim float vector as JSON decimal text (e.g. "0.0123456789,
    # -0.234567,...") is far larger than its binary form; packing to raw
    # float32 bytes, zlib-compressing, then base64-encoding keeps the
    # cache file JSON-safe while staying close to the binary size instead
    # of the verbose decimal-text size.
    arr = np.array(vec, dtype=np.float32)
    return base64.b64encode(zlib.compress(arr.tobytes(), level=6)).decode("ascii")


def _decompress_embedding(b64_str: str) -> list[float]:
    """Decompress a base64-encoded zlib-compressed float32 embedding.

    Parameters
    ----------
    b64_str : str
        String produced by :func:`_compress_embedding`.

    Returns
    -------
    list[float]
        Floats decoded from the decompressed float32 buffer.
    """
    return np.frombuffer(zlib.decompress(base64.b64decode(b64_str)), dtype=np.float32).tolist()


def _load_compressed_embeddings(file_path: Path) -> dict[str, list[float]]:
    """Load and decompress embeddings from a compressed cache file.

    Parameters
    ----------
    file_path : Path
        Path to a compressed cache file written by
        :func:`_save_compressed_embeddings`.

    Returns
    -------
    dict[str, list[float]]
        Mapping of hash to embedding vector; empty when *file_path*
        does not exist.

    Raises
    ------
    AttributeError
        If the file does not hold a JSON object.
    TypeError
        If a stored vector is not a string.
    """
    if not file_path.exists():
        return {}
    with file_path.open(encoding="utf-8") as f:
        compressed = load_json(f.read())
    if not is_json_object(compressed):
        # Not a TypeError: get_refactor_priority_message_for_complexity turns
        # one into an empty message, which would hide the corrupt file.
        msg = f"{file_path} must contain a JSON object"
        raise AttributeError(msg)
    embeddings: dict[str, list[float]] = {}
    for h, b64 in compressed.items():
        if not isinstance(b64, str):
            msg = f"{file_path}: {h!r} must be a base64 string"
            raise TypeError(msg)
        embeddings[h] = _decompress_embedding(b64)
    return embeddings


def _save_compressed_embeddings(embeddings: dict[str, list[float]], file_path: Path) -> None:
    """Save embeddings to a compressed cache file atomically.

    Parameters
    ----------
    embeddings : dict[str, list[float]]
        Mapping of hash to embedding vector to persist.
    file_path : Path
        Destination path; written via :func:`_atomic_json_write` so readers
        never observe a partially written file.
    """
    compressed = {h: _compress_embedding(vec) for h, vec in embeddings.items()}
    _atomic_json_write(
        compressed,
        file_path,
        prefix="emb_",
        suffix=".json.zlib",
    )


def _atomic_json_write(
    # Mapping, not dict: the value type is covariant here, so a dict[str, str]
    # of compressed vectors can be passed without re-labelling it.
    data: Mapping[str, object],
    file_path: Path,
    prefix: str = "tmp_",
    suffix: str = ".json",
) -> None:
    """Write JSON data atomically using temp file + rename.

    Parameters
    ----------
    data : dict[str, object]
        JSON-serialisable payload to write (indented, keys sorted).
    file_path : Path
        Destination path; created (with parent directories) by renaming a
        sibling temp file into place.
    prefix : str, optional
        Temp-file name prefix.
    suffix : str, optional
        Temp-file name suffix.

    Notes
    -----
    Any serialisation or I/O error propagates to the caller after the
    temp file is removed.
    """
    # Writing to a sibling temp file and then renaming it into place is
    # atomic at the OS level (POSIX rename, Windows Path.replace): a
    # concurrent reader (e.g. another pytest-xdist worker) always sees
    # either the fully-old or fully-new file, never a half-written one.
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=file_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
            _ = f.write("\n")
        _ = Path(temp_path).replace(file_path)
    except Exception:
        if Path(temp_path).exists():
            Path(temp_path).unlink()
        raise


# ---------------------------------------------------------------------------
# Provider registry: enum, entry dataclass, and registry class
# ---------------------------------------------------------------------------


class HashType(StrEnum):
    """Hash variant used to key an embedding cache."""

    TEXT = "text"
    AST = "ast"


@dataclass(frozen=True)
class ProviderEntry:
    """Immutable descriptor for a single embedding provider.

    Attributes
    ----------
    name : str
        Snake_case internal identifier (e.g. ``"openai_text"``).
    label : str
        User-facing display name (e.g. ``"OpenAI-Text"``).
    cache_key : str
        Key inside the baselines dict (e.g. ``"openai_text_embeddings"``).
    file_path : Path
        Compressed cache file on disk.
    hash_type : HashType
        Determines whether ``text_hash`` or ``hash`` (AST) is used to key entries.
    default_threshold_pair : float
        Default pairwise similarity threshold.
    default_threshold_neighbor : float
        Default neighbor similarity threshold.
    default_pca_variance : float
        Default PCA variance retention threshold.
    standalone : bool
        When ``True`` this entry is not a single-vector cosine provider — it is a
        raw Jina query/passage cache handled by the dedicated
        ``pykissembed.similarity.jina_similarity`` path. Standalone entries are
        excluded from ``base_providers`` (and thus from the cosine flow and the
        per-member Combined concatenation), but are still persisted via ``files``.
    """

    name: str
    label: str
    cache_key: str
    file_path: Path
    hash_type: HashType
    default_threshold_pair: float = 0.86
    default_threshold_neighbor: float = 0.80
    default_pca_variance: float = 0.99
    standalone: bool = False

    @property
    def hash_field(self) -> str:
        """FunctionInfo attribute name for the content hash.

        Returns
        -------
        str
            ``"text_hash"`` for text-hashed providers, otherwise ``"hash"``.
        """
        return "text_hash" if self.hash_type == HashType.TEXT else "hash"

    @property
    def threshold_pair_key(self) -> str:
        """Config key for pair similarity threshold override.

        Returns
        -------
        str
            Config key for the pair-similarity threshold override.
        """
        return f"{self.name}_similarity_threshold_pair"

    @property
    def threshold_neighbor_key(self) -> str:
        """Config key for neighbor similarity threshold override.

        Returns
        -------
        str
            Config key for the neighbor-similarity threshold override.
        """
        return f"{self.name}_similarity_threshold_neighbor"

    @property
    def pca_variance_key(self) -> str:
        """Config key for PCA variance threshold override.

        Returns
        -------
        str
            Config key for the PCA explained-variance threshold.
        """
        return f"{self.name}_pca_variance_threshold"


def get_content_hash(func: FunctionInfo, hash_field: str) -> str:
    """Return the content hash of *func* that *hash_field* names.

    Parameters
    ----------
    func : FunctionInfo
        Function whose hash is read.
    hash_field : str
        ``"text_hash"`` or ``"hash"``, as in :attr:`ProviderEntry.hash_field`.

    Returns
    -------
    str
        The hash that keys *func* in an embedding cache.

    Raises
    ------
    AttributeError
        If *hash_field* names neither hash.
    """
    if hash_field == "text_hash":
        return func.text_hash
    if hash_field == "hash":
        return func.hash
    msg = f"FunctionInfo has no content hash named {hash_field!r}"
    raise AttributeError(msg)


def _build_combined_row(
    text_hash: str,
    ast_hash: str,
    text_caches: dict[str, dict[str, list[float]]],
    ast_caches: dict[str, dict[str, list[float]]],
    jina_caches: dict[str, dict[str, list[float]]],
) -> list[float] | None:
    """Build one function's 14-way combined vector, or ``None`` if incomplete.

    All-or-nothing gate: the combined embedding is only built once every cosine
    base provider AND all four Jina raw caches have embedded the function, so a
    function stays absent (rather than getting a partial/zero-padded vector)
    until the slowest provider catches up. The four Jina members are derived
    here from the raw query/passage vectors via :func:`jina_combined_members`.

    Parameters
    ----------
    text_hash : str
        Content hash identifying the function.
    ast_hash : str
        AST hash identifying the function.
    text_caches : dict[str, dict[str, list[float]]]
        Text-hash keyed cache for each cosine base provider.
    ast_caches : dict[str, dict[str, list[float]]]
        AST-hash keyed cache for each cosine base provider.
    jina_caches : dict[str, dict[str, list[float]]]
        Jina query and passage caches keyed by hash.

    Returns
    -------
    list[float] | None
        The concatenated, L2-normalised combined vector, or ``None`` when any
        member is still missing.
    """
    openai_text = text_caches["openai_text"].get(text_hash)
    openai_ast = ast_caches["openai_ast"].get(ast_hash)
    codestral_text = text_caches["codestral_text"].get(text_hash)
    codestral_ast = ast_caches["codestral_ast"].get(ast_hash)
    voyage_text = text_caches["voyage_text"].get(text_hash)
    voyage_ast = ast_caches["voyage_ast"].get(ast_hash)
    gemini_text = text_caches["gemini_text"].get(text_hash)
    gemini_ast = ast_caches["gemini_ast"].get(ast_hash)
    qwen_text = text_caches["qwen_text"].get(text_hash)
    qwen_ast = ast_caches["qwen_ast"].get(ast_hash)
    jina_text_query = jina_caches["jina_text_query_embeddings"].get(text_hash)
    jina_text_passage = jina_caches["jina_text_passage_embeddings"].get(text_hash)
    jina_ast_query = jina_caches["jina_ast_query_embeddings"].get(ast_hash)
    jina_ast_passage = jina_caches["jina_ast_passage_embeddings"].get(ast_hash)

    if (
        openai_text is None
        or openai_ast is None
        or codestral_text is None
        or codestral_ast is None
        or voyage_text is None
        or voyage_ast is None
        or gemini_text is None
        or gemini_ast is None
        or qwen_text is None
        or qwen_ast is None
        or jina_text_query is None
        or jina_text_passage is None
        or jina_ast_query is None
        or jina_ast_passage is None
    ):
        return None

    jina_text_qp, jina_text_pq = jina_combined_members(jina_text_query, jina_text_passage)
    jina_ast_qp, jina_ast_pq = jina_combined_members(jina_ast_query, jina_ast_passage)
    return compute_combined_embedding(
        openai_text,
        openai_ast,
        codestral_text,
        codestral_ast,
        voyage_text,
        voyage_ast,
        gemini_text,
        gemini_ast,
        qwen_text,
        qwen_ast,
        jina_text_qp,
        jina_text_pq,
        jina_ast_qp,
        jina_ast_pq,
    )


class EmbeddingRegistry:
    """Index embedding providers and manage their baseline caches.

    Entries retain their registration order. The combined entry is the one
    whose ``cache_key`` equals ``combined_key``; standalone entries are those
    with ``standalone`` set (the raw Jina query/passage caches); base
    providers are the entries that are neither. Operations on a baselines
    mapping: ``audit`` reports valid text/AST hash totals, each base
    provider's cache size and missing count, and the combined cache size;
    ``remove_orphans`` deletes, in place, vectors whose hash is not a valid
    hash from every registered cache; and ``rebuild_combined`` replaces the
    combined cache with rows joined from the base and standalone caches.

    Parameters
    ----------
    providers : list[ProviderEntry]
        Entries to register. Without an entry whose ``cache_key`` equals
        ``combined_key``, ``combined`` (and so ``audit`` and
        ``rebuild_combined``) raises ``StopIteration``.
    combined_key : str
        Cache key that identifies the combined entry and excludes it from
        ``base_providers``.

    Attributes
    ----------
    providers : tuple[ProviderEntry, ...]
        Every registered entry, in input order (read-only property).
    base_providers, standalone_providers : tuple[ProviderEntry, ...]
        The base and standalone subsets, in input order.
    combined : ProviderEntry
        The first entry whose ``cache_key`` equals ``combined_key``.
    combined_dependencies, standalone_dependencies : list[str]
        Cache keys of the base and standalone entries, respectively.
    files : dict[str, Path]
        ``cache_key`` -> ``file_path`` for every entry.
    _providers : tuple[ProviderEntry, ...]
        Registered entries in input order.
    _combined_key : str
        Cache key used to identify the combined entry.
    _by_cache_key : dict[str, ProviderEntry]
        Entries indexed by cache key. If keys repeat, the last entry is
        returned by ``by_cache_key``, which raises ``KeyError`` for an
        unknown key.
    """

    def __init__(self, providers: list[ProviderEntry], combined_key: str) -> None:
        """Index *providers* and record which entry is the combined provider.

        Parameters
        ----------
        providers : list[ProviderEntry]
            All provider entries to register.
        combined_key : str
            The ``cache_key`` identifying the combined provider among
            *providers*.
        """
        self._providers: tuple[ProviderEntry, ...] = tuple(providers)
        self._combined_key: str = combined_key
        self._by_cache_key: dict[str, ProviderEntry] = {p.cache_key: p for p in providers}

    # -- properties ---------------------------------------------------------

    @property
    def providers(self) -> tuple[ProviderEntry, ...]:
        """All registered providers, in registration order.

        Returns
        -------
        tuple[ProviderEntry, ...]
            Every registered provider: base, standalone, and combined.
        """
        return self._providers

    @property
    def base_providers(self) -> tuple[ProviderEntry, ...]:
        """The single-vector cosine providers (non-combined, non-standalone).

        Returns
        -------
        tuple[ProviderEntry, ...]
            The single-vector cosine providers, excluding combined and standalone entries.
        """
        return tuple(
            p for p in self._providers if p.cache_key != self._combined_key and not p.standalone
        )

    @property
    def standalone_providers(self) -> tuple[ProviderEntry, ...]:
        """The standalone (Jina query/passage) cache entries.

        Returns
        -------
        tuple[ProviderEntry, ...]
            The standalone Jina query/passage cache entries.
        """
        return tuple(p for p in self._providers if p.standalone)

    @property
    def combined(self) -> ProviderEntry:
        """The first registered entry whose ``cache_key`` is the combined key.

        Returns
        -------
        ProviderEntry
            The combined provider entry. ``StopIteration`` propagates from
            ``next`` if no such entry was registered.
        """
        return next(p for p in self._providers if p.cache_key == self._combined_key)

    @property
    def combined_dependencies(self) -> list[str]:
        """Cache keys of the cosine base providers needed to build combined.

        Returns
        -------
        list[str]
            Cache keys of the cosine base providers combined is built from.
        """
        return [p.cache_key for p in self.base_providers]

    @property
    def standalone_dependencies(self) -> list[str]:
        """Cache keys of the raw Jina query/passage caches feeding combined.

        Returns
        -------
        list[str]
            Cache keys of the raw Jina query/passage caches feeding combined.
        """
        return [p.cache_key for p in self.standalone_providers]

    @property
    def files(self) -> dict[str, Path]:
        """Mapping of ``cache_key`` -> ``file_path`` for every provider.

        Returns
        -------
        dict[str, Path]
            Mapping of each provider's ``cache_key`` to its baseline file path.
        """
        return {p.cache_key: p.file_path for p in self._providers}

    def by_cache_key(self, cache_key: str) -> ProviderEntry:
        """Look up a provider by its ``cache_key``.

        Parameters
        ----------
        cache_key : str
            Cache key of the provider to find.

        Returns
        -------
        ProviderEntry
            The matching ``ProviderEntry`` (the last one registered under
            that key); an unknown key raises ``KeyError`` from the dict
            lookup.
        """
        return self._by_cache_key[cache_key]

    # -- helpers ------------------------------------------------------------

    def _provider_cache_sets(
        self,
        baselines: dict[str, object],
        providers: tuple[ProviderEntry, ...] | None = None,
    ) -> list[tuple[ProviderEntry, set[str], dict[str, list[float]]]]:
        """Resolve each provider to its valid-hash set and live cache.

        Parameters
        ----------
        baselines : dict[str, object]
            Baselines mapping holding the caches.
        providers : tuple[ProviderEntry, ...] | None
            Providers to resolve; all registered ones when ``None`` or empty.

        Returns
        -------
        list[tuple[ProviderEntry, set[str], dict[str, list[float]]]]
            One tuple per provider in *providers* (or all registered
            providers if not given), pairing the provider with the
            valid-hash set matching its ``hash_type`` and its live cache
            dict inside *baselines*.
        """
        valid_text, valid_ast, _ = get_valid_hashes(baselines)
        return [
            (
                p,
                valid_text if p.hash_type == HashType.TEXT else valid_ast,
                _get_cache(baselines, p.cache_key),
            )
            for p in (providers or self._providers)
        ]

    # -- operations ---------------------------------------------------------

    def audit(self, baselines: dict[str, object]) -> dict[str, int]:
        """Return cache sizes, missing counts, and valid-hash totals.

        Parameters
        ----------
        baselines : dict[str, object]
            The loaded baselines dict.

        Returns
        -------
        dict[str, int]
            Keys include ``valid_text_hashes``, ``valid_ast_hashes``,
            ``<name>`` (cache size), and ``missing_<name>`` (missing count)
            for each base provider, plus the combined provider's cache size
            under its ``name``.
        """
        valid_text, valid_ast, _ = get_valid_hashes(baselines)
        result: dict[str, int] = {
            "valid_text_hashes": len(valid_text),
            "valid_ast_hashes": len(valid_ast),
        }
        for p, valid, cache in self._provider_cache_sets(baselines, self.base_providers):
            cache_keys = set(cache.keys())
            result[p.name] = len(cache_keys)
            result[f"missing_{p.name}"] = len(valid - cache_keys)
        result[self.combined.name] = len(_get_cache(baselines, self.combined.cache_key))
        return result

    def remove_orphans(self, baselines: dict[str, object]) -> dict[str, int]:
        """Remove orphan embeddings not present in function_hashes.

        Modifies *baselines* in place.

        Parameters
        ----------
        baselines : dict[str, object]
            The loaded baselines dict.

        Returns
        -------
        dict[str, int]
            Keys are ``orphans_removed_<name>`` with counts removed.
        """
        stats: dict[str, int] = {}
        for p, valid, cache in self._provider_cache_sets(baselines):
            orphans = set(cache.keys()) - valid
            for h in orphans:
                del cache[h]
            stats[f"orphans_removed_{p.name}"] = len(orphans)
        return stats

    def rebuild_combined(self, baselines: dict[str, object]) -> int:
        """Rebuild combined embeddings from the cosine base providers + Jina.

        Replaces ``baselines[combined.cache_key]`` with a new cache. Every valid
        text hash that maps to an AST hash gets a row from
        :func:`_build_combined_row`, which joins the base-provider vectors with
        the Jina members derived from the raw query/passage caches; functions
        with any member missing are left out.

        Parameters
        ----------
        baselines : dict[str, object]
            The loaded baselines dict.

        Returns
        -------
        int
            Number of combined embeddings built.
        """
        valid_text, _, text_to_ast = get_valid_hashes(baselines)

        text_caches: dict[str, dict[str, list[float]]] = {
            p.name: _get_cache(baselines, p.cache_key)
            for p in self.base_providers
            if p.hash_type == HashType.TEXT
        }
        ast_caches: dict[str, dict[str, list[float]]] = {
            p.name: _get_cache(baselines, p.cache_key)
            for p in self.base_providers
            if p.hash_type == HashType.AST
        }
        jina_caches: dict[str, dict[str, list[float]]] = {
            key: _get_cache(baselines, key) for key in self.standalone_dependencies
        }

        combined_cache: dict[str, list[float]] = {}
        for text_hash in valid_text:
            ast_hash = text_to_ast.get(text_hash)
            if ast_hash is None:
                continue
            row = _build_combined_row(text_hash, ast_hash, text_caches, ast_caches, jina_caches)
            if row is not None:
                combined_cache[text_hash] = row

        baselines[self.combined.cache_key] = combined_cache
        return len(combined_cache)


# Module-level registry: 10 cosine base + 4 Jina raw caches + 1 combined
REGISTRY = EmbeddingRegistry(
    providers=[
        ProviderEntry(
            name="openai_text",
            label="OpenAI-Text",
            cache_key="openai_text_embeddings",
            file_path=OPENAI_TEXT_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.86,
            default_threshold_neighbor=0.80,
        ),
        ProviderEntry(
            name="openai_ast",
            label="OpenAI-AST",
            cache_key="openai_ast_embeddings",
            file_path=OPENAI_AST_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            default_threshold_pair=0.86,
            default_threshold_neighbor=0.80,
        ),
        ProviderEntry(
            name="codestral_text",
            label="Codestral-Text",
            cache_key="codestral_text_embeddings",
            file_path=CODESTRAL_TEXT_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.97,
            default_threshold_neighbor=0.93,
        ),
        ProviderEntry(
            name="codestral_ast",
            label="Codestral-AST",
            cache_key="codestral_ast_embeddings",
            file_path=CODESTRAL_AST_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            default_threshold_pair=0.97,
            default_threshold_neighbor=0.93,
        ),
        ProviderEntry(
            name="voyage_text",
            label="Voyage-Text",
            cache_key="voyage_text_embeddings",
            file_path=VOYAGE_TEXT_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.95,
            default_threshold_neighbor=0.90,
        ),
        ProviderEntry(
            name="voyage_ast",
            label="Voyage-AST",
            cache_key="voyage_ast_embeddings",
            file_path=VOYAGE_AST_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            default_threshold_pair=0.95,
            default_threshold_neighbor=0.90,
        ),
        ProviderEntry(
            name="gemini_text",
            label="Gemini-Text",
            cache_key="gemini_text_embeddings",
            file_path=GEMINI_TEXT_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.90,
            default_threshold_neighbor=0.85,
        ),
        ProviderEntry(
            name="gemini_ast",
            label="Gemini-AST",
            cache_key="gemini_ast_embeddings",
            file_path=GEMINI_AST_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            default_threshold_pair=0.90,
            default_threshold_neighbor=0.85,
        ),
        ProviderEntry(
            name="qwen_text",
            label="Qwen-Text",
            cache_key="qwen_text_embeddings",
            file_path=QWEN_TEXT_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.90,
            default_threshold_neighbor=0.85,
        ),
        ProviderEntry(
            name="qwen_ast",
            label="Qwen-AST",
            cache_key="qwen_ast_embeddings",
            file_path=QWEN_AST_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            default_threshold_pair=0.90,
            default_threshold_neighbor=0.85,
        ),
        # Jina raw query/passage caches (standalone=True): persisted and
        # orphan-cleaned like any cache, but consumed by the dedicated Jina
        # similarity path and the Combined build — never the cosine flow.
        ProviderEntry(
            name="jina_text_query",
            label="Jina-Text-Query",
            cache_key="jina_text_query_embeddings",
            file_path=JINA_TEXT_QUERY_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            standalone=True,
        ),
        ProviderEntry(
            name="jina_text_passage",
            label="Jina-Text-Passage",
            cache_key="jina_text_passage_embeddings",
            file_path=JINA_TEXT_PASSAGE_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            standalone=True,
        ),
        ProviderEntry(
            name="jina_ast_query",
            label="Jina-AST-Query",
            cache_key="jina_ast_query_embeddings",
            file_path=JINA_AST_QUERY_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            standalone=True,
        ),
        ProviderEntry(
            name="jina_ast_passage",
            label="Jina-AST-Passage",
            cache_key="jina_ast_passage_embeddings",
            file_path=JINA_AST_PASSAGE_EMBEDDINGS_FILE,
            hash_type=HashType.AST,
            standalone=True,
        ),
        ProviderEntry(
            name="combined",
            label="Combined",
            cache_key="combined_embeddings",
            file_path=COMBINED_EMBEDDINGS_FILE,
            hash_type=HashType.TEXT,
            default_threshold_pair=0.88,
            default_threshold_neighbor=0.82,
        ),
    ],
    combined_key="combined_embeddings",
)

# Default config values shared by load_baselines and load_minimal_baselines
_DEFAULT_CONFIG = {
    "similarity_threshold_pair": 0.86,
    "similarity_threshold_neighbor": 0.80,
    "min_loc_for_similarity": 1,
    "pca_variance_threshold": 0.99,
    "refactor_index_threshold": 12.0,
    "refactor_index_top_n": 5,
}


def get_valid_hashes(baselines: dict[str, object]) -> tuple[set[str], set[str], dict[str, str]]:
    """Extract valid hashes from function_hashes.

    Parameters
    ----------
    baselines : dict[str, object]
        Baselines dict whose ``function_hashes`` entry is inspected.

    Returns
    -------
    tuple[set[str], set[str], dict[str, str]]
        ``(valid_text_hashes, valid_ast_hashes, text_to_ast_map)`` where
        the sets collect the text and AST hashes of every entry and the
        map maps each ``text_hash -> hash`` pair for combined lookup.

    Raises
    ------
    TypeError
        If a ``function_hashes`` entry is not ``str`` or ``dict``.
    """
    function_hashes = _as_str_object_dict(
        baselines.get("function_hashes", {}),
        context="function_hashes",
    )
    valid_text_hashes: set[str] = set()
    valid_ast_hashes: set[str] = set()
    text_to_ast_map: dict[str, str] = {}

    for entry in function_hashes.values():
        if is_object_dict(entry):
            ast_hash_obj = entry.get("hash")
            text_hash_obj = entry.get("text_hash")
            if isinstance(ast_hash_obj, str) and ast_hash_obj:
                ast_hash = ast_hash_obj
                valid_ast_hashes.add(ast_hash)
            if isinstance(text_hash_obj, str) and text_hash_obj:
                text_hash = text_hash_obj
                valid_text_hashes.add(text_hash)
            if (
                isinstance(ast_hash_obj, str)
                and ast_hash_obj
                and isinstance(text_hash_obj, str)
                and text_hash_obj
            ):
                text_to_ast_map[text_hash_obj] = ast_hash_obj
        elif isinstance(entry, str):
            # Legacy format: entry is just the hash string (AST only)
            valid_ast_hashes.add(entry)
        else:
            msg = "function_hashes entries must be str or dict"
            raise TypeError(msg)

    return valid_text_hashes, valid_ast_hashes, text_to_ast_map


def load_minimal_baselines() -> dict[str, object]:
    """Load only config and function_hashes (no embeddings).

    This is faster than load_baselines() when embeddings will be loaded lazily.

    Returns
    -------
    dict[str, object]
        Baselines dict with default config plus ``function_hashes`` and any
        extra top-level keys from the baselines JSON file. Embedding caches
        are not loaded.

    Raises
    ------
    TypeError
        If the baselines file holds anything but a JSON object. An empty list
        or string is read as an empty object.
    """
    baselines: dict[str, object] = {
        "function_hashes": {},
        "config": _DEFAULT_CONFIG.copy(),
    }

    baselines_path = baselines_file()
    if baselines_path.exists():
        with baselines_path.open(encoding="utf-8") as f:
            saved = load_json(f.read())
        if is_json_object(saved):
            baselines.update(saved)
        elif saved not in ([], ""):
            msg = f"{baselines_path} must contain a JSON object"
            raise TypeError(msg)

    hashes_file = function_hashes_file()
    if hashes_file.exists():
        with hashes_file.open(encoding="utf-8") as f:
            baselines["function_hashes"] = json.load(f)

    return baselines


def load_provider_embeddings(
    baselines: dict[str, object],
    cache_key: str,
) -> dict[str, list[float]]:
    """Load a single provider's embeddings lazily.

    If already loaded in baselines, returns existing. Otherwise loads from file.
    For combined provider, also loads the 10 cosine base providers and the 4 Jina
    raw query/passage caches if needed.

    Parameters
    ----------
    baselines : dict[str, object]
        Shared in-memory baseline state; populated in place when loading
        from disk.
    cache_key : str
        Key selecting the provider cache to load.

    Returns
    -------
    dict[str, list[float]]
        Mapping of hash to embedding vector for the requested provider.
    """
    with _SAVE_LOCK:
        # Already loaded?
        if baselines.get(cache_key):
            return _as_embedding_cache(baselines[cache_key], context=cache_key)

        # Combined requires the 10 cosine base providers plus the 4 Jina raw caches
        if cache_key == REGISTRY.combined.cache_key:
            for dep_key in REGISTRY.combined_dependencies + REGISTRY.standalone_dependencies:
                if dep_key not in baselines or not baselines[dep_key]:
                    file_path = REGISTRY.files.get(dep_key)
                    if file_path:
                        baselines[dep_key] = _load_compressed_embeddings(file_path)

        # Load the requested provider
        file_path = REGISTRY.files.get(cache_key)
        if file_path:
            baselines[cache_key] = _load_compressed_embeddings(file_path)

        return _as_embedding_cache(baselines.get(cache_key, {}), context=cache_key)


def load_baselines() -> dict[str, object]:
    """Load baselines from JSON file with fallback to empty defaults.

    Returns
    -------
    dict[str, object]
        Baselines dict with config, function_hashes, and every registered
        embedding cache loaded from its compressed file (empty caches for
        missing files).
    """
    baselines = load_minimal_baselines()

    # Load all embedding caches using provider mapping
    for cache_key, file_path in REGISTRY.files.items():
        baselines[cache_key] = _load_compressed_embeddings(file_path)

    return baselines


# Guards the read-modify-write of the in-memory `baselines` dict and its
# on-disk files. _atomic_json_write is already atomic per-file, but
# multiple threads (e.g. the ThreadPoolExecutor in code_similarity.py, one
# per embedding provider) can call save_baselines() concurrently on the
# *same* dict/files — without this lock two saves could interleave and
# each overwrite the other's provider-specific cache updates.
_SAVE_LOCK = threading.Lock()


def merge_embedding_caches(
    baselines: dict[str, object],
    updates: dict[str, dict[str, list[float]]],
) -> None:
    """Merge provider updates into shared baselines under the storage lock.

    Parameters
    ----------
    baselines : dict[str, object]
        Shared in-memory baseline state.
    updates : dict[str, dict[str, list[float]]]
        Cache-key to newly fetched embedding mappings.

    Notes
    -----
    Provider API calls can run concurrently, but their writes must not overlap
    a persistence snapshot. This helper keeps those short in-memory merges
    under the same lock used by :func:`save_baselines`.
    """
    with _SAVE_LOCK:
        for cache_key, new_embeddings in updates.items():
            raw_cache = baselines.get(cache_key)
            if raw_cache is None:
                cache: dict[str, list[float]] = {}
                baselines[cache_key] = cache
            else:
                cache = _as_embedding_cache(raw_cache, context=cache_key)
            cache.update(new_embeddings)


def save_baselines(baselines: dict[str, object]) -> None:
    """Save baselines atomically under the storage lock.

    Config-level keys, ``function_hashes``, and each embedding cache are
    written as separate files; embeddings and function_hashes are saved
    separately from the main baselines JSON.

    Parameters
    ----------
    baselines : dict[str, object]
        Shared in-memory baseline state to persist; not modified.
    """
    with _SAVE_LOCK:
        _save_baselines_unlocked(baselines)


def _save_baselines_unlocked(baselines: dict[str, object]) -> None:
    """Save baselines to disk without holding the lock (caller must hold it).

    Splits the shared dict into three groups — non-embedding top-level keys,
    ``function_hashes`` (skipped when empty), and per-provider embedding
    caches (each written only when non-empty) — and writes each group to
    its own file atomically.

    Parameters
    ----------
    baselines : dict[str, object]
        Baselines mapping to persist.
    """
    baselines_path = baselines_file()
    baselines_path.parent.mkdir(parents=True, exist_ok=True)

    # Snapshot cache values without removing them from the shared dictionary.
    # The provider similarity checks populate several cache keys concurrently;
    # temporarily popping every key here made other workers observe empty
    # caches and caused intermittent PCA/similarity failures.
    embedding_caches = {
        key: dict(
            _as_embedding_cache(baselines.get(key, {}), context=key),
        )
        for key in REGISTRY.files
    }
    function_hashes = dict(
        _as_str_object_dict(
            baselines.get("function_hashes", {}),
            context="function_hashes",
        ),
    )
    main_baselines = {
        key: value
        for key, value in baselines.items()
        if key not in REGISTRY.files and key != "function_hashes"
    }

    # Save main baselines
    _atomic_json_write(main_baselines, baselines_path, prefix="baselines_")

    # Save function_hashes
    if function_hashes:
        _atomic_json_write(function_hashes, function_hashes_file(), prefix="hashes_")

    # Save embedding caches using provider mapping
    for cache_key, file_path in REGISTRY.files.items():
        cache_obj = embedding_caches.get(cache_key, {})
        if cache_obj:
            cache = _as_embedding_cache(cache_obj, context=cache_key)
            _save_compressed_embeddings(cache, file_path)
