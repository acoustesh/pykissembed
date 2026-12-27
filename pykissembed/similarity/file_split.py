"""File split proposal generator using PCA and k-means clustering.

Ported from ``mega-scrapper/tests/similarity/file_split.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pykissembed._typed_json import is_json_list, is_json_object, is_object_dict
from pykissembed.similarity.ast_helpers import extract_function_infos_from_file
from pykissembed.similarity.pca import cluster_functions_kmeans_with_pca, fit_pca

if TYPE_CHECKING:
    from pathlib import Path

_MIN_FUNCTIONS_FOR_SPLIT = 4
_SPLIT_CLUSTER_COUNT = 2


def _as_embeddings_cache(value: object) -> dict[str, list[float]]:
    """Validate a dictionary as an embeddings cache.

    Any malformed entry discards the whole cache, returning ``{}``.

    Parameters
    ----------
    value : object
        Candidate ``embeddings`` mapping from the baselines dict.

    Returns
    -------
    dict[str, list[float]]
        The embeddings cache.
    """
    if not is_json_object(value):
        return {}

    # Any single malformed entry discards the *entire* cache rather than
    # just that entry: a shape mismatch usually signals a stale/corrupted
    # baselines file, and partially trusting it risks silently pairing
    # embeddings from two incompatible schema versions.
    validated: dict[str, list[float]] = {}
    for key, vector in value.items():
        if not is_json_list(vector):
            return {}
        numbers = [item for item in vector if isinstance(item, int | float)]
        if len(numbers) != len(vector):
            return {}
        # Build the coerced mapping rather than relabelling the input: JSON
        # stores a whole-number component as int, so the declared list[float]
        # would otherwise be untrue.
        validated[key] = [float(item) for item in numbers]

    return validated


def _as_config(value: object) -> dict[str, object]:
    """Validate a dictionary as a configuration object.

    Non-string keys are dropped; non-dicts yield an empty mapping.

    Parameters
    ----------
    value : object
        Candidate ``config`` mapping from the baselines dict.

    Returns
    -------
    dict[str, object]
        The configuration object.
    """
    if not is_object_dict(value):
        return {}
    return {key: entry for key, entry in value.items() if isinstance(key, str)}


def generate_file_split_proposal(file_path: Path, baselines: dict[str, object]) -> str | None:
    """Generate a proposal to split a file into two based on k-means clustering.

    Parameters
    ----------
    file_path : Path
        Source file to analyse.
    baselines : dict[str, object]
        Loaded baselines dict supplying cached embeddings and config.

    Returns
    -------
    str or None
        A formatted split proposal string, or ``None`` when a split is not feasible.
    """
    functions = extract_function_infos_from_file(file_path, min_loc=1)

    if len(functions) < _MIN_FUNCTIONS_FOR_SPLIT:
        return None

    embeddings_cache = _as_embeddings_cache(baselines.get("embeddings"))

    # Load cached embeddings
    for func in functions:
        cached = embeddings_cache.get(func.hash)
        if cached is not None:
            func.embedding = cached

    funcs_with_embeddings = [f for f in functions if f.embedding is not None]
    if len(funcs_with_embeddings) < _MIN_FUNCTIONS_FOR_SPLIT:
        return f"  (Cannot generate split proposal: only {len(funcs_with_embeddings)} functions have cached embeddings)"

    config = _as_config(baselines.get("config"))
    pca_variance_obj = config.get("pca_variance_threshold", 0.95)
    pca_variance = float(pca_variance_obj) if isinstance(pca_variance_obj, int | float) else 0.95

    pca_model, n_components, _is_gpu = fit_pca(embeddings_cache, variance_threshold=pca_variance)

    if pca_model is None:
        return "  (Cannot generate split proposal: not enough cached embeddings for PCA)"

    clusters, _ = cluster_functions_kmeans_with_pca(
        funcs_with_embeddings,
        pca_model,
        n_components,
        n_clusters=_SPLIT_CLUSTER_COUNT,
    )

    # k-means can collapse everything into one cluster when the embeddings
    # are nearly identical or there simply aren't enough distinct points —
    # an empty second cluster would produce a "split" that just recreates
    # the original file, so bail out silently instead of proposing that.
    if len(clusters) < _SPLIT_CLUSTER_COUNT or not clusters[0] or not clusters[1]:
        return None

    base_name = file_path.stem
    pca_variance_pct = int(pca_variance * 100)
    lines = [
        "",
        f"  PROPOSED FILE SPLIT for {file_path.name}:",
        f"  {'─' * 60}",
        f"  (Using PCA with {n_components} components explaining {pca_variance_pct}% variance)",
        "",
        f"  File 1: {base_name}_part1{file_path.suffix} ({len(clusters[0])} functions/classes)",
    ]

    lines.extend(
        f"    - {func.name} (lines {func.start_line}-{func.end_line})" for func in clusters[0]
    )
    lines.extend((
        "",
        f"  File 2: {base_name}_part2{file_path.suffix} ({len(clusters[1])} functions/classes)",
    ))
    lines.extend(
        f"    - {func.name} (lines {func.start_line}-{func.end_line})" for func in clusters[1]
    )
    lines.extend(
        (
            "",
            "  Note: Functions are grouped by semantic similarity using PCA + k-means.",
            f"  {'─' * 60}",
        ),
    )

    return "\n".join(lines)
