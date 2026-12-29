"""Code Similarity Detection Tests.

Ported from ``aa-ml/mega-scrapper/tests/test_code_similarity.py``. This
module detects near-duplicate functions using embedding providers:
- Text variants: signature + docstring + comments (keyed by text_hash)
- AST variants: ast.unparse() output (keyed by hash)
- Jina variants: asymmetric query/passage retrieval (symmetrized cross-score)
- Combined: 14-way concatenation of all base embeddings

Each variant detects:
- Pairwise similarity detection (finds copy-paste code)
- Neighbor clustering (finds functions with multiple similar counterparts)
- Refactor index computation (combines complexity + similarity for priority)

Providers:
- OpenAI-Text, OpenAI-AST (text-embedding-3-large)
- Codestral-Text, Codestral-AST (codestral-embed via OpenRouter)
- Voyage-Text, Voyage-AST (voyage-code-3)
- Gemini-Text, Gemini-AST (gemini-embedding-2)
- Qwen-Text, Qwen-AST (qwen3-embedding-8b)
- Jina-Text (nl2code), Jina-AST (code2code) (jina-code-embeddings-1.5b)
- Combined (14-way concatenation)

Baseline Management:
    Run ``pytest --update-baselines`` to update similarity baselines.
    Review the diff in ``tests/baselines/similarity.json`` and commit via PR.

    For similarity tests without API calls:
    Run ``pytest -m similarity --cached-only`` to use only cached embeddings.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING

import pytest

from pykissembed._typed_json import is_json_list
from pykissembed.jev import read_threshold
from pykissembed.similarity import (
    CODESTRAL_AST_PROVIDER,
    CODESTRAL_TEXT_PROVIDER,
    COMBINED_PROVIDER,
    GEMINI_AST_PROVIDER,
    GEMINI_TEXT_PROVIDER,
    JINA_AST_PROVIDER,
    JINA_TEXT_PROVIDER,
    OPENAI_AST_PROVIDER,
    OPENAI_TEXT_PROVIDER,
    QWEN_AST_PROVIDER,
    QWEN_TEXT_PROVIDER,
    VOYAGE_AST_PROVIDER,
    VOYAGE_TEXT_PROVIDER,
    FunctionInfo,
    ProviderEntry,
    run_jina_similarity_checks,
    run_provider_similarity_checks,
)
from pykissembed.similarity.complexity import load_all_complexity_maps
from pykissembed.similarity.consolidation import triage_flagged_pairs
from pykissembed.similarity.embeddings import is_str_object_dict

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pykissembed.similarity.types import FlaggedEdge, PCAModel

type SharedBaselines = dict[str, object]
type SimilarityPcaCache = dict[str, tuple[PCAModel | None, int, bool]]

_CONSOLIDATION_FAIL_KEY = "consolidation_fail_score"
_DEFAULT_CONSOLIDATION_FAIL_SCORE = 1.0
_MAX_CONSOLIDATION_LEVEL = 3.0


def _extract_int(config: dict[str, object], key: str, default: int) -> int:
    """Read an integer configuration value, defaulting only for a missing key.

    Parameters
    ----------
    config : dict[str, object]
        Configuration dictionary.
    key : str
        Key to look up.
    default : int
        Fallback value if the key is missing; invalid values raise instead.

    Returns
    -------
    int
        The configured value or missing-key default, without coercion.

    Raises
    ------
    TypeError
        If the selected value is not an instance of ``int``.

    Notes
    -----
    Booleans pass the ``isinstance`` check because ``bool`` subclasses ``int``
    and are returned unchanged.
    """
    raw_value = config.get(key, default)
    if not isinstance(raw_value, int):
        msg = f"config['{key}'] must be int"
        raise TypeError(msg)
    return raw_value


def _extract_str_list(config: dict[str, object], key: str) -> list[str]:
    """Extract a list[str] from config.

    Parameters
    ----------
    config : dict[str, object]
        Configuration dictionary.
    key : str
        Key to look up.

    Returns
    -------
    list[str]
        The extracted string list.

    Raises
    ------
    TypeError
        If the value exists but is not a list of strings.
    """
    raw_value = config.get(key, [])
    if not is_json_list(raw_value):
        msg = f"config['{key}'] must be list[str]"
        raise TypeError(msg)
    validated: list[str] = []
    for item in raw_value:
        if not isinstance(item, str):
            msg = f"config['{key}'] must be list[str]"
            raise TypeError(msg)
        validated.append(item)
    return validated


def _extract_float(config: dict[str, object], key: str, default: float) -> float:
    """Extract a float from config, falling back to *default*.

    Parameters
    ----------
    config : dict[str, object]
        Configuration dictionary.
    key : str
        Key to look up.
    default : float
        Fallback value if key is missing.

    Returns
    -------
    float
        The extracted float value.

    Raises
    ------
    TypeError
        If the value exists but is not numeric.
    """
    raw_value = config.get(key, default)
    if not isinstance(raw_value, int | float):
        msg = f"config['{key}'] must be float"
        raise TypeError(msg)
    return float(raw_value)


def _run_similarity_test(
    provider: ProviderEntry,
    shared_baselines: SharedBaselines,
    shared_functions: list[FunctionInfo],
    pca_cache: SimilarityPcaCache,
    *,
    update_baselines: bool,
    cached_only: bool,
    flagged: list[FlaggedEdge] | None = None,
) -> None:
    """Run the similarity checks for one embedding provider.

    Uses session-scoped shared_baselines, shared_functions, and pca_cache
    to avoid re-loading embeddings and re-fitting PCA for each test.

    Parameters
    ----------
    provider : ProviderEntry
        The embedding provider to test.
    shared_baselines : SharedBaselines
        Session-scoped baselines dict.
    shared_functions : list[FunctionInfo]
        Session-scoped list of extracted functions.
    pca_cache : SimilarityPcaCache
        Session-scoped PCA model cache.
    update_baselines : bool
        Whether to update baselines instead of checking.
    cached_only : bool
        If True, skip when embeddings are missing.
    flagged : list[FlaggedEdge] | None
        Receives each pair behind a violation, when given.

    Raises
    ------
    TypeError
        If ``shared_baselines["config"]`` is not ``dict[str, object]``.
    """
    raw_config = shared_baselines.get("config", {})
    if not is_str_object_dict(raw_config):
        msg = "shared_baselines['config'] must be dict[str, object]"
        raise TypeError(msg)
    config = raw_config
    min_loc = _extract_int(config, "min_loc_for_similarity", 1)
    excluded_dirs = _extract_str_list(config, "excluded_directories")
    # Three-level fallback lets a consumer override a threshold for one
    # provider without having to also set it for every other one: a
    # provider-specific key wins, then a shared key across all providers,
    # then the provider's own hardcoded default.
    threshold_pair = _extract_float(
        config,
        provider.threshold_pair_key,
        _extract_float(config, "similarity_threshold_pair", provider.default_threshold_pair),
    )
    threshold_neighbor = _extract_float(
        config,
        provider.threshold_neighbor_key,
        _extract_float(
            config,
            "similarity_threshold_neighbor",
            provider.default_threshold_neighbor,
        ),
    )

    # Filter functions by min_loc / excluded directories, deep copy to avoid mutation
    functions: list[FunctionInfo] = [
        copy.deepcopy(func)
        for func in shared_functions
        if func.loc >= min_loc and not any(directory in func.file for directory in excluded_dirs)
    ]

    # Jina providers are asymmetric (query/passage) and use a dedicated
    # symmetrized-matrix path; every other provider uses single-vector cosine.
    run_checks = (
        run_jina_similarity_checks if provider.standalone else run_provider_similarity_checks
    )
    run_checks(
        baselines=shared_baselines,
        functions=functions,
        update_baselines=update_baselines,
        cached_only=cached_only,
        provider=provider,
        threshold_pair=threshold_pair,
        threshold_neighbor=threshold_neighbor,
        load_complexity_maps_fn=load_all_complexity_maps,
        pca_cache=pca_cache,
        class_function_proximity=min_loc,
        flagged=flagged,
    )


def _review_similarity_failures(
    failures: dict[str, BaseException],
    flagged: dict[str, list[FlaggedEdge]],
    shared_baselines: SharedBaselines,
    paths: list[Path],
    *,
    cached_only: bool,
) -> list[str]:
    """Send flagged pairs to the Jev review and build any failure text.

    Parameters
    ----------
    failures : dict[str, BaseException]
        Similarity failures keyed by provider label.
    flagged : dict[str, list[FlaggedEdge]]
        Pairs recorded by each provider.
    shared_baselines : SharedBaselines
        Baselines holding the optional consolidation bar.
    paths : list[Path]
        Source directories searched for callers.
    cached_only : bool
        Use stored Jev decisions only.

    Returns
    -------
    list[str]
        The review report and original provider detail, or an empty list
        when every flagged pair cleared.
    """
    if not failures:
        return []
    report = triage_flagged_pairs(
        {label: flagged[label] for label in failures},
        paths,
        fail_score=read_threshold(
            shared_baselines.get("config"),
            key=_CONSOLIDATION_FAIL_KEY,
            default=_DEFAULT_CONSOLIDATION_FAIL_SCORE,
            max_level=_MAX_CONSOLIDATION_LEVEL,
        ),
        cached_only=cached_only,
    )
    if report is None:
        return []
    detail = "\n".join(f"  {name}: {exc}" for name, exc in failures.items())
    return [report, f"Embedding detail:\n{detail}"]


_PARALLEL_PROVIDERS: list[ProviderEntry] = [
    OPENAI_TEXT_PROVIDER,
    OPENAI_AST_PROVIDER,
    CODESTRAL_TEXT_PROVIDER,
    CODESTRAL_AST_PROVIDER,
    VOYAGE_TEXT_PROVIDER,
    VOYAGE_AST_PROVIDER,
    GEMINI_TEXT_PROVIDER,
    GEMINI_AST_PROVIDER,
    QWEN_TEXT_PROVIDER,
    QWEN_AST_PROVIDER,
    JINA_TEXT_PROVIDER,
    JINA_AST_PROVIDER,
]


def _collect_provider_outcomes(
    providers: list[ProviderEntry],
    run_one: Callable[[ProviderEntry], None],
    flagged: dict[str, list[FlaggedEdge]],
) -> tuple[dict[str, BaseException], dict[str, BaseException], dict[str, str]]:
    """Run providers concurrently and sort their outcomes.

    Interrupts and exit requests are re-raised instead of being recorded.

    Parameters
    ----------
    providers : list[ProviderEntry]
        Providers to run.
    run_one : Callable[[ProviderEntry], None]
        Runs the similarity check for one provider.
    flagged : dict[str, list[FlaggedEdge]]
        Pairs recorded by each provider while it runs.

    Returns
    -------
    tuple[dict[str, BaseException], dict[str, BaseException], dict[str, str]]
        Provider errors, similarity failures with recorded pairs, and skip
        messages, each keyed by provider label.
    """
    errors: dict[str, BaseException] = {}
    similarity_failures: dict[str, BaseException] = {}
    skips: dict[str, str] = {}
    # One worker per provider (not a bounded pool): a provider with missing
    # embeddings populates them over its own API, so full parallelism bounds
    # wall-clock time by the slowest single provider rather than by the sum
    # of all of them.
    with ThreadPoolExecutor(max_workers=len(providers)) as executor:
        futures = {executor.submit(run_one, p): p for p in providers}
        for future in as_completed(futures):
            provider = futures[future]
            exc = future.exception()
            if exc is None:
                continue
            if isinstance(exc, pytest.skip.Exception):
                skips[provider.label] = str(exc)
            elif isinstance(exc, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                # Interrupts and exit requests stop the run instead of being
                # reported as one provider's failure.
                raise exc
            elif isinstance(exc, pytest.fail.Exception) and flagged[provider.label]:
                similarity_failures[provider.label] = exc
            else:
                # Future.exception() collects every provider failure without a
                # blind exception handler, so all of them are reported at once.
                errors[provider.label] = exc
    return errors, similarity_failures, skips


def _run_provider_gate(
    providers: list[ProviderEntry],
    shared_baselines: SharedBaselines,
    shared_functions: list[FunctionInfo],
    pca_cache: SimilarityPcaCache,
    paths: list[Path],
    *,
    update_baselines: bool,
    cached_only: bool,
    jev_review_cached_only: bool,
) -> None:
    """Run providers, review their flagged pairs, and fail or skip the test.

    Parameters
    ----------
    providers : list[ProviderEntry]
        Providers this gate checks.
    shared_baselines : SharedBaselines
        Session-scoped baselines dict.
    shared_functions : list[FunctionInfo]
        Session-scoped list of extracted functions.
    pca_cache : SimilarityPcaCache
        Session-scoped PCA model cache.
    paths : list[Path]
        Source directories searched for callers of flagged functions.
    update_baselines : bool
        Whether to update baselines instead of checking.
    cached_only : bool
        If True, skip when embeddings are missing.
    jev_review_cached_only : bool
        If True, the review uses stored Jev decisions and sends no source.
    """
    if not shared_functions:
        pytest.skip("No [tool.pykissembed] paths configured")
    # Each worker appends only to its own provider's list.
    flagged: dict[str, list[FlaggedEdge]] = {p.label: [] for p in providers}

    def _run_one(provider: ProviderEntry) -> None:
        """Run the similarity test for one provider with the shared fixtures.

        Parameters
        ----------
        provider : ProviderEntry
            The embedding provider to test.
        """
        _run_similarity_test(
            provider,
            shared_baselines,
            shared_functions,
            pca_cache,
            update_baselines=update_baselines,
            cached_only=cached_only,
            flagged=flagged[provider.label],
        )

    errors, similarity_failures, skips = _collect_provider_outcomes(providers, _run_one, flagged)
    # Review after the pool exits: the Jev cache connection is thread-bound.
    failure_parts = _review_similarity_failures(
        similarity_failures,
        flagged,
        shared_baselines,
        paths,
        cached_only=jev_review_cached_only,
    )
    if errors:
        detail = "\n".join(f"  {name}: {exc}" for name, exc in errors.items())
        failure_parts.insert(0, f"Provider failures:\n{detail}")
    if failure_parts:
        pytest.fail("\n\n".join(failure_parts), pytrace=False)

    # Some providers skipping (e.g. no API key) still passes: the others were
    # checked. Only a run where every provider skipped is reported as a skip.
    if skips and len(skips) == len(providers):
        pytest.skip("All providers skipped:\n" + "\n".join(f"  {n}: {m}" for n, m in skips.items()))


@pytest.mark.similarity
def test_providers_parallel(
    shared_baselines: SharedBaselines,
    shared_functions: list[FunctionInfo],
    pca_cache: SimilarityPcaCache,
    pykissembed_paths: list[Path],
    *,
    update_baselines: bool,
    cached_only: bool,
    jev_review_cached_only: bool,
) -> None:
    """Run all non-combined providers, then review flagged pairs with Jev.

    The Jev review decides each flagged pair; a grade with confidence below
    0.35 only warns. Provider errors always fail the test.

    Parameters
    ----------
    update_baselines : bool
        Whether to update baselines instead of checking.
    cached_only : bool
        If True, skip when embeddings are missing.
    jev_review_cached_only : bool
        If True, the review uses stored Jev decisions and sends no source.
    shared_baselines : SharedBaselines
        Session-scoped baselines dict.
    shared_functions : list[FunctionInfo]
        Session-scoped list of extracted functions.
    pca_cache : SimilarityPcaCache
        Session-scoped PCA model cache.
    pykissembed_paths : list[Path]
        Source directories searched for callers of flagged functions.

    """
    _run_provider_gate(
        _PARALLEL_PROVIDERS,
        shared_baselines,
        shared_functions,
        pca_cache,
        pykissembed_paths,
        update_baselines=update_baselines,
        cached_only=cached_only,
        jev_review_cached_only=jev_review_cached_only,
    )


@pytest.mark.similarity
@pytest.mark.experimental
def test_combined_similarity(
    shared_baselines: SharedBaselines,
    shared_functions: list[FunctionInfo],
    pca_cache: SimilarityPcaCache,
    pykissembed_paths: list[Path],
    *,
    update_baselines: bool,
    cached_only: bool,
    jev_review_cached_only: bool,
) -> None:
    """Run the combined provider, then review its flagged pairs with Jev.

    Parameters
    ----------
    update_baselines : bool
        Whether to update baselines instead of checking.
    cached_only : bool
        If True, skip when embeddings are missing.
    jev_review_cached_only : bool
        If True, the review uses stored Jev decisions and sends no source.
    shared_baselines : SharedBaselines
        Session-scoped baselines dict.
    shared_functions : list[FunctionInfo]
        Session-scoped list of extracted functions.
    pca_cache : SimilarityPcaCache
        Session-scoped PCA model cache.
    pykissembed_paths : list[Path]
        Source directories searched for callers of flagged functions.
    """
    _run_provider_gate(
        [COMBINED_PROVIDER],
        shared_baselines,
        shared_functions,
        pca_cache,
        pykissembed_paths,
        update_baselines=update_baselines,
        cached_only=cached_only,
        jev_review_cached_only=jev_review_cached_only,
    )
