"""PCA dimensionality reduction and clustering helpers.

Ported from ``mega-scrapper/tests/similarity/pca.py``. Supports GPU (CuPy)
with a CPU fallback: NumPy for wide inputs, scikit-learn otherwise.
"""

from __future__ import annotations

import platform
import warnings
from importlib import import_module
from typing import TYPE_CHECKING, Protocol, TypeGuard, runtime_checkable

import numpy as np
import numpy.typing as npt

from pykissembed.similarity.types import PCAModel

if TYPE_CHECKING:
    from collections.abc import Callable

    from pykissembed.similarity.types import FunctionInfo

# What fit_pca stores per cache key: the fitted model, the component count
# chosen for it, and whether it came from the GPU backend.
type PCACacheEntry = tuple[PCAModel | None, int, bool]

_MIN_EMBEDDINGS_FOR_PCA = 10

# The same tuple as ``ndarray.shape``, whose lengths NumPy annotates as Any.
_shape: Callable[[npt.NDArray[np.floating]], tuple[int, ...]] = np.shape


@runtime_checkable
class _CupyArray(Protocol):
    """Minimal CuPy array protocol used at dynamic boundaries."""

    def get(self) -> npt.NDArray[np.floating]:
        """Return host (NumPy) array.

        Returns
        -------
        npt.NDArray[np.floating]
            The array copied to host (NumPy) memory.
        """
        ...

    def __matmul__(self, other: _CupyArray) -> _CupyArray:
        """Matrix-multiply on the device.

        Parameters
        ----------
        other : _CupyArray
            Right-hand device matrix.

        Returns
        -------
        _CupyArray
            The matrix product.
        """
        ...

    def transpose(self) -> _CupyArray:
        """Return the transposed view.

        Returns
        -------
        _CupyArray
            The array with its axes reversed.
        """
        ...


@runtime_checkable
class _CupyLinalg(Protocol):
    """The single ``cupy.linalg`` function this module calls."""

    def svd(
        self, a: _CupyArray, *, full_matrices: bool
    ) -> tuple[_CupyArray, _CupyArray, _CupyArray]:
        """Compute the singular value decomposition of *a*.

        Parameters
        ----------
        a : _CupyArray
            Matrix to decompose.
        full_matrices : bool
            ``False`` returns the reduced factors.

        Returns
        -------
        tuple[_CupyArray, _CupyArray, _CupyArray]
            ``(u, s, vh)``, with the singular values *s* in descending order.
        """
        ...


@runtime_checkable
class _CupyModule(Protocol):
    """Minimal CuPy module protocol for array conversion and SVD."""

    float32: type[np.float32]
    linalg: _CupyLinalg

    def asarray(self, a: npt.ArrayLike, dtype: object | None = None) -> _CupyArray:
        """Convert array-like input to CuPy array.

        Parameters
        ----------
        a : npt.ArrayLike
            Array-like input to convert.
        dtype : object | None, optional
            Target dtype, or ``None`` (the default) to infer it from *a*.

        Returns
        -------
        _CupyArray
            A CuPy array holding the converted input.
        """
        ...


@runtime_checkable
class _PCAEstimator(Protocol):
    """Fit/transform surface of scikit-learn PCA.

    Deliberately methods-only: ``explained_variance_ratio_`` is not set until
    ``fit()`` has run, so including it would make an unfitted estimator fail
    the isinstance check. Read it through :func:`_explained_variance_ratio`
    after fitting instead.
    """

    def fit(self, x: object) -> object:
        """Fit PCA model.

        Parameters
        ----------
        x : object
            Embedding matrix to fit on.

        Returns
        -------
        object
            The fitted estimator itself, for chaining.
        """
        ...

    def transform(self, x: object) -> object:
        """Transform embeddings.

        Parameters
        ----------
        x : object
            Embedding matrix to project.

        Returns
        -------
        object
            The embeddings projected onto the fitted components.
        """
        ...


def _as_pca_estimator(value: object, *, name: str) -> _PCAEstimator:
    """Check that *value* exposes the fit/transform surface.

    Parameters
    ----------
    value : object
        Candidate estimator from scikit-learn.
    name : str
        Label used in error messages.

    Returns
    -------
    _PCAEstimator
        The same object, narrowed to the estimator protocol.

    Raises
    ------
    TypeError
        If *value* lacks a callable ``fit`` or ``transform``.
    """
    # isinstance against a runtime_checkable Protocol verifies that the methods
    # are present, not that their signatures match — the same guarantee the
    # hasattr checks it replaced provided, but visible to the type checker.
    if not isinstance(value, _PCAEstimator):
        msg = f"{name} must expose callable fit() and transform() methods"
        raise TypeError(msg)
    return value


def _explained_variance_ratio(model: object, *, name: str) -> object:
    """Read ``explained_variance_ratio_`` from a fitted PCA model.

    Parameters
    ----------
    model : object
        A PCA estimator on which ``fit()`` has already been called.
    name : str
        Label used in error messages.

    Returns
    -------
    object
        The raw attribute, left untyped for the array validators downstream.

    Raises
    ------
    TypeError
        If the attribute is absent, which means the model was never fitted.
    """
    ratio: object = getattr(model, "explained_variance_ratio_", None)
    if ratio is None:
        msg = f"{name} has no explained_variance_ratio_; was fit() called?"
        raise TypeError(msg)
    return ratio


def _load_cupy_module() -> _CupyModule:
    """Load CuPy with runtime validation and typed protocol return.

    Returns
    -------
    _CupyModule
        The validated CuPy module typed as ``_CupyModule``.

    Raises
    ------
    TypeError
        If required CuPy attributes are missing.
    """
    cp_module = import_module("cupy")
    if not isinstance(cp_module, _CupyModule):
        msg = "cupy is missing asarray, linalg or float32"
        raise TypeError(msg)
    return cp_module


def _is_floating_array(value: object) -> TypeGuard[npt.NDArray[np.floating]]:
    """Return whether *value* is a NumPy array with a floating dtype.

    Parameters
    ----------
    value : object
        Candidate array from a dynamic (GPU or third-party) boundary.

    Returns
    -------
    bool
        ``True`` when *value* is an ``ndarray`` whose dtype is a subtype of
        ``np.floating``. As a ``TypeGuard`` this makes the dtype check itself
        the proof the checker follows, instead of an unchecked assertion.
    """
    return isinstance(value, np.ndarray) and bool(np.issubdtype(value.dtype, np.floating))


def _to_numpy_float_array(value: object, *, name: str) -> npt.NDArray[np.floating]:
    """Validate and convert dynamic arrays to NumPy floating arrays.

    Parameters
    ----------
    value : object
        Candidate array from a dynamic (GPU or third-party) boundary.
    name : str
        Label used in error messages to identify the offending value.

    Returns
    -------
    npt.NDArray[np.floating]
        The input array validated as a floating NumPy ndarray.

    Raises
    ------
    TypeError
        If *value* is not a NumPy ndarray with a floating dtype.
    """
    if not isinstance(value, np.ndarray):
        msg = f"{name} must be a NumPy ndarray, got {type(value)!r}"
        raise TypeError(msg)
    if not _is_floating_array(value):
        msg = f"{name} must have a floating dtype, got {value.dtype!r}"
        raise TypeError(msg)
    return value


def _to_numpy_from_cupy(value: object, *, name: str) -> npt.NDArray[np.floating]:
    """Convert CuPy-like arrays to validated NumPy floating arrays.

    Parameters
    ----------
    value : object
        CuPy-like array exposing a callable ``.get()`` method.
    name : str
        Label used in error messages to identify the offending value.

    Returns
    -------
    npt.NDArray[np.floating]
        The converted and validated floating NumPy ndarray.

    Raises
    ------
    TypeError
        If *value* is not a CuPy-like array with a callable ``.get()`` method.
    """
    if not isinstance(value, _CupyArray) or not callable(value.get):
        msg = f"{name} must be a CuPy-like array with a callable .get() method"
        raise TypeError(msg)
    return _to_numpy_float_array(value.get(), name=name)


def _load_sklearn_pca_class() -> Callable[..., object]:
    """Load sklearn PCA class dynamically to avoid stub dependency.

    Returns
    -------
    Callable[..., object]
        The ``sklearn.decomposition.PCA`` class.

    Raises
    ------
    TypeError
        If ``sklearn.decomposition.PCA`` is unavailable.
    """
    decomp_module = import_module("sklearn.decomposition")
    pca_cls = getattr(decomp_module, "PCA", None)
    if not isinstance(pca_cls, type):
        msg = "sklearn.decomposition.PCA is unavailable"
        raise TypeError(msg)
    return pca_cls


def _load_sklearn_kmeans_class() -> Callable[..., object]:
    """Load sklearn KMeans class dynamically to avoid stub dependency.

    Returns
    -------
    Callable[..., object]
        The ``sklearn.cluster.KMeans`` class.

    Raises
    ------
    TypeError
        If ``sklearn.cluster.KMeans`` is unavailable.
    """
    cluster_module = import_module("sklearn.cluster")
    kmeans_cls = getattr(cluster_module, "KMeans", None)
    if not isinstance(kmeans_cls, type):
        msg = "sklearn.cluster.KMeans is unavailable"
        raise TypeError(msg)
    return kmeans_cls


def _load_gpu_backend() -> _CupyModule | None:
    """Return CuPy when it can run an SVD on a CUDA device.

    Returns
    -------
    _CupyModule | None
        The CuPy module, or ``None`` when CuPy is not installed or has no
        usable device, driver or CUDA library; callers then use the CPU.
    """
    try:
        cp = _load_cupy_module()
        # A 1x1 SVD touches the device and loads cuSOLVER, so a missing
        # driver or library fails here rather than in the middle of a fit.
        _ = cp.linalg.svd(cp.asarray([[1.0]], dtype=cp.float32), full_matrices=False)
    # CuPy reports a missing device, driver or CUDA library as RuntimeError.
    except (ImportError, RuntimeError):
        return None
    return cp


class _CupyPCA:
    """PCA fitted on the GPU with CuPy's reduced SVD.

    The reduced SVD of the centered samples-by-features matrix needs
    ``O(samples * features + min(samples, features)**2)`` device memory and
    never forms a features-by-features covariance matrix, so wide inputs fit.
    Centering and the variance ratios stay on the host, and ``transform``
    takes and returns NumPy arrays like scikit-learn's PCA.
    """

    def __init__(self, cp: _CupyModule, x: npt.NDArray[np.float32]) -> None:
        """Fit the model on *x*.

        Parameters
        ----------
        cp : _CupyModule
            The loaded CuPy module.
        x : npt.NDArray[np.float32]
            Samples-by-features embedding matrix.
        """
        self._cp: _CupyModule = cp
        self.mean_: npt.NDArray[np.float32] = x.mean(axis=0)
        # ponytail: the SVD also builds U (samples x k), as large as x for tall
        # inputs; use a covariance eigh there if GPU memory becomes the limit.
        _, singular, vh = cp.linalg.svd(cp.asarray(x - self.mean_), full_matrices=False)
        self._components_t: _CupyArray = vh.transpose()
        variance: npt.NDArray[np.floating] = np.square(
            _to_numpy_from_cupy(singular, name="singular values")
        )
        self.explained_variance_ratio_: npt.NDArray[np.floating] = variance / variance.sum()

    def transform(self, x: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Project *x* onto the fitted components.

        Parameters
        ----------
        x : npt.NDArray[np.floating]
            Embedding matrix with the fitted feature count.

        Returns
        -------
        npt.NDArray[np.floating]
            One row per input and one column per component, highest
            variance first.
        """
        centered = self._cp.asarray(x - self.mean_, dtype=self._cp.float32)
        return _to_numpy_from_cupy(centered @ self._components_t, name="transformed")


class _GramPCA:
    """PCA fitted on the CPU for inputs with more features than samples.

    The samples-by-samples Gram matrix has the same nonzero eigenvalues as the
    features-by-features covariance (up to scale), so its small
    eigendecomposition replaces an SVD of the whole wide matrix.
    """

    def __init__(self, x: npt.NDArray[np.float32]) -> None:
        """Fit the model on *x*.

        Parameters
        ----------
        x : npt.NDArray[np.float32]
            Samples-by-features embedding matrix.
        """
        # float64: forming the Gram matrix squares the condition number, which
        # float32 has too few digits to absorb.
        centered = x.astype(np.float64)
        mean = centered.mean(axis=0)
        centered -= mean
        self.mean_: npt.NDArray[np.float32] = mean.astype(np.float32)
        eigenvalues, vectors = np.linalg.eigh(np.linalg.matmul(centered, centered.T))
        # eigh sorts ascending, PCA descending; rounding can push a zero
        # eigenvalue slightly below zero.
        variance: npt.NDArray[np.float64] = np.maximum(eigenvalues[::-1], 0.0)
        # Centering always leaves at least one direction without variance.
        # Its eigenvalue is rounding noise, so project it to zero instead of
        # dividing by it.
        cutoff = variance.item(0) * max(_shape(x)) * np.finfo(np.float64).eps
        kept = variance > cutoff
        scale = np.zeros_like(variance)
        scale[kept] = 1.0 / np.sqrt(variance[kept])
        self._components_t: npt.NDArray[np.float32] = np.linalg.matmul(
            centered.T, vectors[:, ::-1] * scale
        ).astype(np.float32)
        self.explained_variance_ratio_: npt.NDArray[np.float64] = variance / variance.sum()

    def transform(self, x: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Project *x* onto the fitted components.

        Parameters
        ----------
        x : npt.NDArray[np.floating]
            Embedding matrix with the fitted feature count.

        Returns
        -------
        npt.NDArray[np.floating]
            One row per input and one column per component, highest
            variance first.
        """
        centered = np.asarray(x - self.mean_, dtype=np.float32)
        return np.linalg.matmul(centered, self._components_t)


def fit_pca(
    embeddings_cache: dict[str, list[float]],
    variance_threshold: float,
    *,
    pca_cache: dict[str, tuple[PCAModel | None, int, bool]] | None = None,
    cache_key: str = "",
) -> tuple[PCAModel | None, int, bool]:
    """Fit PCA on embeddings cache for dimensionality reduction.

    When *pca_cache* and *cache_key* are supplied the result is stored and
    returned from cache on subsequent calls with the same key.
    The GPU path uses a reduced SVD, so it never allocates a
    feature-by-feature covariance matrix. Without a GPU, inputs with more
    features than samples use a Gram matrix and the rest use scikit-learn.

    Parameters
    ----------
    embeddings_cache : dict[str, list[float]]
        Hash-keyed embedding vectors to fit on.
    variance_threshold : float
        Cumulative explained variance target used to pick the component
        count; also part of the cache key.
    pca_cache : dict[str, tuple[PCAModel | None, int, bool]] | None
        Optional session-scoped fitted-model cache keyed by
        ``f"{cache_key}_{variance_threshold}"``.
    cache_key : str
        Provider identifier combined with *variance_threshold* for the
        cache entry.

    Returns
    -------
    tuple[PCAModel | None, int, bool]
        ``(fitted PCA model, number of components to use, is_gpu)``;
        returns ``(None, 0, False)`` when there are fewer than 10
        embeddings.

    Raises
    ------
    TypeError
        If the scikit-learn PCA class does not expose the expected
        fit/transform surface or was not fitted, or the GPU backend returns
        non-floating arrays.
    """
    # variance_threshold is part of the cache key, not just cache_key: the
    # same embedding set fitted for two different variance targets needs a
    # different component count, so keying on cache_key alone would return
    # a stale n_components for whichever threshold wasn't fitted first.
    if pca_cache is not None:
        full_key = f"{cache_key}_{variance_threshold}"
        if full_key in pca_cache:
            return pca_cache[full_key]

    if len(embeddings_cache) < _MIN_EMBEDDINGS_FOR_PCA:
        return None, 0, False

    cp = _load_gpu_backend()
    is_gpu = cp is not None
    all_embeddings = np.array(list(embeddings_cache.values()), dtype=np.float32)
    n_samples, n_features = _shape(all_embeddings)
    max_components = min(n_samples, n_features)

    raw_model: object
    if cp is not None:
        gpu_model = _CupyPCA(cp, all_embeddings)
        raw_model = gpu_model
        ratio = gpu_model.explained_variance_ratio_
    elif n_samples < n_features:
        gram_model = _GramPCA(all_embeddings)
        raw_model = gram_model
        ratio = gram_model.explained_variance_ratio_
    else:
        raw_model = _load_sklearn_pca_class()(n_components=max_components, random_state=42)
        estimator = _as_pca_estimator(raw_model, name="sklearn PCA")
        _ = estimator.fit(all_embeddings)
        ratio = _to_numpy_float_array(
            _explained_variance_ratio(estimator, name="sklearn PCA"),
            name="explained_variance_ratio_",
        )
    cumulative_variance = np.cumsum(ratio)

    # searchsorted returns the 0-based index of the first component whose
    # *cumulative* explained variance reaches variance_threshold; +1
    # converts that index into a component *count* (index 0 passing the
    # threshold means "1 component is enough").
    n_components = int(np.searchsorted(cumulative_variance, variance_threshold).item()) + 1
    n_components = min(n_components, max_components)

    # Checked against the public protocol from the raw object, not narrowed
    # from _PCAEstimator: the two describe transform() differently (dynamic GPU
    # arrays vs NumPy), so narrowing between them would be an unsafe overlap.
    if not isinstance(raw_model, PCAModel):
        msg = "fitted PCA model does not expose transform()"
        raise TypeError(msg)
    result = (raw_model, n_components, is_gpu)
    if pca_cache is not None:
        pca_cache[f"{cache_key}_{variance_threshold}"] = result
    return result


def transform_embeddings_with_pca(
    functions: list[FunctionInfo],
    pca_model: PCAModel,
    n_components: int,
    *,
    is_gpu: bool = True,
) -> None:
    """Transform function embeddings using a pre-fitted PCA model in-place.

    Functions without an embedding are skipped; the rest get their
    ``embedding`` replaced by the first *n_components* reduced dimensions.

    Parameters
    ----------
    functions : list[FunctionInfo]
        Functions whose ``embedding`` values are transformed in place.
    pca_model : PCAModel
        Pre-fitted PCA model (GPU or CPU).
    n_components : int
        Number of leading components to keep.
    is_gpu : bool
        Whether *pca_model* is a GPU (CuPy) model; a CPU model triggers a
        performance warning, except on macOS, which has no CUDA to install.
    """
    if not is_gpu and platform.system() != "Darwin":
        warnings.warn(
            "\n" + "=" * 60 + "\n"
            + "⚠️  WARNING: Using CPU for PCA transform!\n"
            + "    GPU (CuPy) is strongly recommended for performance.\n"
            + "    CuPy is missing or found no usable CUDA device.\n"
            + '    Install: uv add "pykissembed[gpu]"\n' + "=" * 60,
            stacklevel=2,
        )

    # Collect embeddings and indices
    embeddings_to_transform: list[list[float]] = []
    indices: list[int] = []
    for i, func in enumerate(functions):
        if func.embedding is not None:
            embeddings_to_transform.append(func.embedding)
            indices.append(i)

    if not embeddings_to_transform:
        return

    # Both backends take and return NumPy; the GPU model moves data itself.
    emb_array = np.array(embeddings_to_transform, dtype=np.float32)
    reduced = _to_numpy_float_array(
        pca_model.transform(emb_array)[:, :n_components],
        name="transformed",
    )

    # Assign back
    for idx, emb_idx in enumerate(indices):
        functions[emb_idx].embedding = reduced[idx : idx + 1].ravel().tolist()


@runtime_checkable
class _KMeansModel(Protocol):
    """The single k-means method this module calls."""

    def fit_predict(self, x: object) -> object:
        """Fit the model and return a cluster label per sample.

        Parameters
        ----------
        x : object
            Embedding matrix to fit on and cluster.

        Returns
        -------
        object
            One cluster label per sample.
        """
        ...


def _make_kmeans(
    cls: Callable[..., object],
    *,
    n_clusters: int,
    random_state: int,
    n_init: object,
    max_iter: int,
) -> _KMeansModel:
    """Construct a KMeans instance with validated int ``n_init``.

    Parameters
    ----------
    cls : Callable[..., object]
        Dynamically loaded KMeans class.
    n_clusters : int
        Number of clusters.
    random_state : int
        Seed for reproducibility.
    n_init : object
        Number of initialisations; must be a positive integer.
    max_iter : int
        Maximum iterations per run.

    Returns
    -------
    _KMeansModel
        A configured KMeans instance, checked to expose ``fit_predict``.

    Raises
    ------
    TypeError
        If *n_init* is not a positive integer, or the constructed object
        does not expose ``fit_predict``.
    """
    # sklearn's KMeans also accepts n_init="auto" (its own default since
    # 1.4), but that heuristic's chosen value has changed between sklearn
    # releases — pinning to an explicit positive int here keeps clustering
    # results reproducible across environments/versions.
    if not isinstance(n_init, int) or n_init < 1:
        msg = f"n_init must be a positive int, got {n_init!r}"
        raise TypeError(msg)
    n_init_int = n_init
    model = cls(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=n_init_int,
        max_iter=max_iter,
    )
    # Presence check only: it proves fit_predict exists, not its signature.
    # That is what lets the return type be a protocol the checker can enforce
    # rather than an untyped instance callers may use however they like.
    if not isinstance(model, _KMeansModel):
        msg = "KMeans class did not produce an object with fit_predict()"
        raise TypeError(msg)
    return model


def cluster_functions_kmeans_with_pca(
    functions: list[FunctionInfo],
    pca_model: PCAModel,
    n_components: int,
    n_clusters: int = 2,
) -> tuple[list[list[FunctionInfo]], list[str]]:
    """Cluster functions using k-means on PCA-reduced embeddings.

    Functions without an embedding are excluded. When fewer valid
    functions remain than requested clusters, everything is returned in a
    single ``all_functions`` bucket instead of fitting k-means.

    Parameters
    ----------
    functions : list[FunctionInfo]
        Candidate functions to cluster.
    pca_model : PCAModel
        Pre-fitted PCA model applied before clustering.
    n_components : int
        Number of leading components kept from the transform.
    n_clusters : int, optional
        Number of clusters to form (default 2).

    Returns
    -------
    tuple[list[list[FunctionInfo]], list[str]]
        A tuple of (clustered function lists sorted by start line, cluster
        name strings).
    """
    kmeans_cls = _load_sklearn_kmeans_class()

    embeddings: list[list[float]] = []
    valid_functions: list[FunctionInfo] = []
    for func in functions:
        if func.embedding is not None:
            embeddings.append(func.embedding)
            valid_functions.append(func)

    # KMeans requires at least as many samples as clusters; when there
    # aren't enough embedded functions to fill every cluster, fall back to
    # one bucket containing everything rather than letting sklearn raise.
    if len(valid_functions) < n_clusters:
        return [valid_functions], ["all_functions"]

    emb_matrix = np.array(embeddings, dtype=np.float32)
    emb_reduced = _to_numpy_float_array(
        pca_model.transform(emb_matrix)[:, :n_components],
        name="emb_reduced",
    )

    kmeans = _make_kmeans(
        kmeans_cls,
        n_clusters=n_clusters,
        random_state=42,
        n_init=30,
        max_iter=3000,
    )
    labels_obj = kmeans.fit_predict(emb_reduced)
    labels = np.asarray(labels_obj, dtype=np.int64)

    clusters: list[list[FunctionInfo]] = [[] for _ in range(n_clusters)]
    for func, label in zip(valid_functions, map(int, labels), strict=True):
        clusters[label].append(func)

    for cluster in clusters:
        cluster.sort(key=lambda f: f.start_line)

    cluster_names = [f"cluster_{i}" for i in range(n_clusters)]
    return clusters, cluster_names
