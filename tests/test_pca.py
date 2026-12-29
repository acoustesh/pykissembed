"""PCA backend selection and numerical regressions for GPU inputs."""

from __future__ import annotations

import platform
import warnings
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import pytest

from pykissembed.similarity import pca
from pykissembed.similarity.pca import _to_numpy_from_cupy
from pykissembed.similarity.types import FunctionInfo

if TYPE_CHECKING:
    import numpy.typing as npt

type _Matrix = np.ndarray[tuple[int, int], np.dtype[np.float32]]


class _FittedPCA(Protocol):
    """The parts of a fitted scikit-learn PCA that serve as the reference."""

    explained_variance_ratio_: npt.NDArray[np.floating]

    def transform(self, x: _Matrix, /) -> npt.NDArray[np.floating]: ...


@runtime_checkable
class _SklearnPCA(Protocol):
    """The constructor and fit method of scikit-learn's PCA that these tests call."""

    def __init__(self, *, n_components: int, svd_solver: str) -> None: ...

    def fit(self, x: _Matrix, /) -> _FittedPCA: ...


def _load_sklearn_pca() -> type[_SklearnPCA]:
    """Import scikit-learn's PCA at run time, as the package has no type stubs.

    Returns
    -------
    type[_SklearnPCA]
        The ``sklearn.decomposition.PCA`` class.
    """
    value: object = getattr(import_module("sklearn.decomposition"), "PCA", None)
    assert isinstance(value, type)
    assert issubclass(value, _SklearnPCA)
    return value


PCA = _load_sklearn_pca()


class _GPUArray(np.ndarray):
    """NumPy array with CuPy's host-transfer interface for CPU-only tests."""

    def get(self) -> np.ndarray:
        """Return the underlying NumPy array.

        Returns
        -------
        np.ndarray
            Host array without the GPU test-double subclass.
        """
        return np.asarray(self)


def _device(value: npt.ArrayLike, dtype: npt.DTypeLike | None = None) -> _GPUArray:
    return np.asarray(value, dtype=dtype).view(_GPUArray)


@pytest.fixture
def gpu_backend(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """Run the CuPy path on NumPy and record every SVD input shape.

    Returns
    -------
    list[tuple[int, ...]]
        Shapes of the matrices passed to ``linalg.svd``.
    """
    shapes: list[tuple[int, ...]] = []

    def svd(a: np.ndarray, *, full_matrices: bool):
        # Like CuPy, accept device arrays only.
        assert isinstance(a, _GPUArray), type(a)
        assert full_matrices is False
        shapes.append(a.shape)
        return tuple(_device(part) for part in np.linalg.svd(a, full_matrices=False))

    cp = SimpleNamespace(asarray=_device, float32=np.float32, linalg=SimpleNamespace(svd=svd))
    monkeypatch.setattr(pca, "_load_gpu_backend", lambda: cp)
    return shapes


def _cache(values: _Matrix) -> dict[str, list[float]]:
    """Key each row of *values* like a provider's embedding cache.

    Returns
    -------
    dict[str, list[float]]
        Row vectors keyed by row number.
    """
    return {str(i): row for i, row in enumerate(values.tolist())}


def _functions(rows: _Matrix) -> list[FunctionInfo]:
    return [
        FunctionInfo(
            name=str(i),
            file="sample.py",
            start_line=1,
            end_line=2,
            loc=2,
            hash=str(i),
            text="",
            embedding=row,
        )
        for i, row in enumerate(rows.tolist())
    ]


def test_device_array_converts_to_host_array() -> None:
    """A CuPy-like array is copied to a plain NumPy array through ``.get()``."""
    device = _device([[1.5, 2.5]], dtype=np.float32)
    host = _to_numpy_from_cupy(device, name="matrix")
    assert type(host) is np.ndarray
    np.testing.assert_array_equal(host, np.array([[1.5, 2.5]], dtype=np.float32))


class _UncallableGet(np.ndarray):
    """NumPy array whose ``get`` attribute is data, not a method."""

    get: int = 1


@pytest.mark.parametrize(
    "value", [np.ones((1, 2), dtype=np.float32), np.ones((1, 2)).view(_UncallableGet), None]
)
def test_value_without_host_transfer_is_rejected(value: object) -> None:
    """A value that is not a CuPy-like array raises a TypeError naming it."""
    with pytest.raises(TypeError, match=r"^matrix must be a CuPy-like array with a callable \.get\(\) method$"):
        _ = _to_numpy_from_cupy(value, name="matrix")


@pytest.mark.parametrize("shape", [(20, 96), (96, 20), (20, 20)])
def test_gpu_variance_matches_sklearn(
    gpu_backend: list[tuple[int, ...]], shape: tuple[int, int]
) -> None:
    """One reduced SVD of the data reproduces sklearn's variance and component count."""
    values = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    values += np.arange(shape[1], dtype=np.float32)
    cache = _cache(values)
    model, count, is_gpu = pca.fit_pca(cache, 0.8)
    reference = PCA(n_components=min(shape), svd_solver="full").fit(values)
    expected_count = int(np.searchsorted(np.cumsum(reference.explained_variance_ratio_), 0.8)) + 1

    assert model is not None
    assert is_gpu is True
    assert count == expected_count
    assert gpu_backend == [shape]
    ratio = np.asarray(getattr(model, "explained_variance_ratio_", None))
    np.testing.assert_allclose(ratio, reference.explained_variance_ratio_, atol=1e-6)


@pytest.mark.parametrize("rank", [3, 20])
def test_wide_gpu_projection_and_cache_match_sklearn(
    gpu_backend: list[tuple[int, ...]], rank: int
) -> None:
    """Cached PCA preserves centered geometry for training and unseen embeddings."""
    rng = np.random.default_rng(42)
    values = (rng.normal(size=(20, rank)) @ rng.normal(size=(rank, 96))).astype(np.float32)
    values += 5
    cache = _cache(values)
    fitted_cache: dict[str, pca.PCACacheEntry] = {}
    result = pca.fit_pca(cache, 0.9, pca_cache=fitted_cache, cache_key="combined")
    assert pca.fit_pca(cache, 0.9, pca_cache=fitted_cache, cache_key="combined") is result
    model, count, is_gpu = result
    assert model is not None
    assert gpu_backend == [(20, 96)]

    unseen = rng.normal(size=(4, 96)).astype(np.float32) + 5
    probes = np.concatenate((values[:4], unseen))
    functions = _functions(probes)
    functions[0].embedding = None
    pca.transform_embeddings_with_pca(functions, model, count, is_gpu=is_gpu)
    assert functions[0].embedding is None
    actual = np.array([function.embedding for function in functions[1:]])
    reference = PCA(n_components=20, svd_solver="full").fit(values)
    expected = reference.transform(probes[1:])[:, :count]
    # Singular vectors may differ in sign; inner products test the complete
    # projected geometry that downstream cosine similarity consumes.
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, rtol=2e-5, atol=1e-3)

    _ = pca.fit_pca(cache, 0.5, pca_cache=fitted_cache, cache_key="combined")
    assert gpu_backend == [(20, 96), (20, 96)]


def test_wide_constant_embeddings_remain_finite(gpu_backend: list[tuple[int, ...]]) -> None:
    """Zero-variance inputs retain finite zero projections despite undefined variance."""
    values = np.ones((10, 32), dtype=np.float32)
    with pytest.warns(RuntimeWarning, match="invalid value"):
        model, count, is_gpu = pca.fit_pca(_cache(values), 1.0)
    assert model is not None
    assert is_gpu is True
    assert 1 <= count <= len(values)
    function = _functions(values[:1])[0]
    pca.transform_embeddings_with_pca([function], model, count, is_gpu=is_gpu)
    assert function.embedding == [0.0] * count
    assert gpu_backend == [(10, 32)]


@pytest.mark.parametrize(
    ("shape", "uses_sklearn"), [((20, 96), False), ((96, 20), True), ((20, 20), True)]
)
@pytest.mark.parametrize("error", [ImportError, RuntimeError])
def test_cpu_fallback_when_cupy_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
    shape: tuple[int, int],
    *,
    uses_sklearn: bool,
) -> None:
    """No CuPy, device, driver or CUDA library selects a CPU model by shape."""

    def fail() -> None:
        raise error

    monkeypatch.setattr(pca, "_load_cupy_module", fail)
    values = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    model, count, is_gpu = pca.fit_pca(_cache(values), 0.9)
    assert model is not None
    assert isinstance(model, PCA) is uses_sklearn
    assert is_gpu is False
    assert 1 <= count <= min(shape)


@pytest.mark.parametrize("rank", [3, 20])
def test_wide_cpu_pca_matches_sklearn(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    """The Gram-matrix fit reproduces sklearn's variance, count and geometry."""
    monkeypatch.setattr(pca, "_load_gpu_backend", lambda: None)
    rng = np.random.default_rng(42)
    values = (rng.normal(size=(20, rank)) @ rng.normal(size=(rank, 96))).astype(np.float32)
    values += 5
    model, count, _ = pca.fit_pca(_cache(values), 0.9)
    assert model is not None
    assert not isinstance(model, PCA)
    reference = PCA(n_components=20, svd_solver="full").fit(values)
    ratio = np.asarray(getattr(model, "explained_variance_ratio_", None))
    np.testing.assert_allclose(ratio, reference.explained_variance_ratio_, atol=1e-6)
    assert count == int(np.searchsorted(np.cumsum(reference.explained_variance_ratio_), 0.9)) + 1

    unseen = rng.normal(size=(4, 96)).astype(np.float32) + 5
    probes = np.concatenate((values, unseen))
    actual = model.transform(probes)
    assert actual.dtype == np.float32
    # Directions without variance project to zero rather than to amplified noise.
    assert not actual[:, min(rank, len(values) - 1) :].any()
    expected = reference.transform(probes)[:, :count]
    # Component signs are arbitrary; inner products are what cosine scores use.
    np.testing.assert_allclose(
        actual[:, :count] @ actual[:, :count].T, expected @ expected.T, rtol=2e-5, atol=1e-3
    )


def test_wide_constant_embeddings_remain_finite_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-variance inputs project to finite zeros without a GPU too."""
    monkeypatch.setattr(pca, "_load_gpu_backend", lambda: None)
    values = np.ones((10, 32), dtype=np.float32)
    with pytest.warns(RuntimeWarning, match="invalid value"):
        model, count, _ = pca.fit_pca(_cache(values), 1.0)
    assert model is not None
    assert not isinstance(model, PCA)
    assert 1 <= count <= len(values)
    np.testing.assert_array_equal(model.transform(values), 0.0)


@pytest.mark.parametrize(
    ("system", "is_gpu", "warns"),
    [("Linux", False, True), ("Darwin", False, False), ("Linux", True, False)],
)
def test_cpu_warning_only_where_cuda_is_installable(
    monkeypatch: pytest.MonkeyPatch, system: str, *, is_gpu: bool, warns: bool
) -> None:
    """The install-CuPy advice stays off macOS, where CuPy cannot run."""
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(pca, "_load_gpu_backend", lambda: None)
    values = np.random.default_rng(42).normal(size=(20, 96)).astype(np.float32)
    model, count, _ = pca.fit_pca(_cache(values), 0.9)
    assert model is not None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pca.transform_embeddings_with_pca(_functions(values), model, count, is_gpu=is_gpu)
    assert any("Using CPU for PCA" in str(item.message) for item in caught) is warns


def _require_gpu() -> None:
    if find_spec("cupy") is None:
        pytest.skip("CuPy is unavailable")
    cuda: object = getattr(import_module("cupy"), "cuda", None)
    count_devices: object = getattr(getattr(cuda, "runtime", None), "getDeviceCount", None)
    assert callable(count_devices)
    if count_devices() == 0:
        pytest.skip("CUDA device is unavailable")


def test_real_gpu_wide_pca_avoids_feature_squared_storage() -> None:
    """Fit a matrix whose fp32 feature covariance alone would exceed 12 GiB."""
    _require_gpu()
    values = np.random.default_rng(42).normal(size=(32, 65536)).astype(np.float32)
    cache = _cache(values)
    model, count, is_gpu = pca.fit_pca(cache, 0.9)
    assert model is not None
    assert is_gpu is True
    actual = model.transform(values)[:, :count]
    reference = PCA(n_components=32, svd_solver="full").fit(values)
    expected = reference.transform(values)[:, :count]
    expected_count = int(np.searchsorted(np.cumsum(reference.explained_variance_ratio_), 0.9)) + 1
    assert count == expected_count
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, rtol=5e-3, atol=25)


@pytest.mark.parametrize("shape", [(40, 100), (100, 40)])
def test_real_gpu_pca_transforms_functions(shape: tuple[int, int]) -> None:
    """Real CuPy PCA reduces function embeddings for wide and tall inputs alike."""
    _require_gpu()
    values = np.random.default_rng(42).normal(size=shape).astype(np.float32)
    model, count, is_gpu = pca.fit_pca(_cache(values), 0.9)
    assert model is not None
    assert is_gpu is True
    functions = _functions(values[:5])
    pca.transform_embeddings_with_pca(functions, model, count, is_gpu=is_gpu)
    actual = np.array([function.embedding for function in functions])
    expected = (
        PCA(n_components=min(shape), svd_solver="full").fit(values).transform(values[:5])[:, :count]
    )
    np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, rtol=1e-3, atol=1e-2)
