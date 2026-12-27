"""Tests for the cosine-similarity matmul.

These tests check the numerical kernel that pykissembed's similarity checks
depend on (``refactor_index.compute_similarity_matrix``). They do **not**
test the similarity test surface that ``pykissembed`` auto-collects (that
lives in ``pykissembed/checks/code_similarity.py`` and is exercised by
``pytest -m similarity``). GPU-versus-CPU agreement of the PCA projection
that feeds this matrix is covered in ``tests/test_pca.py``.
"""

from __future__ import annotations

import numpy as np

# Sibling helper module; pytest's default import mode prepends the test
# file's directory to ``sys.path``, so the bare name resolves correctly.
# A previous version used ``from tests._similarity_backend import …``,
# which fails because ``pykissembed_cloud/tests/__init__.py`` shadows the root ``tests/``
# namespace package on ``sys.path``. See commit history for context.
from _similarity_backend import compute_similarity_matrix_cpu

from pykissembed.similarity.types import FunctionInfo

# Small enough to keep the tests fast.
_DEFAULT_N_SAMPLES = 40
_DEFAULT_N_FEATURES = 64


def _make_function_infos(
    n_samples: int = _DEFAULT_N_SAMPLES,
    n_features: int = _DEFAULT_N_FEATURES,
    *,
    seed: int = 0,
) -> list[FunctionInfo]:
    """Build deterministic L2-normalised random ``FunctionInfo`` fixtures.

    The ``embedding`` attribute is the only field exercised by
    ``compute_similarity_matrix``. Other fields are filled with stable
    sentinels so the dataclass doesn't reject the input.

    Returns
    -------
    list[FunctionInfo]
        *n_samples* fixtures, each with an L2-normalised random
        ``embedding`` of *n_features* dimensions (seeded by *seed*) and
        stable sentinel ``name``/``file``/``loc``/``hash``/``text`` fields.
    """
    rng = np.random.default_rng(seed=seed)
    raw = rng.standard_normal(size=(n_samples, n_features))
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    normalised = (raw / norms).astype(np.float32)
    # The shape does not change; reshape tells the type checker that it is 2-D.
    rows = normalised.reshape(n_samples, n_features).tolist()

    # The hash/loc/text fields are unused by compute_similarity_matrix
    # but the dataclass requires them; supply stable sentinels.
    return [
        FunctionInfo(
            name=f"fixture_fn_{i}",
            file=f"fixture_{i}.py",
            start_line=1,
            end_line=2,
            loc=2,
            hash=f"hash_{i}",
            text=f"def fixture_fn_{i}(): pass",
            text_for_embedding=f"def fixture_fn_{i}(): pass",
            text_hash=f"text_hash_{i}",
            ast_text=f"def fixture_fn_{i}(): pass",
            embedding=rows[i],
        )
        for i in range(n_samples)
    ]


def test_cpu_similarity_matrix_has_zero_diagonal() -> None:
    """The diagonal of the cosine-similarity matrix is zeroed (self-similarity masked)."""
    funcs = _make_function_infos()
    matrix = compute_similarity_matrix_cpu(funcs)
    assert matrix.shape == (_DEFAULT_N_SAMPLES, _DEFAULT_N_SAMPLES)
    np.testing.assert_array_equal(np.diag(matrix), 0.0)


def test_cpu_similarity_matrix_is_symmetric() -> None:
    """Cosine similarity is symmetric, so the matrix should be too."""
    funcs = _make_function_infos()
    matrix = compute_similarity_matrix_cpu(funcs)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-6)


def test_cpu_similarity_matrix_entries_in_unit_interval() -> None:
    """Cosine similarity on L2-normalised rows is in [-1, 1]."""
    funcs = _make_function_infos()
    matrix = compute_similarity_matrix_cpu(funcs)
    off_diag = matrix[~np.eye(len(matrix), dtype=bool)]
    assert float(off_diag.min()) >= -1.0 - 1e-5
    assert float(off_diag.max()) <= 1.0 + 1e-5
