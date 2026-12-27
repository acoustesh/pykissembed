"""Helpers for testing the cosine-similarity matmul.

``compute_similarity_matrix_cpu`` is the reference implementation, using
pykissembed's existing ``compute_similarity_matrix`` (a NumPy matmul on
L2-normalised rows).

Why this targets ``compute_similarity_matrix`` (the NxN matmul) instead
of a hypothetical KNN path: pykissembed's similarity hot loop is
``refactor_index.compute_similarity_matrix`` + ``compute_max_similarities``
+ ``checks._check_against_others``, none of which call
``sklearn.neighbors.NearestNeighbors``. The matmul is the actual
representative kernel for the similarity gate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pykissembed.similarity.refactor_index import compute_similarity_matrix

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from pykissembed.similarity.types import FunctionInfo


def compute_similarity_matrix_cpu(
    functions: list[FunctionInfo],
) -> NDArray[np.float32]:
    """Compute the NxN cosine-similarity matrix using the CPU path.

    Calls the existing ``pykissembed.similarity.refactor_index.compute_similarity_matrix``
    directly. This is the reference implementation that pykissembed's
    ``get_refactor_priority_message`` uses.

    Returns
    -------
    NDArray[np.float32]
        Square similarity matrix with the diagonal zeroed out.
    """
    return compute_similarity_matrix(functions)
