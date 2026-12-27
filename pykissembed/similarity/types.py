"""Type definitions for similarity detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@runtime_checkable
class PCAModel(Protocol):
    """Structural type for a fitted PCA model (CuPy, NumPy or sklearn).

    Runtime-checkable so callers can validate an estimator returned by an
    untyped backend. ``isinstance`` against it proves ``transform`` exists,
    not that its signature matches.
    """

    def transform(self, x: NDArray[np.floating]) -> NDArray[np.floating]:
        """Transform data using the fitted PCA model.

        Parameters
        ----------
        x : NDArray[np.floating]
            Embedding matrix to project.

        Returns
        -------
        NDArray[np.floating]
            The embeddings projected onto the fitted components.
        """
        ...


@dataclass
class FunctionInfo:
    """Information about an extracted function.

    Attributes
    ----------
        name: Function or class name
        file: Source file name (relative path)
        start_line: Starting line number in source
        end_line: Ending line number in source
        loc: Lines of code
        hash: AST-based hash (ignores comments, used for AST embeddings)
        text: Full raw source text
        text_for_embedding: Signature + docstring + comment lines (for text embeddings)
        text_hash: Hash of text_for_embedding (used for text embeddings)
        ast_text: AST unparsed code via ast.unparse() (for AST embeddings)
        docstring: Function/class docstring, "" when absent (Jina nl2code.query text)
        embedding: Current embedding vector (set during similarity checks)
    """

    name: str
    file: str
    start_line: int
    end_line: int
    loc: int
    hash: str  # AST-based hash (ignores comments)
    text: str  # Full raw source
    text_for_embedding: str = ""  # Signature + docstring + comments
    text_hash: str = ""  # Hash of text_for_embedding
    ast_text: str = ""  # ast.unparse() output
    docstring: str = ""  # Docstring text (natural-language intent for Jina nl2code)
    embedding: list[float] | None = field(default=None, repr=False)


type FlaggedEdge = tuple[FunctionInfo, FunctionInfo, float]
