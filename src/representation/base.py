"""Abstract base class for all document representation models."""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


class BaseRepresentation(ABC):
    """Abstract base class for document representation models.

    Subclasses must implement :meth:`fit` and :meth:`transform`.

    Parameters
    ----------
    name : str, default="base"
        A human-readable name for this representation model.

    Attributes
    ----------
    _is_fitted : bool
        Whether the model has been fitted on a corpus.
    """

    def __init__(self, name: str = "base") -> None:
        self.name = name
        self._is_fitted: bool = False

    @abstractmethod
    def fit(self, docs: List[str]) -> "BaseRepresentation":
        """Fit the representation model on a corpus of documents.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        BaseRepresentation
            The fitted instance (self).
        """
        ...

    @abstractmethod
    def transform(self, docs: List[str]) -> np.ndarray:
        """Transform documents into their vector representations.

        Parameters
        ----------
        docs : List[str]
            Documents to transform.

        Returns
        -------
        np.ndarray
            A 2D array of shape ``(len(docs), feature_dim)``.
        """
        ...

    @property
    def is_fitted(self) -> bool:
        """Return whether the model has been fitted."""
        return self._is_fitted

    def _check_fitted(self) -> None:
        """Raise ``ValueError`` if the model is not yet fitted."""
        if not self._is_fitted:
            raise ValueError(
                f"{type(self).__name__} is not fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name='{self.name}', fitted={self._is_fitted})"
        )
