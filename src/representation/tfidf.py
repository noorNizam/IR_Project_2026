"""TF-IDF document representation based on scikit-learn."""

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import nltk_pipeline
from .base import BaseRepresentation


class TfidfRepresentation(BaseRepresentation):
    """TF-IDF document representation wrapping
    :class:`sklearn.feature_extraction.text.TfidfVectorizer`.

    Parameters
    ----------
    name : str, default="tfidf"
        A human-readable name for this representation.
    tokenizer : Callable[[str], List[str]], optional
        A callable that takes a raw text string and returns a list of
        tokens.  When provided, ``token_pattern`` is set to ``None``
        internally.  Defaults to ``nltk_pipeline().as_sklearn_tokenizer()``.
    max_features : int, optional
        Maximum number of vocabulary terms.
    ngram_range : Tuple[int, int], default=(1, 1)
        Range of n-grams to use.
    norm : str, default="l2"
        Norm used for normalising vectors (``"l1"``, ``"l2"``, or
        ``None``).
    use_idf : bool, default=True
        Enable inverse-document-frequency weighting.
    sublinear_tf : bool, default=False
        Apply sublinear term-frequency scaling (``1 + log(tf)``).
    **vectorizer_kwargs
        Additional keyword arguments forwarded to
        :class:`~sklearn.feature_extraction.text.TfidfVectorizer`.

    Attributes
    ----------
    _vectorizer : TfidfVectorizer
        The fitted scikit-learn vectorizer.
    _feature_names : np.ndarray
        Array of feature names from the fitted vocabulary.
    """

    def __init__(
        self,
        name: str = "tfidf",
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        max_features: Optional[int] = None,
        ngram_range: Tuple[int, int] = (1, 1),
        norm: str = "l2",
        use_idf: bool = True,
        sublinear_tf: bool = False,
        **vectorizer_kwargs: Any,
    ) -> None:
        super().__init__(name=name)
        if tokenizer is None:
            tokenizer = nltk_pipeline().as_sklearn_tokenizer()
        self._tokenizer = tokenizer
        self._max_features = max_features
        self._ngram_range = ngram_range
        self._norm = norm
        self._use_idf = use_idf
        self._sublinear_tf = sublinear_tf
        self._vectorizer_kwargs = vectorizer_kwargs
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._feature_names: Optional[np.ndarray] = None

    def _build_vectorizer(self) -> TfidfVectorizer:
        """Construct (but do not fit) a :class:`TfidfVectorizer`.

        Returns
        -------
        TfidfVectorizer
        """
        kwargs: Dict[str, Any] = dict(
            max_features=self._max_features,
            ngram_range=self._ngram_range,
            norm=self._norm,
            use_idf=self._use_idf,
            sublinear_tf=self._sublinear_tf,
            tokenizer=self._tokenizer,
        )
        # When a custom tokenizer is supplied, sklearn requires
        # token_pattern=None to avoid a conflict.
        kwargs["token_pattern"] = None
        kwargs.update(self._vectorizer_kwargs)
        return TfidfVectorizer(**kwargs)

    def fit(self, docs: List[str]) -> "TfidfRepresentation":
        """Fit the TF-IDF vectorizer on *docs*.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        TfidfRepresentation
            The fitted instance.

        Raises
        ------
        ValueError
            If *docs* is empty.
        """
        if len(docs) == 0:
            raise ValueError("Empty corpus: cannot fit TfidfRepresentation.")
        self._vectorizer = self._build_vectorizer()
        self._vectorizer.fit(docs)
        self._feature_names = np.array(self._vectorizer.get_feature_names_out())
        self._is_fitted = True
        return self

    def transform(self, docs: List[str], sparse_output: bool = False) -> np.ndarray:
        """Transform *docs* into TF-IDF feature vectors.

        Parameters
        ----------
        docs : List[str]
            Documents to transform.
        sparse_output : bool, default=False
            If ``True``, return a scipy sparse CSR matrix instead of a
            dense :class:`numpy.ndarray`.  Use this when transforming
            large corpora to avoid out-of-memory errors.

        Returns
        -------
        np.ndarray or scipy.sparse.csr_matrix
            When ``sparse_output=False`` (default): a dense array of
            shape ``(len(docs), vocabulary_size)``.
            When ``sparse_output=True``: a sparse CSR matrix of the same
            shape.
        """
        self._check_fitted()
        assert self._vectorizer is not None  # guaranteed by _check_fitted
        matrix = self._vectorizer.transform(docs)
        if sparse_output:
            return matrix
        return matrix.toarray()

    def fit_transform(self, docs: List[str], sparse_output: bool = False) -> np.ndarray:
        """Fit the model and transform *docs* in a single call.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.
        sparse_output : bool, default=False
            If ``True``, return a scipy sparse CSR matrix instead of a
            dense :class:`numpy.ndarray`.

        Returns
        -------
        np.ndarray or scipy.sparse.csr_matrix
            A dense array (or sparse matrix when ``sparse_output=True``)
            of shape ``(len(docs), vocabulary_size)``.
        """
        self.fit(docs)
        return self.transform(docs, sparse_output=sparse_output)

    def get_feature_names_out(self) -> np.ndarray:
        """Return the vocabulary feature names.

        Returns
        -------
        np.ndarray
            Sorted array of terms in the vocabulary.
        """
        self._check_fitted()
        assert self._feature_names is not None
        return self._feature_names

    @property
    def vocabulary_size(self) -> int:
        """Return the size of the fitted vocabulary.

        Returns
        -------
        int
        """
        self._check_fitted()
        assert self._feature_names is not None
        return len(self._feature_names)
