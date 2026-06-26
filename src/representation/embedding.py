"""Dense embedding document representations.

Supports:
- Sentence-Transformers (e.g. ``all-MiniLM-L6-v2``)
- Word2Vec (gensim, CBOW / Skip-gram)
"""

import logging
import warnings
from abc import ABC, abstractmethod
from typing import Any, Callable, List, Optional, Union

import numpy as np

from src.preprocessing import nltk_pipeline
from src.representation.base import BaseRepresentation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal encoder base
# ---------------------------------------------------------------------------


class BaseEncoder(ABC):
    """Abstract base class for embedding encoders."""

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of texts into a dense matrix.

        Parameters
        ----------
        texts : List[str]
            Raw text strings.

        Returns
        -------
        np.ndarray
            Array of shape ``(len(texts), dimension)``.
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        ...


# ---------------------------------------------------------------------------
# Sentence-Transformer encoder
# ---------------------------------------------------------------------------


class SentenceTransformerEncoder(BaseEncoder):
    """Encoder wrapping ``sentence_transformers.SentenceTransformer``.

    Parameters
    ----------
    model_name : str, default="all-MiniLM-L6-v2"
        Name of the Sentence-Transformer model.
    device : str, optional
        Torch device (``"cpu"``, ``"cuda"``, etc.).  If ``None``, the
        default device is used.
    """

    def __init__(
        self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model: Any = None  # lazy-loaded

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self) -> None:
        """Lazy-load the Sentence-Transformer model."""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name, device=self._device
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load SentenceTransformer model "
                f"'{self._model_name}': {exc}. "
                f"Ensure the model is available or use a different encoder."
            ) from exc

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode *texts* using Sentence-Transformers.

        Parameters
        ----------
        texts : List[str]
            Raw text strings.

        Returns
        -------
        np.ndarray
            Embedding matrix of shape ``(len(texts), dimension)``.
        """
        self._load_model()
        embeddings = self._model.encode(texts, show_progress_bar=False)
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings)
        return embeddings

    @property
    def dimension(self) -> int:
        """Return the embedding dimension.

        For ``all-MiniLM-L6-v2`` this is 384.
        """
        self._load_model()
        return self._model.get_sentence_embedding_dimension()  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Word2Vec encoder
# ---------------------------------------------------------------------------


class Word2VecEncoder(BaseEncoder):
    """Encoder wrapping ``gensim.models.Word2Vec``.

    Parameters
    ----------
    vector_size : int, default=100
        Dimensionality of the word vectors.
    window : int, default=5
        Maximum distance between current and predicted word.
    min_count : int, default=2
        Ignores words with total frequency lower than this.
    workers : int, default=4
        Number of worker threads for training.
    sg : int, default=0
        Training algorithm: ``0`` for CBOW, ``1`` for Skip-gram.
    tokenizer : Callable[[str], List[str]], optional
        Tokenisation callable.  Defaults to ``nltk_pipeline().process``.
    **kwargs
        Additional keyword arguments forwarded to
        :class:`gensim.models.Word2Vec`.

    Attributes
    ----------
    _model : Word2Vec, optional
        The trained gensim model.
    """

    def __init__(
        self,
        vector_size: int = 100,
        window: int = 5,
        min_count: int = 2,
        workers: int = 4,
        sg: int = 0,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        **kwargs: Any,
    ) -> None:
        self._vector_size = vector_size
        self._window = window
        self._min_count = min_count
        self._workers = workers
        self._sg = sg
        self._kwargs = kwargs
        if tokenizer is None:
            tokenizer = nltk_pipeline().process
        self._tokenizer = tokenizer
        self._model: Any = None  # gensim Word2Vec

    def fit(self, texts: List[str]) -> "Word2VecEncoder":
        """Train a Word2Vec model on *texts*.

        Parameters
        ----------
        texts : List[str]
            Corpus of raw text documents.

        Returns
        -------
        Word2VecEncoder
            The fitted encoder.
        """
        from gensim.models import Word2Vec

        tokenized = [self._tokenizer(t) for t in texts]
        self._model = Word2Vec(
            sentences=tokenized,
            vector_size=self._vector_size,
            window=self._window,
            min_count=self._min_count,
            workers=self._workers,
            sg=self._sg,
            **self._kwargs,
        )
        return self

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode *texts* by averaging word vectors.

        For each document:
        1. Tokenise using the configured tokenizer.
        2. Look up each token in the Word2Vec vocabulary.
        3. Average the vectors of known tokens.
        4. If no token is known, return a zero vector.

        Parameters
        ----------
        texts : List[str]
            Raw text strings.

        Returns
        -------
        np.ndarray
            Embedding matrix of shape ``(len(texts), dimension)``.
        """
        if self._model is None:
            raise RuntimeError(
                "Word2VecEncoder has not been fitted. Call fit() first."
            )
        dim = self.dimension
        embeddings = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = self._tokenizer(text)
            vectors = []
            for t in tokens:
                if t in self._model.wv:
                    vectors.append(self._model.wv[t])
            if vectors:
                embeddings[i] = np.mean(vectors, axis=0)
        return embeddings

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._model is None:
            return self._vector_size
        return self._model.vector_size


# ---------------------------------------------------------------------------
# EmbeddingRepresentation (main class)
# ---------------------------------------------------------------------------


class EmbeddingRepresentation(BaseRepresentation):
    """Document representation using dense embeddings.

    Supports Sentence-Transformers and Word2Vec encoders.

    Parameters
    ----------
    name : str, default="embedding"
        A human-readable name for this representation.
    encoder : Union[str, BaseEncoder], default="sentence-transformers"
        One of ``"sentence-transformers"`` or ``"word2vec"``, or a
        pre-instantiated ``BaseEncoder`` instance.
    model_name : str, default="all-MiniLM-L6-v2"
        Sentence-Transformer model name (only used when
        ``encoder="sentence-transformers"``).
    tokenizer : Callable[[str], List[str]], optional
        Tokenisation callable (only used when ``encoder="word2vec"``).
        Defaults to ``nltk_pipeline().process``.
    batch_size : int, default=32
        Batch size for Sentence-Transformer encoding.
    device : str, optional
        Torch device for Sentence-Transformer.
    **encoder_kwargs
        Additional keyword arguments for the encoder constructor.

    Attributes
    ----------
    _encoder : BaseEncoder
        The underlying encoder.
    _doc_embeddings : np.ndarray, optional
        Embeddings of the fitted corpus documents, shape
        ``(n_docs, dimension)``.
    _is_fitted : bool
        Whether the model has been fitted.
    """

    def __init__(
        self,
        name: str = "embedding",
        encoder: Union[str, BaseEncoder] = "sentence-transformers",
        model_name: str = "all-MiniLM-L6-v2",
        tokenizer: Optional[Callable[[str], List[str]]] = None,
        batch_size: int = 32,
        device: Optional[str] = None,
        **encoder_kwargs: Any,
    ) -> None:
        super().__init__(name=name)
        self._batch_size = batch_size
        self._doc_embeddings: Optional[np.ndarray] = None

        if isinstance(encoder, BaseEncoder):
            self._encoder = encoder
        elif encoder == "sentence-transformers":
            self._encoder = SentenceTransformerEncoder(
                model_name=model_name, device=device
            )
        elif encoder == "word2vec":
            if tokenizer is None:
                tokenizer = nltk_pipeline().process
            self._encoder = Word2VecEncoder(
                tokenizer=tokenizer, **encoder_kwargs
            )
        else:
            raise ValueError(
                f"Unknown encoder '{encoder}'. "
                f"Expected 'sentence-transformers', 'word2vec', or a "
                f"BaseEncoder instance."
            )

    # ---- properties ----

    @property
    def dimension(self) -> int:
        """Return the embedding dimension from the encoder."""
        return self._encoder.dimension

    @property
    def doc_embeddings(self) -> Optional[np.ndarray]:
        """Return the fitted document embeddings."""
        return self._doc_embeddings

    # ---- fit / transform ----

    def fit(self, docs: List[str]) -> "EmbeddingRepresentation":
        """.Fit the embedding model on a corpus.

        For Word2Vec, this trains the model and then encodes all docs.
        For Sentence-Transformers, this simply encodes all docs.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        EmbeddingRepresentation
            The fitted instance.

        Raises
        ------
        ValueError
            If *docs* is empty.
        """
        if len(docs) == 0:
            raise ValueError("Empty corpus: cannot fit EmbeddingRepresentation.")

        # Train Word2Vec if needed
        if isinstance(self._encoder, Word2VecEncoder):
            self._encoder.fit(docs)

        # Encode all documents
        self._doc_embeddings = self._encoder.encode(docs)
        self._is_fitted = True
        return self

    def transform(self, docs: List[str]) -> np.ndarray:
        """Transform *docs* into embedding vectors.

        Parameters
        ----------
        docs : List[str]
            Documents to transform.

        Returns
        -------
        np.ndarray
            Embedding matrix of shape ``(len(docs), dimension)``.
        """
        self._check_fitted()
        return self._encoder.encode(docs)

    # ---- similarity methods ----

    def get_doc_embedding(self, doc_idx: int) -> np.ndarray:
        """Return the embedding of a single fitted document.

        Parameters
        ----------
        doc_idx : int
            Index into the training corpus.

        Returns
        -------
        np.ndarray
            1D embedding vector.
        """
        self._check_fitted()
        if self._doc_embeddings is None:
            raise ValueError(
                "EmbeddingRepresentation has no doc embeddings. "
                "The corpus may have been empty."
            )
        return self._doc_embeddings[doc_idx]

    def get_similarity(self, query_embedding: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between a query embedding and all
        fitted document embeddings.

        Parameters
        ----------
        query_embedding : np.ndarray
            1D query embedding vector.

        Returns
        -------
        np.ndarray
            Array of cosine similarities, one per corpus document.
        """
        self._check_fitted()
        if self._doc_embeddings is None:
            raise ValueError(
                "EmbeddingRepresentation has no doc embeddings. "
                "The corpus may have been empty."
            )
        # Cosine similarity: dot product of L2-normalised vectors
        query_norm = query_embedding / (
            np.linalg.norm(query_embedding) + 1e-10
        )
        doc_norms = np.linalg.norm(self._doc_embeddings, axis=1, keepdims=True)
        doc_normed = self._doc_embeddings / (doc_norms + 1e-10)
        similarity: np.ndarray = doc_normed @ query_norm
        return similarity

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name='{self.name}', "
            f"fitted={self._is_fitted}, "
            f"encoder={type(self._encoder).__name__})"
        )
