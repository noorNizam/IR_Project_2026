"""Document clustering and topic modeling.

Provides:
- :class:`ClusterEngine` — K-Means clustering on TF-IDF or embedding vectors
- :class:`TopicModelEngine` — LDA / NMF topic modeling (bonus feature)
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import issparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.representation.embedding import EmbeddingRepresentation

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ClusterSummary:
    cluster_id: int
    size: int
    top_terms: List[Tuple[str, float]]
    sample_doc_ids: List[str]


@dataclass
class TopicSummary:
    topic_id: int
    top_terms: List[Tuple[str, float]]


# ---------------------------------------------------------------------------
# ClusterEngine
# ---------------------------------------------------------------------------


class ClusterEngine:
    """K-Means clustering over document representations.

    Parameters
    ----------
    n_clusters : int, default=10
        Number of clusters.
    representation : str, default="tfidf"
        One of ``"tfidf"`` or ``"embedding"``.
    random_state : int, default=42
    max_iter : int, default=300
    batch_size : int, default=1024
        Mini-batch size (only used when ``representation="tfidf"`` with
        large corpora, via :class:`~sklearn.cluster.MiniBatchKMeans`).
    max_features : int, default=10000
        Max TF-IDF features when representation is ``"tfidf"``.
    """

    def __init__(
        self,
        n_clusters: int = 10,
        representation: str = "tfidf",
        random_state: int = 42,
        max_iter: int = 300,
        batch_size: int = 1024,
        max_features: int = 10000,
    ) -> None:
        if n_clusters < 2:
            raise ValueError("n_clusters must be >= 2")
        if representation not in ("tfidf", "embedding"):
            raise ValueError("representation must be 'tfidf' or 'embedding'")
        self.n_clusters = n_clusters
        self.representation = representation
        self.random_state = random_state
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.max_features = max_features
        self._model: Optional[MiniBatchKMeans] = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._is_fitted: bool = False

    # ---- properties ----

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def labels(self) -> np.ndarray:
        self._check_fitted()
        assert self._model is not None
        return self._model.labels_

    @property
    def cluster_centers(self) -> np.ndarray:
        self._check_fitted()
        assert self._model is not None
        return self._model.cluster_centers_

    @property
    def inertia_(self) -> float:
        self._check_fitted()
        assert self._model is not None
        return float(self._model.inertia_)

    @property
    def n_clusters_actual(self) -> int:
        self._check_fitted()
        assert self._model is not None
        return self._model.n_clusters

    # ---- fit / predict ----

    def fit(
        self,
        texts: List[str],
        tfidf_model: Optional[TfidfVectorizer] = None,
        embedding_repr: Optional[EmbeddingRepresentation] = None,
    ) -> ClusterEngine:
        """Fit K-Means on the document corpus.

        Parameters
        ----------
        texts : List[str]
            Raw document texts.
        tfidf_model : TfidfVectorizer, optional
            Pre-fitted TF-IDF vectorizer.  If ``None`` and
            *representation* is ``"tfidf"``, one is created and fitted.
        embedding_repr : EmbeddingRepresentation, optional
            Pre-fitted embedding representation.  Required when
            *representation* is ``"embedding"``.

        Returns
        -------
        ClusterEngine
            The fitted instance.
        """
        if not texts:
            raise ValueError("Empty corpus: cannot fit ClusterEngine.")

        if self.representation == "tfidf":
            if tfidf_model is not None:
                self._tfidf = tfidf_model
                vectors = tfidf_model.transform(texts)
            else:
                self._tfidf = TfidfVectorizer(
                    max_features=self.max_features,
                    token_pattern=r"(?u)\b\w\w+\b",
                )
                vectors = self._tfidf.fit_transform(texts)
            # Convert sparse to dense for MiniBatchKMeans if small enough
            if issparse(vectors) and vectors.shape[1] * vectors.shape[0] < 1e8:
                vectors = vectors.toarray()
        elif self.representation == "embedding":
            if embedding_repr is None:
                raise ValueError(
                    "embedding_repr is required when representation='embedding'."
                )
            if embedding_repr.doc_embeddings is None:
                raise ValueError(
                    "embedding_repr has no doc_embeddings. Fit it first."
                )
            vectors = embedding_repr.doc_embeddings

        self._model = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            max_iter=self.max_iter,
            batch_size=self.batch_size,
            n_init="auto",
        )
        self._model.fit(vectors)
        self._is_fitted = True
        logger.info(
            "ClusterEngine fitted: %d clusters on %d docs (repr=%s, inertia=%.4f)",
            self.n_clusters,
            len(texts),
            self.representation,
            self.inertia_,
        )
        return self

    def predict(self, texts: List[str]) -> np.ndarray:
        """Assign each document in *texts* to the nearest cluster.

        Parameters
        ----------
        texts : List[str]
            Documents to assign.

        Returns
        -------
        np.ndarray
            Array of cluster indices, shape ``(len(texts),)``.
        """
        self._check_fitted()
        if self.representation == "tfidf":
            assert self._tfidf is not None
            vec = self._tfidf.transform(texts)
        else:
            raise NotImplementedError(
                "predict() with representation='embedding' is not supported "
                "for out-of-sample texts."
            )
        assert self._model is not None
        return self._model.predict(vec)

    def get_top_terms(
        self, n_terms: int = 10
    ) -> List[List[Tuple[str, float]]]:
        """Return top discriminative terms per cluster.

        Uses cluster center coordinates to rank terms.

        Parameters
        ----------
        n_terms : int, default=10
            Number of top terms per cluster.

        Returns
        -------
        List[List[Tuple[str, float]]]
            For each cluster (outer list), a list of ``(term, weight)``
            tuples sorted by descending weight.
        """
        self._check_fitted()
        if self.representation == "tfidf" and self._tfidf is not None:
            feature_names = self._tfidf.get_feature_names_out()
        else:
            feature_names = np.array(
                [f"dim_{i}" for i in range(self.cluster_centers.shape[1])]
            )

        result: List[List[Tuple[str, float]]] = []
        for center in self.cluster_centers:
            top_indices = np.argsort(center)[::-1][:n_terms]
            cluster_terms = [
                (str(feature_names[idx]), float(center[idx]))
                for idx in top_indices
            ]
            result.append(cluster_terms)
        return result

    def get_cluster_docs(
        self,
        cluster_id: int,
        external_ids: List[str],
    ) -> List[int]:
        """Return the local indices (into the fitted corpus) of documents
        belonging to *cluster_id*.

        Parameters
        ----------
        cluster_id : int
            Cluster index.
        external_ids : List[str]
            External document IDs (parallel to the corpus).  Only used
            for length validation.

        Returns
        -------
        List[int]
            Internal indices of documents in the cluster.
        """
        self._check_fitted()
        mask = self.labels == cluster_id
        return [int(i) for i in np.where(mask)[0]]

    def summary(
        self, external_ids: List[str], n_terms: int = 10, n_samples: int = 3
    ) -> List[ClusterSummary]:
        """Return a summary of all clusters.

        Parameters
        ----------
        external_ids : List[str]
            External document IDs parallel to the fitted corpus.
        n_terms : int, default=10
            Top terms per cluster.
        n_samples : int, default=3
            Number of sample doc IDs per cluster.

        Returns
        -------
        List[ClusterSummary]
        """
        self._check_fitted()
        top_terms_list = self.get_top_terms(n_terms=n_terms)
        summaries: List[ClusterSummary] = []
        for cid in range(self.n_clusters_actual):
            doc_indices = self.get_cluster_docs(cid, external_ids)
            sample_ids = [
                external_ids[i]
                for i in doc_indices[:n_samples]
                if i < len(external_ids)
            ]
            summaries.append(
                ClusterSummary(
                    cluster_id=cid,
                    size=len(doc_indices),
                    top_terms=top_terms_list[cid],
                    sample_doc_ids=sample_ids,
                )
            )
        return summaries

    # ---- serialisation ----

    def save(self, path: str) -> None:
        """Serialize the fitted engine to *path* (pickle).

        Parameters
        ----------
        path : str
            File path for serialisation.
        """
        self._check_fitted()
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        logger.info("ClusterEngine saved to %s", path)

    @classmethod
    def load(cls, path: str) -> ClusterEngine:
        """Load a fitted engine from *path*.

        Parameters
        ----------
        path : str
            Pickle file path.

        Returns
        -------
        ClusterEngine
        """
        with open(path, "rb") as fh:
            obj: ClusterEngine = pickle.load(fh)
        logger.info("ClusterEngine loaded from %s", path)
        return obj

    # ---- internal ----

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValueError(
                "ClusterEngine is not fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"n_clusters={self.n_clusters}, "
            f"representation='{self.representation}', "
            f"fitted={self._is_fitted})"
        )


# ---------------------------------------------------------------------------
# TopicModelEngine
# ---------------------------------------------------------------------------


class TopicModelEngine:
    """Topic modeling using LDA or NMF on TF-IDF features.

    Parameters
    ----------
    n_topics : int, default=10
    method : str, default="lda"
        One of ``"lda"`` or ``"nmf"``.
    random_state : int, default=42
    max_features : int, default=10000
    """

    def __init__(
        self,
        n_topics: int = 10,
        method: str = "lda",
        random_state: int = 42,
        max_features: int = 10000,
    ) -> None:
        if n_topics < 2:
            raise ValueError("n_topics must be >= 2")
        if method not in ("lda", "nmf"):
            raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics = n_topics
        self.method = method
        self.random_state = random_state
        self.max_features = max_features
        self._model: Any = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, texts: List[str]) -> TopicModelEngine:
        """Fit the topic model on *texts*.

        Parameters
        ----------
        texts : List[str]
            Raw document texts.

        Returns
        -------
        TopicModelEngine
        """
        if not texts:
            raise ValueError("Empty corpus: cannot fit TopicModelEngine.")

        self._tfidf = TfidfVectorizer(
            max_features=self.max_features,
            token_pattern=r"(?u)\b\w\w+\b",
        )
        vectors = self._tfidf.fit_transform(texts)

        if self.method == "lda":
            self._model = LatentDirichletAllocation(
                n_components=self.n_topics,
                random_state=self.random_state,
                max_iter=100,
            )
        else:
            self._model = NMF(
                n_components=self.n_topics,
                random_state=self.random_state,
                max_iter=300,
            )

        self._model.fit(vectors)
        self._is_fitted = True
        logger.info(
            "TopicModelEngine fitted: %d topics (method=%s)",
            self.n_topics,
            self.method,
        )
        return self

    def get_topics(self, n_terms: int = 10) -> List[TopicSummary]:
        """Return top terms per topic.

        Parameters
        ----------
        n_terms : int, default=10

        Returns
        -------
        List[TopicSummary]
        """
        self._check_fitted()
        if self._tfidf is None:
            return []
        feature_names = self._tfidf.get_feature_names_out()
        assert self._model is not None
        components = self._model.components_

        result: List[TopicSummary] = []
        for tid in range(components.shape[0]):
            top_indices = np.argsort(components[tid])[::-1][:n_terms]
            top = [
                (str(feature_names[idx]), float(components[tid][idx]))
                for idx in top_indices
            ]
            result.append(TopicSummary(topic_id=tid, top_terms=top))
        return result

    def transform(self, texts: List[str]) -> np.ndarray:
        """Return topic distributions for *texts*.

        Parameters
        ----------
        texts : List[str]
            Documents to transform.

        Returns
        -------
        np.ndarray
            Topic weight matrix, shape ``(len(texts), n_topics)``.
        """
        self._check_fitted()
        assert self._model is not None
        assert self._tfidf is not None
        vec = self._tfidf.transform(texts)
        return self._model.transform(vec)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise ValueError(
                "TopicModelEngine is not fitted yet. Call fit() first."
            )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"n_topics={self.n_topics}, "
            f"method='{self.method}', "
            f"fitted={self._is_fitted})"
        )
