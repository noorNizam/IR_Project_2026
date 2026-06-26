"""Singleton state holder for the Retrieval Service.

Provides a lazily-loaded, module-level singleton that holds the
InvertedIndex, QueryProcessor, cached corpus text, and pre-fitted
representation models (BM25, Embedding) for the hybrid search endpoint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.dataloader import ArgsMeDataset
from src.indexing.inverted_index import InvertedIndex
from src.indexing.serialization import load_index
from src.preprocessing.factory import nltk_pipeline
from src.query.processor import QueryProcessor
from src.query_matching.clustering import ClusterEngine, TopicModelEngine
from src.representation.bm25 import BM25Representation
from src.representation.embedding import EmbeddingRepresentation

from . import config

logger = logging.getLogger(__name__)


@dataclass
class RetrievalServiceState:
    """Holds the loaded index and query processor for the service.

    Attributes
    ----------
    index : InvertedIndex or None
        The loaded inverted index.
    query_processor : QueryProcessor or None
        The query processor tied to the index.
    is_loaded : bool
        Whether loading has completed.
    load_errors : List[str]
        Errors encountered during loading.
    corpus_texts : List[str] or None
        Raw text for every document in the corpus, loaded once at
        startup from the dataset JSONL file.  Cached here so that
        hybrid search does not re-read the entire dataset on every
        request.
    bm25_rep : BM25Representation or None
        BM25 representation pre-fitted on the full corpus.
    embedding_rep : EmbeddingRepresentation or None
        Embedding representation backed by the pre-computed
        ``doc_embeddings.npy`` file.  ``None`` if the file is not
        found.
    cluster_engine : ClusterEngine or None
        Lazy-loaded or pre-fitted clustering engine.
    topic_engine : TopicModelEngine or None
        Lazy-loaded or pre-fitted topic model.
    """

    index: Optional[InvertedIndex] = None
    query_processor: Optional[QueryProcessor] = None
    is_loaded: bool = False
    load_errors: List[str] = field(default_factory=list)
    corpus_texts: Optional[List[str]] = None
    bm25_rep: Optional[BM25Representation] = None
    embedding_rep: Optional[EmbeddingRepresentation] = None
    bert_embedding_rep: Optional[EmbeddingRepresentation] = None
    cluster_engine: Optional[ClusterEngine] = None
    topic_engine: Optional[TopicModelEngine] = None

    def _load_corpus_texts(self) -> List[str]:
        """Read all document texts from the dataset JSONL file.

        Returns
        -------
        List[str]
            The ``build_index_text`` output for every document in the
            order they appear in the JSONL file (which matches the
            internal doc ID assignment).
        """
        data_dir = Path(config.INDEX_PATH).resolve().parent.parent.parent / "argsme_touche2022"
        if not data_dir.is_dir():
            logger.warning(
                "Dataset directory %s not found — cannot pre-fit models. "
                "Hybrid search will fall back to lazy loading.",
                data_dir,
            )
            return []
        dataset = ArgsMeDataset(data_dir)
        texts: List[str] = []
        for doc in dataset.iter_docs():
            texts.append(dataset.build_index_text(doc))
        logger.info("Loaded %d corpus texts for hybrid search.", len(texts))
        return texts

    def _prefit_bm25(self, texts: List[str]) -> Optional[BM25Representation]:
        """Pre-fit a BM25 representation on the corpus.

        Parameters
        ----------
        texts : List[str]
            The corpus texts.

        Returns
        -------
        BM25Representation or None
        """
        if not texts:
            return None
        pipeline = nltk_pipeline()
        bm25 = BM25Representation(tokenizer=pipeline.process)
        bm25.fit(texts)
        logger.info("Pre-fitted BM25 on %d documents.", len(texts))
        return bm25

    def _load_embedding(self) -> Optional[EmbeddingRepresentation]:
        """Load the pre-computed doc embeddings and Word2Vec model from
        disk, producing a ready-to-use EmbeddingRepresentation whose
        encoder can encode queries on the fly.

        Returns
        -------
        EmbeddingRepresentation or None
            A pre-fitted instance.  ``None`` if ``doc_embeddings.npy``
            does not exist.
        """
        emb_path = Path(config.DOC_EMBEDDINGS_PATH)
        if not emb_path.is_file():
            logger.warning(
                "Doc embeddings not found at %s — embedding model "
                "will not be available for hybrid search.",
                emb_path,
            )
            return None

        from gensim.models import Word2Vec as GensimWord2Vec
        from src.representation.embedding import Word2VecEncoder

        model_dir = emb_path.parent
        w2v_path = model_dir / "word2vec.model"

        # Load the Word2Vec model so the encoder can tokenise queries
        if w2v_path.is_file():
            w2v_model = GensimWord2Vec.load(str(w2v_path))
            encoder = Word2VecEncoder()
            encoder._model = w2v_model
            logger.info("Loaded Word2Vec model from %s", w2v_path)
        else:
            logger.warning(
                "Word2Vec model not found at %s — the encoder will not "
                "be able to embed queries.",
                w2v_path,
            )
            encoder = Word2VecEncoder()

        doc_embs: np.ndarray = np.load(str(emb_path))
        embedding = EmbeddingRepresentation(encoder=encoder)
        embedding._doc_embeddings = doc_embs
        embedding._is_fitted = True
        logger.info("Loaded doc embeddings: %s", doc_embs.shape)
        return embedding

    def _load_bert_embedding(self) -> Optional[EmbeddingRepresentation]:
        """Load an optional second (Sentence-Transformers / BERT) embedding.

        Enables a *second embedding type* in the parallel hybrid
        (R2 Note 4). Returns ``None`` if the pre-computed
        ``bert_doc_embeddings.npy`` file is absent, so the feature
        degrades gracefully without it. Generate the file with
        ``scripts/encode_bert_embeddings.py``.

        Returns
        -------
        EmbeddingRepresentation or None
        """
        emb_path = Path(config.BERT_DOC_EMBEDDINGS_PATH)
        if not emb_path.is_file():
            logger.info(
                "BERT doc embeddings not found at %s — second embedding "
                "model disabled (run scripts/encode_bert_embeddings.py to "
                "enable).",
                emb_path,
            )
            return None

        doc_embs: np.ndarray = np.load(str(emb_path))
        embedding = EmbeddingRepresentation(
            name="embedding_bert",
            encoder="sentence-transformers",
            model_name=config.BERT_MODEL_NAME,
        )
        embedding._doc_embeddings = doc_embs
        embedding._is_fitted = True
        logger.info("Loaded BERT doc embeddings: %s", doc_embs.shape)
        return embedding

    def load_all(self) -> None:
        """Load everything the service needs.

        Steps:
        1. Load the InvertedIndex from ``config.INDEX_PATH``.
        2. Create a Preprocessing pipeline.
        3. Create a QueryProcessor with the index and pipeline.
        4. Read the corpus text once (for hybrid search).
        5. Pre-fit BM25 on the corpus text.
        6. Load pre-computed doc embeddings.

        Raises
        ------
        FileNotFoundError
            If the index file does not exist.
        """
        try:
            logger.info("Loading index from %s ...", config.INDEX_PATH)
            self.index = load_index(config.INDEX_PATH)

            # Verify the query-time pipeline matches the one that built the
            # index (R4 query-document compatibility). The query path below
            # uses ``nltk_pipeline``; warn if the index was built differently.
            expected_pipeline = "nltk_pipeline"
            index_pipeline = getattr(self.index, "_pipeline_name", None)
            if index_pipeline is not None and index_pipeline != expected_pipeline:
                logger.warning(
                    "Pipeline mismatch: index built with '%s' but queries use "
                    "'%s'. Query terms may not match indexed terms.",
                    index_pipeline,
                    expected_pipeline,
                )

            pipeline = nltk_pipeline()
            self.query_processor = QueryProcessor(self.index, pipeline)
            logger.info(
                "Index loaded: %d docs, %d terms, avgdl=%.2f",
                self.index.doc_count,
                len(self.index.vocabulary),
                self.index.avgdl,
            )

            # Load corpus text and pre-fit models for hybrid search
            texts = self._load_corpus_texts()
            self.corpus_texts = texts
            self.bm25_rep = self._prefit_bm25(texts)
            self.embedding_rep = self._load_embedding()
            self.bert_embedding_rep = self._load_bert_embedding()

            self.is_loaded = True
        except Exception as exc:
            self.load_errors.append(str(exc))
            logger.error("Failed to load index: %s", exc)
            raise


_state: Optional[RetrievalServiceState] = None


def get_state() -> RetrievalServiceState:
    """Return the module-level singleton state.

    Creates the state on first call.

    Returns
    -------
    RetrievalServiceState
    """
    global _state
    if _state is None:
        _state = RetrievalServiceState()
    return _state
