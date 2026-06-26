"""Singleton state holder for the Indexing Service.

Tracks build status and provides the build-index machinery.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.dataloader import ArgsMeDataset
from src.indexing import InvertedIndex, VariableByteCodec, save_index
from src.preprocessing import nltk_pipeline, minimal_pipeline

from . import config

logger = logging.getLogger(__name__)


@dataclass
class IndexingServiceState:
    """Holds the build state for the Indexing Service.

    Attributes
    ----------
    is_built : bool
        Whether an index has been successfully built.
    is_building : bool
        Whether a build is currently in progress.
    stats : Dict or None
        Statistics from the last build.
    errors : List[str]
        Errors encountered during builds.
    """

    is_built: bool = False
    is_building: bool = False
    stats: Optional[Dict[str, Any]] = None
    errors: List[str] = field(default_factory=list)

    def check_existing_index(self) -> bool:
        """Check if an index already exists on disk.

        Returns
        -------
        bool
            True if the index file exists.
        """
        index_path = Path(config.INDEX_OUTPUT_PATH)
        if index_path.is_file():
            size_mb = index_path.stat().st_size / (1024 * 1024)
            logger.info(
                "Existing index found at %s (%.1f MB)",
                config.INDEX_OUTPUT_PATH,
                size_mb,
            )
            self.is_built = True
            self.stats = {"file_size_mb": round(size_mb, 2)}
            return True
        return False

    def build_index(
        self,
        pipeline_name: str = "nltk",
        train_embeddings: bool = False,
        sample_size: int = 0,
    ) -> Dict[str, Any]:
        """Build the inverted index from the dataset.

        Parameters
        ----------
        pipeline_name : str, default="nltk"
            ``"nltk"`` or ``"minimal"``.
        train_embeddings : bool, default=False
            Whether to also train Word2Vec embeddings.
        sample_size : int, default=0
            If > 0, only index this many documents.

        Returns
        -------
        Dict[str, Any]
            Statistics about the build.

        Raises
        ------
        RuntimeError
            If a build is already in progress.
        """
        if self.is_building:
            raise RuntimeError("Index build is already in progress.")

        self.is_building = True
        self.errors.clear()

        try:
            data_dir = Path(config.DATASET_DIR).resolve()
            if not data_dir.is_dir():
                data_dir = (
                    Path(__file__).resolve().parent.parent.parent.parent
                    / config.DATASET_DIR
                )

            logger.info("Loading dataset from %s ...", data_dir)
            dataset = ArgsMeDataset(data_dir)

            pipeline = (
                nltk_pipeline() if pipeline_name == "nltk"
                else minimal_pipeline()
            )

            doc_iter = dataset.iter_docs()
            if sample_size > 0:
                doc_iter = _take(doc_iter, sample_size)

            def text_iter():
                for doc in doc_iter:
                    text = dataset.build_index_text(doc)
                    yield doc["doc_id"], text

            logger.info(
                "Building index with pipeline='%s'%s ...",
                pipeline_name,
                f" (sample={sample_size})" if sample_size else "",
            )

            t0 = time.perf_counter()
            index = InvertedIndex()
            index.fit(text_iter(), pipeline=pipeline.process)
            fit_time = time.perf_counter() - t0

            total_postings = sum(
                len(index.get_postings(t)) for t in index.vocabulary
            )

            stats: Dict[str, Any] = {
                "doc_count": index.doc_count,
                "vocab_size": len(index.vocabulary),
                "total_postings": total_postings,
                "avgdl": round(index.avgdl, 2),
                "fit_time_sec": round(fit_time, 2),
                "pipeline": pipeline_name,
            }

            logger.info(
                "Index built: %d docs, %d terms, %d postings, "
                "avgdl=%.2f, time=%.2fs",
                index.doc_count,
                len(index.vocabulary),
                total_postings,
                index.avgdl,
                fit_time,
            )

            # Save index
            output_path = Path(config.INDEX_OUTPUT_PATH)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            save_index(index, output_path, codec=VariableByteCodec())
            save_time = time.perf_counter() - t0

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            docmap_size_mb = (
                Path(str(output_path) + ".docmap").stat().st_size
                / (1024 * 1024)
            )

            stats["save_time_sec"] = round(save_time, 2)
            stats["file_size_mb"] = round(file_size_mb, 2)
            stats["docmap_size_mb"] = round(docmap_size_mb, 2)

            logger.info(
                "Index saved to %s (%.1f MB + %.1f MB docmap)",
                config.INDEX_OUTPUT_PATH,
                file_size_mb,
                docmap_size_mb,
            )

            # Optionally train embeddings
            if train_embeddings:
                self._train_embeddings(dataset, stats)

            self.is_built = True
            self.stats = stats
            return stats

        except Exception:
            logger.exception("Index build failed")
            self.errors.append("Index build failed — see logs for details.")
            raise

        finally:
            self.is_building = False

    def _train_embeddings(
        self, dataset: ArgsMeDataset, stats: Dict[str, Any]
    ) -> None:
        """Train Word2Vec embeddings and compute doc embeddings."""
        try:
            import numpy as np
            from gensim.models import Word2Vec

            from src.preprocessing.factory import nltk_pipeline

            logger.info("Training Word2Vec embeddings ...")
            pipeline = nltk_pipeline()

            tokenized_docs: list[list[str]] = []
            doc_ids: list[str] = []

            for doc in dataset.iter_docs():
                doc_id = doc.get("doc_id", "")
                text = dataset.build_index_text(doc)
                tokens = pipeline.process(text)
                if tokens:
                    tokenized_docs.append(tokens)
                    doc_ids.append(doc_id)

            logger.info("Tokenized %d documents for embedding training.", len(tokenized_docs))

            w2v_model = Word2Vec(
                sentences=tokenized_docs,
                vector_size=100,
                window=5,
                min_count=2,
                workers=4,
                seed=42,
                sg=1,
            )

            emb_dir = Path(config.EMBEDDINGS_DIR)
            emb_dir.mkdir(parents=True, exist_ok=True)

            model_path = Path(config.WORD2VEC_MODEL_PATH)
            w2v_model.save(str(model_path))
            logger.info("Word2Vec model saved to %s", model_path)

            doc_embeddings: list[np.ndarray] = []
            for tokens in tokenized_docs:
                vectors: list[np.ndarray] = []
                for token in tokens:
                    if token in w2v_model.wv:
                        vectors.append(w2v_model.wv[token])
                if vectors:
                    emb = np.mean(vectors, axis=0)
                else:
                    emb = np.zeros(w2v_model.vector_size)
                doc_embeddings.append(emb)

            embeddings_array = np.array(doc_embeddings, dtype=np.float32)
            emb_path = Path(config.DOC_EMBEDDINGS_PATH)
            np.save(str(emb_path), embeddings_array)
            logger.info(
                "Doc embeddings saved to %s (shape %s)",
                emb_path,
                embeddings_array.shape,
            )

            vocab = sorted(w2v_model.wv.index_to_key)
            vocab_path = Path(config.VOCABULARY_PATH)
            with open(vocab_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(vocab))
            logger.info(
                "Vocabulary saved to %s (%d terms)",
                vocab_path,
                len(vocab),
            )

            stats["embeddings_trained"] = True
            stats["embedding_dim"] = w2v_model.vector_size
            stats["vocab_terms"] = len(vocab)

        except ImportError:
            logger.warning(
                "gensim or numpy not available; skipping embedding training."
            )
            stats["embeddings_trained"] = False
        except Exception:
            logger.exception("Embedding training failed")
            stats["embeddings_trained"] = False


def _take(iterator, n: int):
    """Yield at most *n* items from *iterator*."""
    for i, item in enumerate(iterator):
        if i >= n:
            break
        yield item


_state: Optional[IndexingServiceState] = None


def get_state() -> IndexingServiceState:
    """Return the module-level singleton state.

    Creates the state on first call.
    """
    global _state
    if _state is None:
        _state = IndexingServiceState()
    return _state
