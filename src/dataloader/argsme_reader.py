"""Reader for the argsme_touche2022 dataset.

Supports streaming and full-load of documents, queries, and relevance
judgements.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import pandas as pd

from .qrels_parser import QrelsParser

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default fields used to build the index text
# ---------------------------------------------------------------------------
_DEFAULT_INDEX_FIELDS: Tuple[str, ...] = (
    "topic",
    "conclusion",
    "premises_texts",
)


class ArgsMeDataset:
    """Reader for the argsme_touche2022 dataset.

    Parameters
    ----------
    data_dir : str or Path
        Path to the directory containing ``docs.jsonl``,
        ``queries.jsonl``, and ``qrels.tsv``.
    index_fields : tuple of str, optional
        Document fields to concatenate when building index text.
        Defaults to ``("topic", "conclusion", "premises_texts")``.

    Attributes
    ----------
    data_dir : Path
        Resolved path to the dataset directory.
    index_fields : Tuple[str, ...]
        The fields used to build ``text`` for each document.
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        index_fields: Optional[Tuple[str, ...]] = None,
    ) -> None:
        self.data_dir = Path(data_dir).resolve()
        if not self.data_dir.is_dir():
            raise NotADirectoryError(
                f"Dataset directory does not exist: {self.data_dir}"
            )
        self.index_fields = index_fields or _DEFAULT_INDEX_FIELDS

        # Cache for loaded data
        self._docs_path = self.data_dir / "docs.jsonl"
        self._queries_path = self.data_dir / "queries.jsonl"
        self._qrels_path = self.data_dir / "qrels.tsv"

        for path, name in [
            (self._docs_path, "docs.jsonl"),
            (self._queries_path, "queries.jsonl"),
            (self._qrels_path, "qrels.tsv"),
        ]:
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required dataset file not found: {path}"
                )

    # ------------------------------------------------------------------
    # Document iteration / loading
    # ------------------------------------------------------------------

    def iter_docs(self) -> Iterator[Dict[str, Any]]:
        """Stream documents from ``docs.jsonl`` line by line.

        Yields
        ------
        dict
            Each document as a dictionary with all original fields.
        """
        with open(self._docs_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                yield json.loads(line)

    def build_index_text(self, doc: Dict[str, Any]) -> str:
        """Concatenate the configured ``index_fields`` into a single
        text string suitable for indexing.

        Fields are joined with a space.  Missing or empty fields are
        skipped.

        Parameters
        ----------
        doc : dict
            A document dictionary as yielded by :meth:`iter_docs`.

        Returns
        -------
        str
            The concatenated text.
        """
        parts: List[str] = []
        for field in self.index_fields:
            value = doc.get(field, "")
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
            elif isinstance(value, (list, tuple)):
                parts.extend(str(v) for v in value if v)
        return " ".join(parts)

    def load_docs(self) -> pd.DataFrame:
        """Load **all** documents into a pandas DataFrame.

        Caution: the full dataset is ~755 MB and all 365 K documents
        will be loaded into memory.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            ``doc_id``, ``text`` (concatenated index fields), plus all
            original fields from the JSON lines.
        """
        records: List[Dict[str, Any]] = []
        for doc in self.iter_docs():
            doc["text"] = self.build_index_text(doc)
            records.append(doc)

        df = pd.DataFrame(records)
        if "doc_id" in df.columns:
            df.set_index("doc_id", drop=False, inplace=True)
        return df

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def load_queries(self) -> pd.DataFrame:
        """Load all 50 queries into a DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            ``query_id``, ``title``, ``description``, ``narrative``.
        """
        records: List[Dict[str, Any]] = []
        with open(self._queries_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

        df = pd.DataFrame(records)
        if "query_id" in df.columns:
            df.set_index("query_id", drop=False, inplace=True)
        return df

    # ------------------------------------------------------------------
    # Qrels
    # ------------------------------------------------------------------

    def load_qrels(self, strategy: str = "mean") -> pd.DataFrame:
        """Load relevance judgements from ``qrels.tsv``.

        The file uses a non-standard format where each line may contain
        multiple document IDs (comma-separated) and four scores.
        This method:
        1. Parses each line into individual ``(query_id, doc_id, scores)``
           records.
        2. Strips ``__PREMISE__N`` / ``__CONC__N`` suffixes from doc IDs.
        3. Consolidates the four scores according to *strategy*.
        4. Returns a DataFrame with one row per ``(query_id, doc_id)``
           pair.

        Parameters
        ----------
        strategy : str, default="mean"
            Score consolidation strategy passed to
            :meth:`QrelsParser.consolidate_scores`.  One of ``"mean"``,
            ``"max"``, or ``"any"``.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            ``query_id``, ``doc_id`` (base ID without suffix),
            ``relevance`` (consolidated score), and ``scores_raw`` (the
            original four scores as a tuple).
        """
        parser = QrelsParser
        records: List[Dict[str, Any]] = []

        with open(self._qrels_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                parsed = parser.parse_line(line)
                for query_id, raw_doc_id, scores in parsed:
                    base_doc_id = parser.map_to_doc_id(raw_doc_id)
                    relevance = parser.consolidate_scores(scores, strategy=strategy)
                    records.append(
                        {
                            "query_id": query_id,
                            "doc_id": base_doc_id,
                            "relevance": relevance,
                            "scores_raw": tuple(scores),
                        }
                    )

        df = pd.DataFrame(records)
        return df
