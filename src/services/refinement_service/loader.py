"""Singleton state holder for the Refinement Service.

Loads vocabulary, spelling corrector, query suggestor, synonym
expander, and query refiner from the index and Word2Vec model.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.preprocessing.factory import nltk_pipeline
from src.query_refinement.corrector import SpellingCorrector
from src.query_refinement.expander import SynonymsExpander
from src.query_refinement.refiner import QueryRefiner
from src.query_refinement.suggestor import QuerySuggestor

from . import config

logger = logging.getLogger(__name__)


def load_vocabulary(path: str) -> Tuple[List[str], Dict[str, int]]:
    """Read vocabulary and document frequencies from a serialised index.

    Only reads the term directory — does NOT load posting data,
    making it much faster and memory-efficient.

    Parameters
    ----------
    path : str
        Path to the serialised index file (``.irix`` or ``.iri2``).

    Returns
    -------
    Tuple[List[str], Dict[str, int]]
        Sorted list of vocabulary terms and a mapping from term to
        document frequency.
    """
    vocabulary: List[str] = []
    term_doc_freq: Dict[str, int] = {}

    with open(path, "rb") as fh:
        magic = fh.read(4)
        _codec_id = struct.unpack("<B", fh.read(1))[0]
        _doc_count = struct.unpack("<I", fh.read(4))[0]
        _avgdl = struct.unpack("<f", fh.read(4))[0]
        vocab_size = struct.unpack("<I", fh.read(4))[0]

        for _ in range(vocab_size):
            name_len = struct.unpack("<H", fh.read(2))[0]
            name_bytes = fh.read(name_len)
            term_name = name_bytes.decode("utf-8")
            _gaps_offset = struct.unpack("<Q", fh.read(8))[0]
            df = struct.unpack("<I", fh.read(4))[0]
            _gsz = struct.unpack("<I", fh.read(4))[0]
            _tsz = struct.unpack("<I", fh.read(4))[0]
            vocabulary.append(term_name)
            term_doc_freq[term_name] = df

    return vocabulary, term_doc_freq


@dataclass
class RefinementServiceState:
    """Holds all components needed for query refinement.

    Attributes
    ----------
    vocabulary : List[str]
        Sorted list of vocabulary terms.
    term_doc_freq : Dict[str, int]
        Mapping from term to document frequency.
    spelling_corrector : SpellingCorrector or None
        Spelling correction component.
    query_suggestor : QuerySuggestor or None
        Autocomplete suggestion component.
    synonyms_expander : SynonymsExpander or None
        Synonym expansion component.
    query_refiner : QueryRefiner or None
        Orchestrating refiner component.
    is_loaded : bool
        Whether all components are loaded.
    """

    vocabulary: List[str] = field(default_factory=list)
    term_doc_freq: Dict[str, int] = field(default_factory=dict)
    spelling_corrector: Optional[SpellingCorrector] = None
    query_suggestor: Optional[QuerySuggestor] = None
    synonyms_expander: Optional[SynonymsExpander] = None
    query_refiner: Optional[QueryRefiner] = None
    is_loaded: bool = False

    def load_all(self) -> None:
        """Load vocabulary, corrector, suggestor, expander, and refiner.

        Steps:
        1. Load vocabulary and term frequencies from the index file.
        2. Create a SpellingCorrector.
        3. Create a QuerySuggestor.
        4. Load the Word2Vec model and create a SynonymsExpander.
        5. Create a QueryRefiner combining all components.

        Raises
        ------
        FileNotFoundError
            If the index file or Word2Vec model file does not exist.
        """
        try:
            logger.info("Loading vocabulary from %s ...", config.INDEX_PATH)
            self.vocabulary, self.term_doc_freq = load_vocabulary(config.INDEX_PATH)

            pipeline = nltk_pipeline()

            self.spelling_corrector = SpellingCorrector(self.vocabulary)
            self.query_suggestor = QuerySuggestor(
                self.vocabulary, self.term_doc_freq
            )

            from gensim.models import Word2Vec

            logger.info("Loading Word2Vec model from %s ...", config.W2V_MODEL_PATH)
            w2v = Word2Vec.load(config.W2V_MODEL_PATH)
            self.synonyms_expander = SynonymsExpander(w2v_model=w2v.wv)

            self.query_refiner = QueryRefiner(
                corrector=self.spelling_corrector,
                expander=self.synonyms_expander,
                suggestor=self.query_suggestor,
                pipeline=pipeline,
            )

            self.is_loaded = True
            logger.info(
                "Refinement service loaded: %d vocabulary terms",
                len(self.vocabulary),
            )
        except Exception as exc:
            logger.error("Failed to load refinement service: %s", exc)
            raise


_state: Optional[RefinementServiceState] = None


def get_state() -> RefinementServiceState:
    """Return the module-level singleton state.

    Creates the state on first call.

    Returns
    -------
    RefinementServiceState
    """
    global _state
    if _state is None:
        _state = RefinementServiceState()
    return _state
