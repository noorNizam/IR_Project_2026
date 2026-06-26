"""Lazy-loaded singleton for the Evaluation Service.

Loads queries and qrels from the argsme_touche2022 dataset on first
request and caches them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.dataloader.argsme_reader import ArgsMeDataset

from . import config

logger = logging.getLogger(__name__)


@dataclass
class EvaluationServiceState:
    """Holds loaded queries and qrels.

    Attributes
    ----------
    dataset : ArgsMeDataset or None
        The dataset reader.
    qrels_df : pd.DataFrame or None
        Relevance judgements DataFrame.
    queries_df : pd.DataFrame or None
        Queries DataFrame.
    is_loaded : bool
        Whether data has been loaded.
    """

    dataset: Optional[ArgsMeDataset] = None
    qrels_df: Optional[pd.DataFrame] = None
    queries_df: Optional[pd.DataFrame] = None
    is_loaded: bool = False

    def ensure_loaded(self) -> None:
        """Lazy-load the dataset if not already loaded.

        Raises
        ------
        FileNotFoundError
            If the dataset directory is missing.
        """
        if self.is_loaded:
            return
        logger.info("Loading evaluation dataset from %s ...", config.DATASET_DIR)
        self.dataset = ArgsMeDataset(config.DATASET_DIR)
        self.qrels_df = self.dataset.load_qrels()
        self.queries_df = self.dataset.load_queries()
        self.is_loaded = True
        logger.info(
            "Evaluation dataset loaded: %d queries, %d qrels rows",
            len(self.queries_df),
            len(self.qrels_df),
        )


_state: Optional[EvaluationServiceState] = None


def get_state() -> EvaluationServiceState:
    """Return the module-level singleton state.

    Creates the state on first call.

    Returns
    -------
    EvaluationServiceState
    """
    global _state
    if _state is None:
        _state = EvaluationServiceState()
    return _state
