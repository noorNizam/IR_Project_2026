"""Query refinement module: spelling correction, synonym expansion,
autocomplete suggestions, and the pre-retrieval refinement pipeline.
"""

from .corrector import SpellingCorrector
from .suggestor import QuerySuggestor
from .expander import SynonymsExpander
from .refiner import QueryRefiner, RefinementResult

__all__ = [
    "SpellingCorrector",
    "QuerySuggestor",
    "SynonymsExpander",
    "QueryRefiner",
    "RefinementResult",
]
