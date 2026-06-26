"""PreprocessingPipeline orchestrator.

Combines cleaning, tokenization, filtering, and stemming/lemmatization
into a single configurable pipeline.
"""

import logging
import string
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from . import cleaners, tokenizers, stemmers

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NLTK data helpers
# ---------------------------------------------------------------------------

_NLTK_RESOURCES: Tuple[str, ...] = (
    "punkt_tab",
    "stopwords",
    "wordnet",
    "averaged_perceptron_tagger_eng",
)


def _resource_available(resource_id: str) -> bool:
    """Check whether a NLTK resource is already available locally."""
    try:
        from nltk.data import find

        find(resource_id)
        return True
    except LookupError:
        return False


def _ensure_nltk_resources() -> None:
    """Attempt to download required NLTK data if not already present.

    Checks local availability first and only attempts a download if the
    resource is missing.  A short socket timeout is set to avoid hanging
    when the network is unreachable.

    This function is deliberately lenient — warnings are emitted on
    failure but execution continues with fallback behaviour.
    """
    import socket

    import nltk

    # Quick check: skip download if resource already available
    needs_download = [
        r for r in _NLTK_RESOURCES if not _resource_available(r)
    ]
    if not needs_download:
        return

    original_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(3.0)
    try:
        for resource in needs_download:
            try:
                nltk.download(resource, quiet=True, raise_on_error=False)
            except Exception as exc:
                warnings.warn(
                    f"Failed to download NLTK resource '{resource}': {exc}",
                    stacklevel=2,
                )
    finally:
        socket.setdefaulttimeout(original_timeout)


# ---------------------------------------------------------------------------
# Built-in English stopwords (fallback when NLTK data is unavailable)
# ---------------------------------------------------------------------------

_BUILTIN_STOPWORDS: List[str] = [
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "ain",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "aren",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "d",
    "did",
    "do",
    "does",
    "doesn",
    "doing",
    "don",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "hasn",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "isn",
    "it",
    "its",
    "itself",
    "just",
    "ll",
    "m",
    "ma",
    "me",
    "mightn",
    "more",
    "most",
    "mustn",
    "my",
    "myself",
    "needn",
    "no",
    "nor",
    "not",
    "now",
    "o",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "re",
    "s",
    "same",
    "shan",
    "she",
    "should",
    "shouldn",
    "so",
    "some",
    "such",
    "t",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "us",
    "ve",
    "very",
    "was",
    "wasn",
    "we",
    "were",
    "weren",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "won",
    "would",
    "y",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
]

# ---------------------------------------------------------------------------
# Stopwords (lazily loaded)
# ---------------------------------------------------------------------------

_STOPWORDS: Optional[List[str]] = None


def _get_stopwords() -> List[str]:
    """Return a list of English stopwords.

    Tries to load via NLTK.  Falls back to an internal list if the
    ``stopwords`` corpus is unavailable.
    """
    global _STOPWORDS
    if _STOPWORDS is not None:
        return _STOPWORDS

    # First check if already available locally
    if not _resource_available("corpora/stopwords"):
        _ensure_nltk_resources()

    try:
        from nltk.corpus import stopwords

        _STOPWORDS = list(stopwords.words("english"))
    except LookupError:
        warnings.warn(
            "NLTK 'stopwords' resource not available; "
            "using built-in stopword list.",
            stacklevel=2,
        )
        _STOPWORDS = _BUILTIN_STOPWORDS
    return _STOPWORDS


# ---------------------------------------------------------------------------
# Pipeline step helper
# ---------------------------------------------------------------------------

Step = Tuple[bool, Callable]


@dataclass
class PreprocessingPipeline:
    """Configurable text preprocessing pipeline.

    Parameters
    ----------
    lowercase : bool, default=True
        Whether to lowercase text before tokenization.
    remove_html : bool, default=False
        Whether to strip HTML tags.
    remove_urls : bool, default=False
        Whether to remove URLs.
    remove_special_chars : bool, default=False
        Whether to remove non-alphanumeric characters.
    tokenizer : str, default="nltk"
        Tokenization strategy. One of ``"nltk"`` (NLTK word tokenizer)
        or ``"whitespace"`` (``text.split()``).
    remove_stopwords : bool, default=True
        Whether to filter out English stopwords.
    remove_punctuation : bool, default=True
        Whether to filter out punctuation tokens.
    stem : bool, default=True
        Whether to apply Porter stemming.  If ``True`` and
        ``lemmatize`` is also ``True``, stemming takes priority.
    lemmatize : bool, default=False
        Whether to apply WordNet lemmatisation.  Only applied when
        ``stem`` is ``False``.

    Attributes
    ----------
    _steps : List[Step]
        Ordered list of ``(enabled, callable)`` pairs built at
        initialisation.
    """

    # --- text cleaners ---
    lowercase: bool = True
    remove_html: bool = False
    remove_urls: bool = False
    remove_special_chars: bool = False

    # --- tokenizer ---
    tokenizer: str = "nltk"

    # --- token filters ---
    remove_stopwords: bool = True
    remove_punctuation: bool = True

    # --- stem / lemmatize ---
    stem: bool = True
    lemmatize: bool = False

    # Internal: populated after __post_init__
    _steps: List[Step] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        """Build the ordered list of pipeline steps."""
        self._build_steps()

    def _build_steps(self) -> None:
        """Populate ``_steps`` with ``(condition, callable)`` pairs."""
        steps: List[Step] = []

        # 1. Text cleaners (str -> str)
        if self.lowercase:
            steps.append((True, cleaners.lowercase))
        if self.remove_html:
            steps.append((True, cleaners.remove_html))
        if self.remove_urls:
            steps.append((True, cleaners.remove_urls))
        if self.remove_special_chars:
            steps.append((True, cleaners.remove_special_chars))

        # 2. Tokenizer (str -> list[str])
        if self.tokenizer == "nltk":
            steps.append((True, tokenizers.nltk_tokenize))
        elif self.tokenizer == "whitespace":
            steps.append((True, tokenizers.whitespace_tokenize))
        else:
            raise ValueError(
                f"Unknown tokenizer '{self.tokenizer}'. "
                f"Expected 'nltk' or 'whitespace'."
            )

        # 3. Remove stopwords (list[str] -> list[str])
        if self.remove_stopwords:
            steps.append((True, _remove_stopwords))

        # 4. Remove punctuation (list[str] -> list[str])
        if self.remove_punctuation:
            steps.append((True, _remove_punctuation_tokens))

        # 5. Stem or lemmatize (list[str] -> list[str])
        #    Stem takes priority if both are True.
        if self.stem:
            steps.append((True, stemmers.porter_stem))
        elif self.lemmatize:
            steps.append((True, stemmers.lemmatize))

        self._steps = steps

    def process(self, text: str) -> List[str]:
        """Run the full preprocessing pipeline on *text*.

        Step order:
        1. Text cleaners (lowercase, remove_html, remove_urls,
           remove_special_chars)
        2. Tokenize (nltk or whitespace)
        3. Remove stopwords (if enabled)
        4. Remove punctuation (if enabled)
        5. Stem or lemmatize (if enabled)

        Parameters
        ----------
        text : str
            The input text to process.

        Returns
        -------
        List[str]
            The resulting token list.
        """
        result: object = text
        for _, fn in self._steps:
            result = fn(result)
        # Type narrowing: the pipeline always ends with list[str]
        assert isinstance(result, list), (
            f"Pipeline output is {type(result)}, expected list[str]"
        )
        return result

    def as_sklearn_tokenizer(self) -> Callable[[str], List[str]]:
        """Return ``self.process`` for use with scikit-learn vectorisers.

        Pass the returned callable as the ``tokenizer`` argument of
        ``TfidfVectorizer`` or ``CountVectorizer``, and set
        ``token_pattern=None``.

        Examples
        --------
        >>> from sklearn.feature_extraction.text import TfidfVectorizer
        >>> pipe = PreprocessingPipeline()
        >>> vectorizer = TfidfVectorizer(
        ...     tokenizer=pipe.as_sklearn_tokenizer(),
        ...     token_pattern=None,
        ... )
        """
        return self.process


# ---------------------------------------------------------------------------
# Token-level filter helpers
# ---------------------------------------------------------------------------


def _remove_stopwords(tokens: List[str]) -> List[str]:
    """Filter out English stopwords from *tokens*."""
    sw = _get_stopwords()
    return [t for t in tokens if t.lower() not in sw]


def _remove_punctuation_tokens(tokens: List[str]) -> List[str]:
    """Filter out tokens that are punctuation characters."""
    punct_set = set(string.punctuation)
    return [t for t in tokens if t not in punct_set]
