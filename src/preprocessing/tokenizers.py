"""Tokenization functions: str -> list[str].

Provides different tokenization strategies for use in preprocessing
pipelines.
"""

import warnings
from typing import List


def nltk_tokenize(text: str) -> List[str]:
    """Tokenize *text* using NLTK's word tokenizer.

    Attempts to use ``nltk.tokenize.word_tokenize``. If the required
    ``punkt_tab`` resource is not available, falls back to a built-in
    ``PunktSentenceTokenizer`` + ``TreebankWordTokenizer`` combination
    that does not require any data downloads.

    Parameters
    ----------
    text : str
        The input text string.

    Returns
    -------
    List[str]
        A list of word tokens.
    """
    try:
        from nltk.tokenize import word_tokenize

        return word_tokenize(text)
    except LookupError:
        warnings.warn(
            "NLTK 'punkt_tab' resource not available; "
            "using built-in fallback tokenizer.",
            stacklevel=2,
        )
        return _builtin_tokenize(text)


def _builtin_tokenize(text: str) -> List[str]:
    """Fallback tokenizer using built-in NLTK classes (no data files).

    Uses ``PunktSentenceTokenizer`` (with default English parameters
    compiled into the module) and ``TreebankWordTokenizer``.
    """
    from nltk.tokenize.punkt import PunktSentenceTokenizer
    from nltk.tokenize.treebank import TreebankWordTokenizer

    sent_tok = PunktSentenceTokenizer()
    word_tok = TreebankWordTokenizer()
    tokens: List[str] = []
    for sentence in sent_tok.tokenize(text):
        tokens.extend(word_tok.tokenize(sentence))
    return tokens


def whitespace_tokenize(text: str) -> List[str]:
    """Tokenize *text* by splitting on whitespace.

    Equivalent to ``text.split()``. Matches the behaviour used in
    the BM25 lecture examples (``doc.lower().split()``).

    Parameters
    ----------
    text : str
        The input text string.

    Returns
    -------
    List[str]
        A list of tokens split on whitespace.
    """
    return text.split()
