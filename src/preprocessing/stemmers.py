"""Stemming and lemmatization functions: list[str] -> list[str].

Provides both Porter stemming (rule-based) and WordNet lemmatisation
(POS-aware, dictionary-based) for reducing tokens to their base forms.
"""

import warnings
from typing import List, Tuple

from nltk.stem import PorterStemmer

_PORTER: PorterStemmer = PorterStemmer()


def _get_wordnet_pos(tag_parameter: str) -> str:
    """Map NLTK POS tag to WordNet POS constant.

    Parameters
    ----------
    tag_parameter : str
        NLTK POS tag (e.g. 'NN', 'VBG', 'JJ').

    Returns
    -------
    str
        WordNet POS constant (``wordnet.NOUN``, ``wordnet.VERB``,
        ``wordnet.ADJ``, ``wordnet.ADV``).  Defaults to ``wordnet.NOUN``
        if the tag cannot be mapped or if WordNet is unavailable.
    """
    _WORDNET_POS_MAP = {
        "J": "a",  # ADJ
        "N": "n",  # NOUN
        "V": "v",  # VERB
        "R": "r",  # ADV
    }
    tag = tag_parameter[0].upper()
    return _WORDNET_POS_MAP.get(tag, "n")


def _default_pos_tag(tokens: List[str]) -> List[Tuple[str, str]]:
    """Fallback POS tagger — tags every token as noun ('NN').

    Used when the NLTK ``averaged_perceptron_tagger`` resource
    is not available.
    """
    return [(token, "NN") for token in tokens]


def _pos_tag_tokens(tokens: List[str]) -> List[Tuple[str, str]]:
    """POS-tag *tokens*, falling back to a noun-only tagger if needed."""
    try:
        from nltk import pos_tag

        return pos_tag(tokens)
    except LookupError:
        warnings.warn(
            "NLTK 'averaged_perceptron_tagger_eng' resource not available; "
            "falling back to noun-only ('NN') POS tagging.",
            stacklevel=2,
        )
        return _default_pos_tag(tokens)


def _lemmatize_word(word: str, pos: str) -> str:
    """Lemmatise a single word, falling back to the original word."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        return lemmatizer.lemmatize(word, pos=pos)
    except Exception:
        warnings.warn(
            "NLTK 'wordnet' resource not available; "
            "lemmatisation falling back to original tokens.",
            stacklevel=2,
        )
        return word


def porter_stem(tokens: List[str]) -> List[str]:
    """Apply Porter stemming to each token in the list.

    Parameters
    ----------
    tokens : List[str]
        A list of token strings.

    Returns
    -------
    List[str]
        Stemmed tokens (e.g. ``'running'`` -> ``'run'``,
        ``'leaves'`` -> ``'leav'``).
    """
    return [_PORTER.stem(token) for token in tokens]


def lemmatize(tokens: List[str]) -> List[str]:
    """Lemmatise each token using WordNet, with POS tagging for context.

    Each token is POS-tagged and then lemmatised using the mapped
    WordNet part-of-speech constant.  Falls back gracefully if NLTK
    data resources are unavailable.

    Parameters
    ----------
    tokens : List[str]
        A list of token strings.

    Returns
    -------
    List[str]
        Lemmatised tokens.
    """
    pos_tags: List[Tuple[str, str]] = _pos_tag_tokens(tokens)
    return [
        _lemmatize_word(word, pos=_get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]
