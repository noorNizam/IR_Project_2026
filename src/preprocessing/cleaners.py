"""Text cleaning functions: str -> str transformations.

Each function takes a single text string and returns a cleaned version
of that string. Functions are designed to be composed in a pipeline.
"""

import re
from typing import Final

# Compiled regex patterns for performance
_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<.*?>")
_URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://\S+")
_SPECIAL_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[^a-zA-Z0-9\s]")


def lowercase(text: str) -> str:
    """Convert all characters in *text* to lowercase.

    Parameters
    ----------
    text : str
        The input text string.

    Returns
    -------
    str
        The lowercased text.
    """
    return text.lower()


def remove_html(text: str) -> str:
    """Remove HTML/XML tags from *text*.

    Uses the regex pattern ``<.*?>`` to match and remove any
    HTML-like tags.

    Parameters
    ----------
    text : str
        The input text string that may contain HTML tags.

    Returns
    -------
    str
        Text with all HTML tags removed.
    """
    return _HTML_TAG_RE.sub("", text)


def remove_urls(text: str) -> str:
    """Remove URLs from *text*.

    Matches strings starting with ``http://`` or ``https://``
    followed by non-whitespace characters.

    Parameters
    ----------
    text : str
        The input text string that may contain URLs.

    Returns
    -------
    str
        Text with all URLs removed.
    """
    return _URL_RE.sub("", text)


def remove_special_chars(text: str) -> str:
    """Remove non-alphanumeric characters from *text*.

    Keeps only alphabetic characters (a-z, A-Z), digits (0-9),
    and whitespace. All other characters are removed.

    Parameters
    ----------
    text : str
        The input text string.

    Returns
    -------
    str
        Text containing only alphanumeric characters and spaces.
    """
    return _SPECIAL_CHARS_RE.sub("", text)
