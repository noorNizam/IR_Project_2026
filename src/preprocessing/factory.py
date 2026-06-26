"""Factory functions for common PreprocessingPipeline configurations.

Provides pre-built pipelines for typical IR scenarios:
- **nltk**: standard IR pipeline (lowercase, NLTK tokenizer,
  stopword/punctuation removal, Porter stemming).
- **lemmatizing**: like nltk but uses lemmatisation instead of
  stemming.
- **minimal**: bare minimum (lowercase + whitespace split).
"""

from .pipeline import PreprocessingPipeline


def nltk_pipeline() -> PreprocessingPipeline:
    """Return the standard IR preprocessing pipeline.

    Configuration:
        - ``lowercase=True``
        - ``tokenizer="nltk"``
        - ``remove_stopwords=True``
        - ``remove_punctuation=True``
        - ``stem=True``
        - All other flags ``False``.

    Returns
    -------
    PreprocessingPipeline
    """
    return PreprocessingPipeline(
        lowercase=True,
        remove_html=False,
        remove_urls=False,
        remove_special_chars=False,
        tokenizer="nltk",
        remove_stopwords=True,
        remove_punctuation=True,
        stem=True,
        lemmatize=False,
    )


def lemmatizing_pipeline() -> PreprocessingPipeline:
    """Return a pipeline with lemmatisation instead of stemming.

    Configuration:
        - ``lowercase=True``
        - ``tokenizer="nltk"``
        - ``remove_stopwords=True``
        - ``remove_punctuation=True``
        - ``stem=False``
        - ``lemmatize=True``

    Returns
    -------
    PreprocessingPipeline
    """
    return PreprocessingPipeline(
        lowercase=True,
        remove_html=False,
        remove_urls=False,
        remove_special_chars=False,
        tokenizer="nltk",
        remove_stopwords=True,
        remove_punctuation=True,
        stem=False,
        lemmatize=True,
    )


def minimal_pipeline() -> PreprocessingPipeline:
    """Return a minimal pipeline (lowercase + whitespace split only).

    Configuration:
        - ``lowercase=True``
        - ``tokenizer="whitespace"``
        - All other flags ``False``.

    Returns
    -------
    PreprocessingPipeline
    """
    return PreprocessingPipeline(
        lowercase=True,
        remove_html=False,
        remove_urls=False,
        remove_special_chars=False,
        tokenizer="whitespace",
        remove_stopwords=False,
        remove_punctuation=False,
        stem=False,
        lemmatize=False,
    )
