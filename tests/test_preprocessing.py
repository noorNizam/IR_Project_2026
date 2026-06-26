"""Tests for the preprocessing module."""

import string
from typing import List

import pytest

from src.preprocessing.cleaners import lowercase, remove_html, remove_urls, remove_special_chars
from src.preprocessing.tokenizers import nltk_tokenize, whitespace_tokenize
from src.preprocessing.stemmers import porter_stem, lemmatize
from src.preprocessing.pipeline import PreprocessingPipeline
from src.preprocessing.factory import (
    nltk_pipeline,
    lemmatizing_pipeline,
    minimal_pipeline,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _wordnet_available() -> bool:
    """Check whether the NLTK WordNet corpus is available."""
    try:
        from nltk.data import find
        find("corpora/wordnet")
        return True
    except (LookupError, OSError, Exception):
        return False


def _averaged_perceptron_tagger_available() -> bool:
    """Check whether the NLTK averaged_perceptron_tagger is available."""
    try:
        from nltk.data import find
        find("taggers/averaged_perceptron_tagger_eng")
        return True
    except (LookupError, OSError, Exception):
        return False


_LEMMATIZE_DATA_AVAILABLE = _wordnet_available() and _averaged_perceptron_tagger_available()


# ===========================================================================
# TestCleaners
# ===========================================================================


class TestCleaners:
    """Tests for text cleaning functions."""

    def test_lowercase_converts_all_caps(self) -> None:
        assert lowercase("HELLO WORLD") == "hello world"

    def test_lowercase_mixed_case(self) -> None:
        assert lowercase("Hello World! This IS a Test.") == "hello world! this is a test."

    def test_lowercase_empty_string(self) -> None:
        assert lowercase("") == ""

    def test_remove_html_simple_tags(self) -> None:
        assert remove_html("<p>Hello</p>") == "Hello"

    def test_remove_html_nested_tags(self) -> None:
        assert remove_html("<div><span>text</span></div>") == "text"

    def test_remove_html_no_tags(self) -> None:
        assert remove_html("Hello world") == "Hello world"

    def test_remove_html_empty_string(self) -> None:
        assert remove_html("") == ""

    def test_remove_urls_http(self) -> None:
        text = "Visit http://example.com for info."
        assert remove_urls(text) == "Visit  for info."

    def test_remove_urls_https(self) -> None:
        text = "Check https://www.google.com/search?q=ir"
        assert remove_urls(text) == "Check "

    def test_remove_urls_no_urls(self) -> None:
        assert remove_urls("Hello world") == "Hello world"

    def test_remove_urls_empty_string(self) -> None:
        assert remove_urls("") == ""

    def test_remove_special_chars_keeps_alphanumeric(self) -> None:
        result = remove_special_chars("Hello, World! #2024 @test.")
        assert result == "Hello World 2024 test"

    def test_remove_special_chars_only_special(self) -> None:
        # Input: "!!! ??? @@@" has 2 spaces total between groups
        assert remove_special_chars("!!! ??? @@@") == "  "

    def test_remove_special_chars_empty_string(self) -> None:
        assert remove_special_chars("") == ""

    def test_remove_special_chars_keeps_spaces(self) -> None:
        result = remove_special_chars("a b c")
        assert result == "a b c"


# ===========================================================================
# TestTokenizers
# ===========================================================================


class TestTokenizers:
    """Tests for tokenization functions."""

    def test_nltk_tokenize_simple_sentence(self) -> None:
        tokens = nltk_tokenize("Hello world")
        assert tokens == ["Hello", "world"]

    def test_nltk_tokenize_with_punctuation(self) -> None:
        tokens = nltk_tokenize("Hello, world!")
        assert tokens == ["Hello", ",", "world", "!"]

    def test_nltk_tokenize_empty_string(self) -> None:
        tokens = nltk_tokenize("")
        assert tokens == []

    def test_nltk_tokenize_multiple_spaces(self) -> None:
        tokens = nltk_tokenize("hello    world")
        assert tokens == ["hello", "world"]

    def test_whitespace_tokenize_simple(self) -> None:
        tokens = whitespace_tokenize("Hello world")
        assert tokens == ["Hello", "world"]

    def test_whitespace_tokenize_with_punctuation(self) -> None:
        # Whitespace tokenizer does NOT split punctuation
        tokens = whitespace_tokenize("Hello, world!")
        assert tokens == ["Hello,", "world!"]

    def test_whitespace_tokenize_empty_string(self) -> None:
        tokens = whitespace_tokenize("")
        assert tokens == []

    def test_whitespace_tokenize_multiple_spaces(self) -> None:
        tokens = whitespace_tokenize("hello    world")
        assert tokens == ["hello", "world"]


# ===========================================================================
# TestStemmers
# ===========================================================================


class TestStemmers:
    """Tests for stemming and lemmatisation functions."""

    def test_porter_stem_running(self) -> None:
        assert porter_stem(["running"]) == ["run"]

    def test_porter_stem_leaves(self) -> None:
        assert porter_stem(["leaves"]) == ["leav"]

    def test_porter_stem_boys(self) -> None:
        assert porter_stem(["boys"]) == ["boy"]

    def test_porter_stem_falling(self) -> None:
        assert porter_stem(["falling"]) == ["fall"]

    def test_porter_stem_multiple_tokens(self) -> None:
        result = porter_stem(["the", "boys", "are", "running", "and", "the", "leaves", "are", "falling"])
        assert result == ["the", "boy", "are", "run", "and", "the", "leav", "are", "fall"]

    def test_porter_stem_empty_list(self) -> None:
        assert porter_stem([]) == []

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_running(self) -> None:
        assert lemmatize(["running"]) == ["run"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_leaves(self) -> None:
        assert lemmatize(["leaves"]) == ["leaf"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_boys(self) -> None:
        assert lemmatize(["boys"]) == ["boy"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_better(self) -> None:
        # "better" is the comparative of "well" in WordNet
        assert lemmatize(["better"]) == ["well"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_falling(self) -> None:
        assert lemmatize(["falling"]) == ["fall"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatize_sentence(self) -> None:
        tokens = ["The", "boys", "are", "running", "and", "the", "leaves", "are", "falling"]
        result = lemmatize(tokens)
        assert "boy" in result
        assert "run" in result
        assert "leaf" in result

    def test_lemmatize_empty_list(self) -> None:
        assert lemmatize([]) == []


# ===========================================================================
# TestPipeline
# ===========================================================================


class TestPipeline:
    """Tests for the PreprocessingPipeline orchestrator."""

    def test_nltk_pipeline_on_known_input(self) -> None:
        """Default pipeline: lowercase, nltk tokenize, stopwords+punctuation removal, stem."""
        pipe = nltk_pipeline()
        text = "The boys are running and the leaves are falling."
        tokens = pipe.process(text)
        # After lowercasing, stopword removal, punctuation removal, stemming
        # Stopwords removed: the, are, and, the, are
        # Punctuation removed: .
        # Stemming: boys -> boy, running -> run, leaves -> leav, falling -> fall
        assert "boy" in tokens
        assert "run" in tokens
        assert "leav" in tokens
        assert "fall" in tokens
        # Stopwords should not survive
        assert "the" not in tokens
        assert "are" not in tokens
        assert "and" not in tokens
        # Punctuation should not survive
        assert "." not in tokens

    def test_nltk_pipeline_matches_split(self) -> None:
        """BM25 pipeline should match doc.lower().split()."""
        pipe = nltk_pipeline()
        text = "The boys are running and the leaves are falling."
        expected = text.lower().split()
        result = pipe.process(text)
        assert result == expected

    def test_minimal_pipeline(self) -> None:
        """Minimal pipeline: lowercase + whitespace split."""
        pipe = minimal_pipeline()
        text = "Hello, World! This is a TEST."
        result = pipe.process(text)
        assert result == ["hello,", "world!", "this", "is", "a", "test."]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_lemmatizing_pipeline(self) -> None:
        """Lemmatizing pipeline: lemmatize instead of stem."""
        pipe = lemmatizing_pipeline()
        text = "The boys are running and the leaves are falling."
        tokens = pipe.process(text)
        assert "boy" in tokens
        assert "run" in tokens
        assert "leaf" in tokens
        assert "fall" in tokens
        # Lemmatization should give real words
        assert "leav" not in tokens  # stemmer output, not lemma

    def test_pipeline_with_html_removal(self) -> None:
        """Pipeline with HTML removal enabled."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            remove_html=True,
            tokenizer="whitespace",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
        )
        text = "<p>Hello</p> <b>world</b>"
        result = pipe.process(text)
        assert result == ["hello", "world"]

    def test_pipeline_with_url_removal(self) -> None:
        """Pipeline with URL removal enabled."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            remove_urls=True,
            tokenizer="whitespace",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
        )
        text = "Check http://example.com for details"
        result = pipe.process(text)
        assert "http://example.com" not in result

    def test_pipeline_with_special_chars_removal(self) -> None:
        """Pipeline with special characters removal."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            remove_special_chars=True,
            tokenizer="whitespace",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
        )
        text = "Hello, World! #2024"
        result = pipe.process(text)
        assert all(t.isalnum() or t.isspace() for t in "".join(result))

    def test_pipeline_empty_string(self) -> None:
        """Pipeline handles empty string gracefully."""
        pipe = nltk_pipeline()
        result = pipe.process("")
        assert result == []

    def test_as_sklearn_tokenizer_returns_callable(self) -> None:
        """as_sklearn_tokenizer returns a callable."""
        pipe = nltk_pipeline()
        tokenizer_fn = pipe.as_sklearn_tokenizer()
        assert callable(tokenizer_fn)
        # It should still work as a tokenizer
        tokens = tokenizer_fn("Hello world")
        assert isinstance(tokens, list)
        assert all(isinstance(t, str) for t in tokens)

    def test_as_sklearn_tokenizer_with_tfidfvectorizer(self) -> None:
        """as_sklearn_tokenizer works with TfidfVectorizer."""
        pytest.importorskip("sklearn")
        from sklearn.feature_extraction.text import TfidfVectorizer

        pipe = nltk_pipeline()
        docs = [
            "The cat sat on the mat.",
            "The dog ran in the park.",
        ]
        vectorizer = TfidfVectorizer(
            tokenizer=pipe.as_sklearn_tokenizer(),
            token_pattern=None,
        )
        matrix = vectorizer.fit_transform(docs)
        # We should have features (stemmed tokens)
        features = vectorizer.get_feature_names_out()
        assert len(features) > 0
        # Matrix should be (2 x n_features)
        assert matrix.shape[0] == 2

    def test_pipeline_stem_takes_priority_over_lemmatize(self) -> None:
        """When both stem and lemmatize are True, stem wins."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="nltk",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=True,
            lemmatize=True,
        )
        text = "leaves"
        tokens = pipe.process(text)
        # Stemming gives 'leav', lemmatisation gives 'leaf'
        assert tokens == ["leav"]

    @pytest.mark.skipif(
        not _LEMMATIZE_DATA_AVAILABLE,
        reason="NLTK WordNet / averaged_perceptron_tagger not available",
    )
    def test_pipeline_only_lemmatize(self) -> None:
        """When only lemmatize is True, lemmatization is applied."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="nltk",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
            lemmatize=True,
        )
        text = "leaves are falling"
        tokens = pipe.process(text)
        assert "leaf" in tokens
        assert "fall" in tokens

    def test_pipeline_no_stem_no_lemmatize(self) -> None:
        """With both stem and lemmatize False, no reduction is applied."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="nltk",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
            lemmatize=False,
        )
        text = "The leaves are falling."
        tokens = pipe.process(text)
        assert "leaves" in tokens
        assert "falling" in tokens

    def test_pipeline_remove_punctuation(self) -> None:
        """Punctuation tokens are filtered out."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="nltk",
            remove_stopwords=False,
            remove_punctuation=True,
            stem=False,
        )
        text = "Hello, world!"
        tokens = pipe.process(text)
        # NLTK tokenizer separates punctuation (lowercase=True converts tokens)
        assert "," not in tokens
        assert "!" not in tokens
        assert "hello" in tokens
        assert "world" in tokens

    def test_pipeline_remove_stopwords(self) -> None:
        """Stopwords are filtered out."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="nltk",
            remove_stopwords=True,
            remove_punctuation=False,
            stem=False,
        )
        text = "the and is are was"
        tokens = pipe.process(text)
        assert all(t not in tokens for t in ["the", "and", "is", "are", "was"])

    def test_pipeline_invalid_tokenizer_raises(self) -> None:
        """An unknown tokenizer name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown tokenizer"):
            PreprocessingPipeline(tokenizer="invalid")


# ===========================================================================
# TestFactory
# ===========================================================================


class TestFactory:
    """Tests for factory functions."""

    def test_nltk_pipeline_creates_working_pipeline(self) -> None:
        pipe = nltk_pipeline()
        assert isinstance(pipe, PreprocessingPipeline)
        tokens = pipe.process("The cat sat on the mat.")
        assert isinstance(tokens, list)
        assert len(tokens) > 0

    def test_nltk_pipeline_config(self) -> None:
        pipe = nltk_pipeline()
        assert pipe.lowercase is True
        assert pipe.tokenizer == "nltk"
        assert pipe.remove_stopwords is True
        assert pipe.remove_punctuation is True
        assert pipe.stem is True
        assert pipe.lemmatize is False

    def test_lemmatizing_pipeline_creates_working_pipeline(self) -> None:
        pipe = lemmatizing_pipeline()
        assert isinstance(pipe, PreprocessingPipeline)
        tokens = pipe.process("The boys are running and the leaves are falling.")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        if _LEMMATIZE_DATA_AVAILABLE:
            assert "boy" in tokens
            assert "run" in tokens
            assert "leaf" in tokens

    def test_lemmatizing_pipeline_config(self) -> None:
        pipe = lemmatizing_pipeline()
        assert pipe.lowercase is True
        assert pipe.tokenizer == "nltk"
        assert pipe.remove_stopwords is True
        assert pipe.remove_punctuation is True
        assert pipe.stem is False
        assert pipe.lemmatize is True

    def test_minimal_pipeline_creates_working_pipeline(self) -> None:
        pipe = minimal_pipeline()
        assert isinstance(pipe, PreprocessingPipeline)
        tokens = pipe.process("Hello World")
        assert tokens == ["hello", "world"]

    def test_minimal_pipeline_config(self) -> None:
        pipe = minimal_pipeline()
        assert pipe.lowercase is True
        assert pipe.tokenizer == "whitespace"
        assert pipe.remove_stopwords is False
        assert pipe.remove_punctuation is False
        assert pipe.stem is False
        assert pipe.lemmatize is False
