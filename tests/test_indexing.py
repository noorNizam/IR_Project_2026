"""Tests for the indexing module (R3 — Inverted Index)."""

import math
import os
import tempfile
from typing import Callable, Iterator, List, Optional, Tuple

import pytest

from src.indexing import (
    BooleanRetrieval,
    CompressionCodec,
    DeltaCodec,
    DocIdMapping,
    GammaCodec,
    InvertedIndex,
    PositionalIndex,
    VariableByteCodec,
    gaps_from_postings,
    load_index,
    postings_from_gaps,
    save_index,
)
from src.preprocessing import PreprocessingPipeline, nltk_pipeline

# ---------------------------------------------------------------------------
# Test corpora
# ---------------------------------------------------------------------------

SHORT_CORPUS = [
    "the cat sat on the mat",
    "the dog played in the yard",
    "cats and dogs are pets",
    "the mat was dirty",
    "birds flew over the yard",
]

SINGLE_DOC_CORPUS = [
    "the cat sat on the mat",
]

# Document IDs for the corpus
DOC_IDS = [f"doc{i}" for i in range(len(SHORT_CORPUS))]
SINGLE_DOC_ID = ["doc0"]


# ---------------------------------------------------------------------------
# Helper: build an InvertedIndex from a corpus list
# ---------------------------------------------------------------------------

def _build_index(
    corpus: List[str],
    doc_ids: Optional[List[str]] = None,
    pipeline: Optional[Callable[[str], List[str]]] = None,
) -> InvertedIndex:
    """Build and return an InvertedIndex from a list of texts.

    If *pipeline* is a :class:`PreprocessingPipeline` instance its
    ``.process`` method is used; otherwise it is assumed to be a
    callable (or None for the default tokeniser).
    """
    if doc_ids is None:
        doc_ids = [f"doc{i}" for i in range(len(corpus))]
    docs_iter: List[Tuple[str, str]] = list(zip(doc_ids, corpus))
    actual_pipeline = pipeline.process if hasattr(pipeline, "process") else pipeline
    index = InvertedIndex(pipeline=actual_pipeline)
    index.fit(iter(docs_iter))
    return index


def _build_positional_index(
    corpus: List[str],
    doc_ids: Optional[List[str]] = None,
    pipeline: Optional[Callable[[str], List[str]]] = None,
) -> PositionalIndex:
    """Build and return a PositionalIndex from a list of texts.

    If *pipeline* is a :class:`PreprocessingPipeline` instance its
    ``.process`` method is used; otherwise it is assumed to be a
    callable (or None for the default tokeniser).
    """
    if doc_ids is None:
        doc_ids = [f"doc{i}" for i in range(len(corpus))]
    docs_iter: List[Tuple[str, str]] = list(zip(doc_ids, corpus))
    actual_pipeline = pipeline.process if hasattr(pipeline, "process") else pipeline
    pidx = PositionalIndex(pipeline=actual_pipeline)
    pidx.fit(iter(docs_iter))
    return pidx


# ===================================================================
# TestInvertedIndex
# ===================================================================


class TestInvertedIndex:
    """Tests for InvertedIndex (basic build and access)."""

    def test_build_small_corpus(self) -> None:
        """Basic index on SHORT_CORPUS."""
        index = _build_index(SHORT_CORPUS)
        assert len(index) > 0
        assert index.doc_count == len(SHORT_CORPUS)

    def test_get_postings(self) -> None:
        """Correct posting lists per term."""
        index = _build_index(SHORT_CORPUS)
        # "the" appears in docs 0, 1, 3 with default pipeline (stopwords removed)
        # With default pipeline, "the" is a stopword and should be removed.
        # Let's use the bm25 pipeline (no stopword removal) to test postings.
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        postings_the = index.get_postings("the")
        assert 0 in postings_the
        assert 1 in postings_the
        assert 3 in postings_the
        # "cat" appears in doc 0 only
        postings_cat = index.get_postings("cat")
        assert postings_cat == [0]

    def test_doc_frequency(self) -> None:
        """df counts are correct."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        # "the" appears in docs 0, 1, 3 (and also doc 4? "over the yard" — yes "the" in doc 4 too)
        # Actually doc 4: "birds flew over the yard" — "the" is in doc 4 as well.
        # With nltk_pipeline: "the" appears in docs 0, 1, 3, 4
        df_the = index.doc_frequency("the")
        assert df_the >= 3
        # "mat" appears in docs 0, 3
        assert index.doc_frequency("mat") == 2
        # OOV term
        assert index.doc_frequency("xyznonexistent") == 0

    def test_vocabulary(self) -> None:
        """Expected terms present."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        vocab = index.vocabulary
        assert "cat" in vocab
        assert "dog" in vocab  # from doc 1 "the dog played in the yard"
        assert "birds" in vocab
        assert len(vocab) > 0
        # Vocabulary should be sorted
        assert vocab == sorted(vocab)

    def test_empty_corpus(self) -> None:
        """Empty corpus raises ValueError."""
        index = InvertedIndex()
        with pytest.raises(ValueError, match="Empty corpus"):
            index.fit(iter([]))

    def test_single_doc(self) -> None:
        """Single document edge case."""
        index = _build_index(SINGLE_DOC_CORPUS)
        assert index.doc_count == 1
        assert len(index) > 0

    def test_term_frequency(self) -> None:
        """Per-document term frequency."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        # "the" appears twice in doc 0 ("the cat sat on the mat")
        tf = index.term_frequency("the", 0)
        assert tf == 2
        # "the" appears twice in doc 1 ("the dog played in the yard")
        tf1 = index.term_frequency("the", 1)
        assert tf1 == 2
        # OOV term
        assert index.term_frequency("xyznonexistent", 0) == 0

    def test_getitem(self) -> None:
        """__getitem__ returns posting list."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        plist = index["cat"]
        assert plist == [0]

    def test_contains(self) -> None:
        """__contains__ works."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        assert "cat" in index
        assert "xyznonexistent" not in index

    def test_len_equals_vocab_size(self) -> None:
        """__len__ returns number of terms."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        assert len(index) == len(index.vocabulary)

    def test_avgdl(self) -> None:
        """Average document length is computed correctly."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        # Total tokens: sum of len(doc.split()) for each doc
        expected_avg = sum(len(d.lower().split()) for d in SHORT_CORPUS) / len(SHORT_CORPUS)
        assert math.isclose(index.avgdl, expected_avg, rel_tol=1e-6)

    def test_not_fitted_raises(self) -> None:
        """Accessing properties before fit raises ValueError."""
        index = InvertedIndex()
        with pytest.raises(ValueError, match="not fitted"):
            _ = index.doc_count  # noqa
        with pytest.raises(ValueError, match="not fitted"):
            _ = index.vocabulary  # noqa
        with pytest.raises(ValueError, match="not fitted"):
            index.get_postings("cat")


# ===================================================================
# TestDocIdMapping
# ===================================================================


class TestDocIdMapping:
    """Tests for DocIdMapping."""

    def test_doc_id_mapping(self) -> None:
        """Round-trip string ↔ int."""
        mapping = DocIdMapping(["a", "b", "c"])
        assert mapping.to_internal("a") == 0
        assert mapping.to_internal("b") == 1
        assert mapping.to_internal("c") == 2
        assert mapping.to_external(0) == "a"
        assert mapping.to_external(1) == "b"
        assert mapping.to_external(2) == "c"
        assert len(mapping) == 3

    def test_doc_id_mapping_unknown(self) -> None:
        """KeyError on unknown string ID."""
        mapping = DocIdMapping(["a"])
        with pytest.raises(KeyError, match="Unknown"):
            mapping.to_internal("unknown")

    def test_doc_id_mapping_unknown_internal(self) -> None:
        """KeyError on unknown internal ID."""
        mapping = DocIdMapping(["a"])
        with pytest.raises(KeyError, match="Unknown"):
            mapping.to_external(99)

    def test_get_or_create(self) -> None:
        """get_or_create creates new IDs on the fly."""
        mapping = DocIdMapping()
        assert mapping.get_or_create("a") == 0
        assert mapping.get_or_create("b") == 1
        assert mapping.get_or_create("a") == 0  # returns existing

    def test_empty_mapping(self) -> None:
        """Empty mapping has len 0."""
        mapping = DocIdMapping()
        assert len(mapping) == 0

    def test_contains(self) -> None:
        """__contains__ works."""
        mapping = DocIdMapping(["a"])
        assert "a" in mapping
        assert "b" not in mapping

    def test_iter_external(self) -> None:
        """iter_external yields IDs in internal order."""
        mapping = DocIdMapping(["z", "y", "x"])
        assert list(mapping.iter_external()) == ["z", "y", "x"]

    def test_save_load_mapping(self) -> None:
        """DocIdMapping round-trip via save/load."""
        mapping = DocIdMapping(["doc1", "doc2", "doc3"])
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".jsonl") as f:
            tmppath = f.name
        try:
            mapping.save(tmppath)
            loaded = DocIdMapping.load(tmppath)
            assert len(loaded) == 3
            assert loaded.to_internal("doc1") == 0
            assert loaded.to_external(2) == "doc3"
        finally:
            os.unlink(tmppath)


# ===================================================================
# TestCompression
# ===================================================================


class TestVariableByteCodec:
    """Tests for Variable Byte codec."""

    @pytest.fixture
    def codec(self) -> VariableByteCodec:
        return VariableByteCodec()

    def test_vb_encode_decode(self, codec: VariableByteCodec) -> None:
        """Round-trip with various gap lists."""
        gaps = [5, 3, 10, 1, 100, 255, 256, 65535]
        encoded = codec.encode(gaps)
        decoded = codec.decode(encoded)
        assert decoded == gaps

    def test_vb_single_value(self, codec: VariableByteCodec) -> None:
        """Single gap value round-trip."""
        gaps = [42]
        assert codec.decode(codec.encode(gaps)) == gaps

    def test_vb_large_values(self, codec: VariableByteCodec) -> None:
        """Large gaps work correctly."""
        gaps = [1000000, 5000000]
        assert codec.decode(codec.encode(gaps)) == gaps


class TestGammaCodec:
    """Tests for Gamma codec."""

    @pytest.fixture
    def codec(self) -> GammaCodec:
        return GammaCodec()

    def test_gamma_encode_decode(self, codec: GammaCodec) -> None:
        """Round-trip with various gap lists."""
        gaps = [5, 3, 10, 1, 100, 255]
        encoded = codec.encode(gaps)
        decoded = codec.decode(encoded)
        assert decoded == gaps

    def test_gamma_single_value(self, codec: GammaCodec) -> None:
        """Single gap value round-trip."""
        gaps = [1]
        assert codec.decode(codec.encode(gaps)) == gaps

    def test_gamma_sequence(self, codec: GammaCodec) -> None:
        """Consecutive small gaps."""
        gaps = [1, 2, 3, 4, 5]
        assert codec.decode(codec.encode(gaps)) == gaps


class TestDeltaCodec:
    """Tests for Delta codec."""

    @pytest.fixture
    def codec(self) -> DeltaCodec:
        return DeltaCodec()

    def test_delta_encode_decode(self, codec: DeltaCodec) -> None:
        """Round-trip with various gap lists."""
        gaps = [5, 3, 10, 1, 100, 255]
        encoded = codec.encode(gaps)
        decoded = codec.decode(encoded)
        assert decoded == gaps

    def test_delta_single_value(self, codec: DeltaCodec) -> None:
        """Single gap value round-trip."""
        gaps = [42]
        assert codec.decode(codec.encode(gaps)) == gaps

    def test_delta_large_values(self, codec: DeltaCodec) -> None:
        """Large gaps work correctly."""
        gaps = [1000, 5000, 100000]
        assert codec.decode(codec.encode(gaps)) == gaps


class TestGapConversion:
    """Tests for gap conversion utilities."""

    def test_gaps_roundtrip(self) -> None:
        """postings→gaps→postings round-trip."""
        postings = [0, 5, 10, 15]
        gaps = gaps_from_postings(postings)
        assert gaps == [1, 5, 5, 5]
        restored = postings_from_gaps(gaps)
        assert restored == postings

    def test_gaps_single_posting(self) -> None:
        """Single item round-trip."""
        assert postings_from_gaps(gaps_from_postings([3])) == [3]

    def test_gaps_empty(self) -> None:
        """Empty list round-trip."""
        assert gaps_from_postings([]) == []
        assert postings_from_gaps([]) == []

    def test_compression_edge_cases(self) -> None:
        """Empty list, single item for all codecs."""
        for codec in [VariableByteCodec(), GammaCodec(), DeltaCodec()]:
            # Empty list
            assert codec.encode([]) == b""
            assert codec.decode(b"") == []
            # Single item
            assert codec.decode(codec.encode([1])) == [1]


# ===================================================================
# TestSerialization
# ===================================================================


class TestSerialization:
    """Tests for save/load index."""

    def _build_index_for_serialization(self) -> InvertedIndex:
        pipe = nltk_pipeline()
        return _build_index(SHORT_CORPUS, pipeline=pipe)

    def _roundtrip(self, codec: Optional[CompressionCodec]) -> InvertedIndex:
        index = self._build_index_for_serialization()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
            tmppath = f.name
        try:
            save_index(index, tmppath, codec=codec)
            loaded = load_index(tmppath)
            return loaded
        finally:
            for p in [tmppath, tmppath + ".docmap"]:
                if os.path.exists(p):
                    os.unlink(p)

    def test_save_load_index(self) -> None:
        """Disk round-trip without compression."""
        index = self._roundtrip(codec=None)
        assert index.doc_count == len(SHORT_CORPUS)
        assert "cat" in index
        assert index.get_postings("cat") == [0]

    def test_save_load_index_vb(self) -> None:
        """Disk round-trip with Variable Byte compression."""
        index = self._roundtrip(codec=VariableByteCodec())
        assert index.doc_count == len(SHORT_CORPUS)
        assert "mat" in index
        assert index.doc_frequency("mat") == 2

    def test_save_load_index_gamma(self) -> None:
        """Disk round-trip with Gamma compression."""
        index = self._roundtrip(codec=GammaCodec())
        assert index.doc_count == len(SHORT_CORPUS)
        assert "birds" in index

    def test_save_load_index_delta(self) -> None:
        """Disk round-trip with Delta compression."""
        index = self._roundtrip(codec=DeltaCodec())
        assert index.doc_count == len(SHORT_CORPUS)
        assert "dog" in index or "dogs" in index  # depends on pipeline

    def test_save_load_mapping(self) -> None:
        """DocIdMapping saved alongside index is reloaded."""
        index = self._roundtrip(codec=None)
        mapping = index.doc_id_mapping
        assert len(mapping) == len(SHORT_CORPUS)
        assert mapping.to_external(0).startswith("doc")

    def test_save_load_tf_roundtrip(self) -> None:
        """Term frequencies are preserved after save/load."""
        original = self._build_index_for_serialization()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
            tmppath = f.name
        try:
            save_index(original, tmppath, codec=VariableByteCodec())
            loaded = load_index(tmppath)
            for term in original.vocabulary:
                for doc_id in original.get_postings(term):
                    orig_tf = original.term_frequency(term, doc_id)
                    load_tf = loaded.term_frequency(term, doc_id)
                    assert orig_tf == load_tf, (
                        f"TF mismatch for {term!r} / doc {doc_id}: "
                        f"{orig_tf} vs {load_tf}"
                    )
        finally:
            for p in [tmppath, tmppath + ".docmap"]:
                if os.path.exists(p):
                    os.unlink(p)

    def test_save_load_doc_lengths(self) -> None:
        """Per-document lengths are preserved after save/load."""
        original = self._build_index_for_serialization()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
            tmppath = f.name
        try:
            save_index(original, tmppath, codec=None)
            loaded = load_index(tmppath)
            assert loaded.doc_lengths == original.doc_lengths
            assert len(loaded.doc_lengths) == original.doc_count
        finally:
            for p in [tmppath, tmppath + ".docmap"]:
                if os.path.exists(p):
                    os.unlink(p)


# ===================================================================
# TestBooleanRetrieval
# ===================================================================


class TestBooleanRetrieval:
    """Tests for boolean retrieval."""

    def _make_retriever(self) -> BooleanRetrieval:
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe)
        return BooleanRetrieval(index)

    def test_boolean_and(self) -> None:
        """'cat AND mat' returns doc 0."""
        retriever = self._make_retriever()
        result = retriever.evaluate("cat AND mat")
        assert result == [0]

    def test_boolean_or(self) -> None:
        """'cat OR dogs' returns docs containing either."""
        retriever = self._make_retriever()
        result = retriever.evaluate("cat OR dogs")
        assert 0 in result  # doc 0 has "cat"
        assert 2 in result  # doc 2 has "dogs"

    def test_boolean_not(self) -> None:
        """'cat AND NOT dog' works."""
        retriever = self._make_retriever()
        result = retriever.evaluate("cat AND NOT dog")
        assert result == [0]  # doc 0 has "cat", not "dog"
        # doc 2 has "cats" and "dogs" (different tokens with whitespace tokenizer)

    def test_boolean_complex(self) -> None:
        """Parenthesized '(cat OR dog) AND yard'."""
        retriever = self._make_retriever()
        result = retriever.evaluate("(cat OR dog) AND yard")
        # doc 0: cat, yard? "the cat sat on the mat" — NO yard
        # doc 1: "the dog played in the yard" — has dog AND yard
        # doc 2: "cats and dogs are pets" — has dogs but NOT yard
        # So only doc 1 should match (if dog matches from "dog" in doc1)
        # Actually doc1 has "dog", and "yard"
        # With bm25 pipeline: "dog" and "yard" are separate tokens
        assert result == [1]

    def test_boolean_empty_result(self) -> None:
        """Non-existent terms return empty result."""
        retriever = self._make_retriever()
        result = retriever.evaluate("xyznonexistent AND cat")
        assert result == []

    def test_boolean_all_docs_or(self) -> None:
        """'cat OR dog OR birds OR mat OR yard OR cats OR dogs OR pets' returns all docs."""
        retriever = self._make_retriever()
        result = retriever.evaluate("cat OR dog OR birds OR mat OR yard OR cats OR dogs OR pets")
        # Every doc should contain at least one of these terms
        assert len(result) == len(SHORT_CORPUS)

    def test_boolean_single_term(self) -> None:
        """Single term query works."""
        retriever = self._make_retriever()
        result = retriever.evaluate("cat")
        assert result == [0]

    def test_boolean_empty_query(self) -> None:
        """Empty query returns empty list."""
        retriever = self._make_retriever()
        result = retriever.evaluate("")
        assert result == []

    def test_boolean_not_only(self) -> None:
        """'NOT cat' returns all docs except those with 'cat'."""
        retriever = self._make_retriever()
        result = retriever.evaluate("NOT cat")
        assert 0 not in result
        assert len(result) == len(SHORT_CORPUS) - 1


# ===================================================================
# TestPositionalIndex
# ===================================================================


class TestPositionalIndex:
    """Tests for PositionalIndex."""

    def test_positional_index(self) -> None:
        """Correct positions per term per doc."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        # "the" in doc 0 at positions 0 and 4 ("the cat sat on the mat")
        positions = pidx.get_positions("the", 0)
        assert positions == [0, 4]
        # "cat" in doc 0 at position 1
        assert pidx.get_positions("cat", 0) == [1]
        # "yard" in doc 1 at position 5 (0-indexed: the dog played in the yard)
        assert pidx.get_positions("yard", 1) == [5]
        # Unknown term
        assert pidx.get_positions("xyznonexistent", 0) == []

    def test_positional_index_get_postings(self) -> None:
        """get_postings returns doc IDs for a term."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        postings = pidx.get_postings("the")
        assert 0 in postings
        assert 1 in postings
        assert 3 in postings

    def test_positional_index_vocabulary(self) -> None:
        """Vocabulary contains expected terms."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        vocab = pidx.vocabulary
        assert "cat" in vocab
        assert len(vocab) > 0
        assert vocab == sorted(vocab)

    def test_positional_index_len(self) -> None:
        """__len__ returns vocabulary size."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        assert len(pidx) == len(pidx.vocabulary)

    def test_positional_index_contains(self) -> None:
        """__contains__ works."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        assert "cat" in pidx
        assert "xyznonexistent" not in pidx

    def test_positional_index_empty_corpus(self) -> None:
        """Empty corpus raises ValueError."""
        pidx = PositionalIndex()
        with pytest.raises(ValueError, match="Empty corpus"):
            pidx.fit(iter([]))

    def test_positional_index_single_doc(self) -> None:
        """Single document edge case."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SINGLE_DOC_CORPUS, pipeline=pipe)
        assert pidx.doc_count == 1
        assert len(pidx) > 0
        # "the" appears at positions 0 and 4
        assert pidx.get_positions("the", 0) == [0, 4]

    def test_positional_index_not_fitted_raises(self) -> None:
        """Access before fit raises ValueError."""
        pidx = PositionalIndex()
        with pytest.raises(ValueError, match="not fitted"):
            pidx.get_positions("cat", 0)
        with pytest.raises(ValueError, match="not fitted"):
            _ = pidx.vocabulary

    def test_positional_index_doc_count(self) -> None:
        """doc_count property is correct."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        assert pidx.doc_count == len(SHORT_CORPUS)

    def test_positional_index_doc_id_mapping(self) -> None:
        """doc_id_mapping is accessible after fit."""
        pipe = nltk_pipeline()
        pidx = _build_positional_index(SHORT_CORPUS, pipeline=pipe)
        mapping = pidx.doc_id_mapping
        assert len(mapping) == len(SHORT_CORPUS)


# ===================================================================
# Test build with preprocessing pipeline
# ===================================================================


class TestBuildWithPipeline:
    """Tests for building indices with PreprocessingPipeline."""

    def test_build_with_nltk_pipeline(self) -> None:
        """Use PreprocessingPipeline for tokenization."""
        pipe = nltk_pipeline()
        # With default pipeline, stopwords like "the" are removed and stemming applied
        docs_iter = list(zip(DOC_IDS, SHORT_CORPUS))
        index = InvertedIndex()
        index.fit(iter(docs_iter), pipeline=pipe.process)
        assert index.doc_count == len(SHORT_CORPUS)
        # "the" should be removed as stopword
        assert "the" not in index
        # "cat" should survive
        assert "cat" in index
        # "mat" should be stemmed to something or survive
        assert "mat" in index

    def test_build_with_nltk_pipeline(self) -> None:
        """BM25 pipeline matches lower().split() behavior."""
        pipe = nltk_pipeline()
        index = _build_index(SHORT_CORPUS, pipeline=pipe.process)
        # With whitespace tokenizer, "the" survives
        assert "the" in index
        # All tokens lowercased
        assert "The" not in index  # no capitalised tokens

    def test_build_with_pipeline_and_mapping(self) -> None:
        """Build index with existing DocIdMapping."""
        pipe = nltk_pipeline()
        mapping = DocIdMapping(DOC_IDS)
        docs_iter = list(zip(DOC_IDS, SHORT_CORPUS))
        index = InvertedIndex()
        index.fit(iter(docs_iter), pipeline=pipe.process, doc_id_mapping=mapping)
        assert index.doc_count == len(SHORT_CORPUS)
        # Mapping should be the same object
        assert index.doc_id_mapping is mapping

    def test_build_positional_with_pipeline(self) -> None:
        """PositionalIndex with preprocessing pipeline."""
        pipe = nltk_pipeline()
        docs_iter = list(zip(DOC_IDS, SHORT_CORPUS))
        pidx = PositionalIndex()
        pidx.fit(iter(docs_iter), pipeline=pipe.process)
        assert pidx.doc_count == len(SHORT_CORPUS)
        # "the" is a stopword, should be removed
        assert "the" not in pidx
        # "cat" should still be present
        assert "cat" in pidx


# ===================================================================
# Test set operations (merge algorithms)
# ===================================================================


class TestSetOperations:
    """Tests for two-pointer merge operations used by BooleanRetrieval."""

    def test_intersect(self) -> None:
        """_intersect finds common elements."""
        a = [0, 2, 4, 6]
        b = [1, 2, 3, 4, 5]
        result = BooleanRetrieval._intersect(a, b)
        assert result == [2, 4]

    def test_intersect_empty(self) -> None:
        """_intersect with empty list."""
        assert BooleanRetrieval._intersect([], [1, 2, 3]) == []
        assert BooleanRetrieval._intersect([1, 2, 3], []) == []

    def test_intersect_no_overlap(self) -> None:
        """_intersect with no common elements."""
        assert BooleanRetrieval._intersect([0, 1], [2, 3]) == []

    def test_union(self) -> None:
        """_union merges two sorted lists."""
        a = [0, 2, 4]
        b = [1, 3, 5]
        result = BooleanRetrieval._union(a, b)
        assert result == [0, 1, 2, 3, 4, 5]

    def test_union_with_duplicates(self) -> None:
        """_union handles duplicates correctly."""
        a = [0, 1, 2]
        b = [1, 2, 3]
        result = BooleanRetrieval._union(a, b)
        assert result == [0, 1, 2, 3]

    def test_union_empty(self) -> None:
        """_union with empty list."""
        assert BooleanRetrieval._union([], [1, 2]) == [1, 2]
        assert BooleanRetrieval._union([1, 2], []) == [1, 2]

    def test_difference(self) -> None:
        """_difference finds elements in a not in b."""
        a = [0, 1, 2, 3, 4]
        b = [1, 3]
        result = BooleanRetrieval._difference(a, b)
        assert result == [0, 2, 4]

    def test_difference_no_overlap(self) -> None:
        """_difference when no elements removed."""
        assert BooleanRetrieval._difference([0, 1], [2, 3]) == [0, 1]

    def test_difference_all_removed(self) -> None:
        """_difference when all elements removed."""
        assert BooleanRetrieval._difference([0, 1], [0, 1]) == []

    def test_difference_empty(self) -> None:
        """_difference with empty lists."""
        assert BooleanRetrieval._difference([], [1, 2]) == []
        assert BooleanRetrieval._difference([1, 2], []) == [1, 2]
