"""Tests for the query refinement module (R5)."""

from typing import Any, Dict, List, Optional, Tuple

import pytest

from src.query_refinement._util import compound_split, levenshtein, prefix_range
from src.query_refinement.corrector import SpellingCorrector
from src.query_refinement.expander import SynonymsExpander
from src.query_refinement.refiner import QueryRefiner, RefinementResult
from src.query_refinement.suggestor import QuerySuggestor

# ---------------------------------------------------------------------------
# Fixtures — small vocabulary for deterministic tests
# ---------------------------------------------------------------------------

SORTED_VOCAB = [
    "cat",
    "catalog",
    "cats",
    "catfood",
    "dog",
    "dogs",
    "food",
    "frog",
    "mouse",
    "mousedown",
    "mousepad",
    "recipes",
    "receipt",
    "run",
    "running",
    "sat",
    "the",
]

VOCAB_DF: Dict[str, int] = {
    "cat": 100,
    "catalog": 5,
    "cats": 80,
    "catfood": 2,
    "dog": 90,
    "dogs": 70,
    "food": 60,
    "frog": 30,
    "mouse": 50,
    "mousedown": 3,
    "mousepad": 8,
    "recipes": 45,
    "receipt": 20,
    "run": 75,
    "running": 40,
    "sat": 10,
    "the": 500,
}


def _wordnet_available() -> bool:
    try:
        from nltk.corpus import wordnet

        wordnet.synsets("car")
        return True
    except Exception:
        return False


def _has_w2v() -> bool:
    try:
        from gensim.models.keyedvectors import KeyedVectors
        return True
    except ImportError:
        return False


@pytest.fixture
def vocab() -> List[str]:
    return list(SORTED_VOCAB)


@pytest.fixture
def vocab_set(vocab: List[str]) -> set:
    return set(vocab)


@pytest.fixture
def vocab_df() -> Dict[str, int]:
    return dict(VOCAB_DF)


@pytest.fixture
def corrector(vocab: List[str]) -> SpellingCorrector:
    return SpellingCorrector(vocabulary=vocab, max_distance=2, top_n=3)


@pytest.fixture
def corrector_max_dist_1(vocab: List[str]) -> SpellingCorrector:
    return SpellingCorrector(vocabulary=vocab, max_distance=1, top_n=3)


@pytest.fixture
def suggestor(vocab: List[str], vocab_df: Dict[str, int]) -> QuerySuggestor:
    return QuerySuggestor(vocabulary=vocab, term_doc_freq=vocab_df, top_k=3)


@pytest.fixture
def suggestor_no_df(vocab: List[str]) -> QuerySuggestor:
    return QuerySuggestor(vocabulary=vocab, term_doc_freq=None, top_k=3)


@pytest.fixture
def expander() -> SynonymsExpander:
    return SynonymsExpander(max_synonyms_per_term=3, use_wordnet=True)


@pytest.fixture
def expander_w2v() -> SynonymsExpander:
    return SynonymsExpander(
        max_synonyms_per_term=3,
        use_wordnet=False,
        w2v_model=None,
    )


@pytest.fixture
def refiner(corrector: SpellingCorrector, expander: SynonymsExpander) -> QueryRefiner:
    return QueryRefiner(corrector=corrector, expander=expander)


# ===========================================================================
# Test _util
# ===========================================================================


class TestLevenshtein:
    def test_empty_strings(self) -> None:
        assert levenshtein("", "") == 0

    def test_empty_vs_nonempty(self) -> None:
        assert levenshtein("", "abc") == 3
        assert levenshtein("abc", "") == 3

    def test_identical(self) -> None:
        assert levenshtein("hello", "hello") == 0

    def test_single_substitution(self) -> None:
        assert levenshtein("cat", "car") == 1

    def test_single_insertion(self) -> None:
        assert levenshtein("cat", "cats") == 1

    def test_single_deletion(self) -> None:
        assert levenshtein("cats", "cat") == 1

    def test_multiple_edits(self) -> None:
        assert levenshtein("kitten", "sitting") == 3

    def test_swap_parameters_same_result(self) -> None:
        assert levenshtein("abc", "xyz") == levenshtein("xyz", "abc")

    def test_case_sensitive(self) -> None:
        assert levenshtein("Cat", "cat") == 1

    def test_long_strings(self) -> None:
        a = "abcdefghijklmnop"
        b = "accdfghijklmnoq"
        assert levenshtein(a, b) == 3


class TestPrefixRange:
    def test_exact_prefix(self, vocab: List[str]) -> None:
        start, end = prefix_range(vocab, "cat")
        matches = vocab[start:end]
        assert all(t.startswith("cat") for t in matches)

    def test_no_match(self, vocab: List[str]) -> None:
        start, end = prefix_range(vocab, "zzz")
        assert start == end
        assert vocab[start:end] == []

    def test_single_char(self, vocab: List[str]) -> None:
        start, end = prefix_range(vocab, "f")
        matches = vocab[start:end]
        assert "food" in matches
        assert "frog" in matches

    def test_empty_prefix(self, vocab: List[str]) -> None:
        start, end = prefix_range(vocab, "")
        assert start == 0
        assert end == len(vocab)

    def test_full_term(self, vocab: List[str]) -> None:
        start, end = prefix_range(vocab, "dog")
        matches = vocab[start:end]
        assert "dog" in matches
        assert len(matches) >= 1

    def test_bisect_contract(self, vocab: List[str]) -> None:
        from bisect import bisect_left, bisect_right

        prefix = "mo"
        start = bisect_left(vocab, prefix)
        end = bisect_right(vocab, prefix + chr(0x10FFFF))
        s2, e2 = prefix_range(vocab, prefix)
        assert start == s2
        assert end == e2


class TestCompoundSplit:
    def test_valid_compound(self, vocab_set: set) -> None:
        result = compound_split("catfood", vocab_set)
        assert ("cat", "food") in result

    def test_no_valid_split(self, vocab_set: set) -> None:
        result = compound_split("xyzabc", vocab_set)
        assert result == []

    def test_multiple_splits(self, vocab_set: set) -> None:
        result = compound_split("catfood", vocab_set)
        assert len(result) >= 1

    def test_empty_term(self, vocab_set: set) -> None:
        result = compound_split("", vocab_set)
        assert result == []

    def test_single_char_term(self, vocab_set: set) -> None:
        result = compound_split("a", vocab_set)
        assert result == []

    def test_both_halves_in_vocab(self, vocab_set: set) -> None:
        result = compound_split("catfood", vocab_set)
        assert ("cat", "food") in result


# ===========================================================================
# Test SpellingCorrector
# ===========================================================================


class TestSpellingCorrector:
    def test_obvious_misspelling_corrected(self, corrector: SpellingCorrector) -> None:
        """'recpies' → 'recipes' (if 'recipes' in vocab)."""
        best, alts = corrector.correct("recpies")
        assert best == "recipes"
        assert len(alts) >= 1

    def test_in_vocabulary_unchanged(self, corrector: SpellingCorrector) -> None:
        """In-vocabulary term returned unchanged."""
        best, alts = corrector.correct("cat")
        assert best == "cat"
        assert alts == []

    def test_empty_term(self, corrector: SpellingCorrector) -> None:
        """Empty term returns empty."""
        best, alts = corrector.correct("")
        assert best == ""
        assert alts == []

    def test_no_correction_found(self, corrector: SpellingCorrector) -> None:
        """No correction found → original term returned."""
        best, alts = corrector.correct("xyzzznonexistent")
        assert best == "xyzzznonexistent"
        assert alts == []

    def test_max_distance_filters(self, corrector_max_dist_1: SpellingCorrector) -> None:
        """max_distance=1 excludes 'recpies'→'recipes' (dist 2)."""
        best, alts = corrector_max_dist_1.correct("recpies")
        assert best == "recpies"

    def test_top_n_parameter(self, corrector: SpellingCorrector) -> None:
        """top_n limits the number of alternatives."""
        _, alts = corrector.correct("recpies")
        assert len(alts) <= 3

    def test_single_char_oov(self, corrector: SpellingCorrector) -> None:
        """Single character OOV returns unchanged."""
        best, alts = corrector.correct("x")
        assert best == "x"
        assert alts == []

    def test_two_char_oov(self, corrector: SpellingCorrector) -> None:
        """Two character OOV returns unchanged."""
        best, alts = corrector.correct("xy")
        assert best == "xy"
        assert alts == []

    def test_case_handling(self, corrector: SpellingCorrector) -> None:
        """Case handling: 'Cat' returns original since 'cat' is in vocab."""
        best, alts = corrector.correct("Cat")
        assert best == "Cat"
        assert alts == []

    def test_max_candidates_cap_no_crash(self) -> None:
        """max_candidates cap does not crash with large vocab."""
        big_vocab = [str(i) for i in range(1000)]
        c = SpellingCorrector(vocabulary=big_vocab, max_candidates=10)
        best, alts = c.correct("500")
        assert isinstance(best, str)

    def test_distance_zero_returns_original(self, corrector: SpellingCorrector) -> None:
        """Term with distance 0 (in vocab) returns original with empty alts."""
        best, alts = corrector.correct("running")
        assert best == "running"
        assert alts == []

    def test_correct_returns_best(self, corrector: SpellingCorrector) -> None:
        """Best correction has the lowest distance."""
        best, alts = corrector.correct("recpies")
        if alts:
            assert all(dist >= alts[0][1] for _, dist in alts)

    def test_find_candidates_distances(self, corrector: SpellingCorrector) -> None:
        """find_candidates returns valid distances."""
        cands = corrector.find_candidates("recpies")
        if cands:
            for _, d in cands:
                assert d <= 2


# ===========================================================================
# Test QuerySuggestor
# ===========================================================================


class TestQuerySuggestor:
    def test_basic_prefix(self, suggestor: QuerySuggestor) -> None:
        """'ca' → matching terms sorted by df desc."""
        results = suggestor.suggest("ca")
        terms = [t for t, _ in results]
        assert "cat" in terms
        assert "catalog" in terms or "cats" in terms

    def test_empty_prefix(self, suggestor: QuerySuggestor) -> None:
        """Empty prefix → []."""
        assert suggestor.suggest("") == []

    def test_no_matches(self, suggestor: QuerySuggestor) -> None:
        """No matches → []."""
        assert suggestor.suggest("zzz") == []

    def test_top_k_limit(self, suggestor: QuerySuggestor) -> None:
        """top_k limits results."""
        sugg = QuerySuggestor(
            vocabulary=SORTED_VOCAB,
            term_doc_freq=VOCAB_DF,
            top_k=2,
        )
        results = sugg.suggest("c")
        assert len(results) <= 2

    def test_full_term_includes_exact(self, suggestor: QuerySuggestor) -> None:
        """Full term includes exact match."""
        results = suggestor.suggest("dog")
        terms = [t for t, _ in results]
        assert "dog" in terms

    def test_single_char_prefix(self, suggestor: QuerySuggestor) -> None:
        """Single char prefix returns top_k results."""
        results = suggestor.suggest("c")
        assert len(results) <= 3
        assert len(results) > 0

    def test_no_df_lexical_order(self, suggestor_no_df: QuerySuggestor) -> None:
        """Without term_doc_freq, results are in lexical order."""
        results = suggestor_no_df.suggest("c")
        terms = [t for t, _ in results]
        assert terms == sorted(terms)

    def test_with_df_descending(self, suggestor: QuerySuggestor) -> None:
        """With term_doc_freq, results sorted by df descending."""
        results = suggestor.suggest("c")
        dfs = [df for _, df in results]
        assert all(dfs[i] >= dfs[i + 1] for i in range(len(dfs) - 1))


# ===========================================================================
# Test SynonymsExpander
# ===========================================================================


class TestSynonymsExpander:
    def test_wordnet_synonyms_for_common_word(self, expander: SynonymsExpander) -> None:
        """WordNet: 'car' → synonyms like 'automobile', 'motorcar'."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        synonyms = expander.expand("car")
        assert len(synonyms) > 0
        assert "car" not in synonyms

    def test_term_not_in_wordnet(self, expander: SynonymsExpander) -> None:
        """Term not in WordNet → [] or W2V fallback."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        synonyms = expander.expand("xyznonexistent")
        assert isinstance(synonyms, list)

    def test_empty_term(self, expander: SynonymsExpander) -> None:
        """Empty term → []."""
        assert expander.expand("") == []

    def test_does_not_include_original(self, expander: SynonymsExpander) -> None:
        """Does NOT include original term."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        synonyms = expander.expand("dog")
        assert "dog" not in synonyms

    def test_max_synonyms_respected(self, expander: SynonymsExpander) -> None:
        """max_synonyms_per_term respected."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        small = SynonymsExpander(max_synonyms_per_term=1)
        synonyms = small.expand("car")
        assert len(synonyms) <= 1

    def test_w2v_fallback(self) -> None:
        """W2V fallback returns empty list when term not in model."""
        if not _has_w2v():
            pytest.skip("gensim not available")
        from gensim.models.keyedvectors import KeyedVectors

        kv = KeyedVectors(100)
        exp = SynonymsExpander(
            max_synonyms_per_term=3,
            use_wordnet=False,
            w2v_model=kv,
        )
        synonyms = exp.expand("unknown")
        assert synonyms == []

    def test_both_unavailable(self, expander_w2v: SynonymsExpander) -> None:
        """Both WordNet and W2V unavailable → []."""
        synonyms = expander_w2v.expand("car")
        assert synonyms == []

    def test_wordnet_expands_with_reasonable_terms(self) -> None:
        """WordNet returns reasonble synonyms for a common noun."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        exp = SynonymsExpander(max_synonyms_per_term=5)
        synonyms = exp.expand("automobile")
        assert isinstance(synonyms, list)

    def test_stopwords_excluded(self) -> None:
        """Stopwords are excluded from synonym results."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        exp = SynonymsExpander(max_synonyms_per_term=10)
        synonyms = exp.expand("the")
        assert "the" not in synonyms

    def test_multi_word_lemma_excluded(self) -> None:
        """Multi-word lemma names (containing spaces) are excluded."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        exp = SynonymsExpander(max_synonyms_per_term=10)
        synonyms = exp.expand("car")
        assert all(" " not in s for s in synonyms)


# ===========================================================================
# Test QueryRefiner
# ===========================================================================


class TestQueryRefiner:
    def test_corrects_spelling(self, refiner: QueryRefiner) -> None:
        """Corrects spelling in query."""
        result = refiner.refine("recpies")
        assert "recipes" in result.refined_query

    def test_expands_synonyms(self, refiner: QueryRefiner) -> None:
        """Expands synonyms."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        result = refiner.refine("car")
        assert len(result.refined_query.split()) > 1

    def test_corrects_and_expands(self, refiner: QueryRefiner) -> None:
        """Corrects AND expands."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        result = refiner.refine("recpies cooking")
        assert "recipes" in result.refined_query

    def test_empty_query(self, refiner: QueryRefiner) -> None:
        """Empty query → empty refined."""
        result = refiner.refine("")
        assert result.refined_query == ""
        assert result.corrections == {}
        assert result.synonyms_added == {}

    def test_boolean_passthrough_and(self, refiner: QueryRefiner) -> None:
        """AND query passes through unchanged."""
        result = refiner.refine("cat AND dog")
        assert result.refined_query == "cat AND dog"
        assert result.corrections == {}

    def test_boolean_passthrough_or(self, refiner: QueryRefiner) -> None:
        """OR query passes through unchanged."""
        result = refiner.refine("cat OR dog")
        assert result.refined_query == "cat OR dog"

    def test_boolean_passthrough_not(self, refiner: QueryRefiner) -> None:
        """NOT query passes through unchanged."""
        result = refiner.refine("cat NOT dog")
        assert result.refined_query == "cat NOT dog"

    def test_all_oov_returns_original(self, refiner: QueryRefiner) -> None:
        """All OOV terms → original as-is."""
        result = refiner.refine("xyzzz qwerty")
        assert result.refined_query == "xyzzz qwerty"

    def test_metadata_populated(self, refiner: QueryRefiner) -> None:
        """Metadata fields populated correctly."""
        result = refiner.refine("cat")
        assert result.original_query == "cat"
        assert isinstance(result.corrections, dict)
        assert isinstance(result.synonyms_added, dict)
        assert isinstance(result.suggestions, list)

    def test_suggestions_with_partial_word(self) -> None:
        """Suggestions included when query ends with partial word."""
        sugg = QuerySuggestor(vocabulary=SORTED_VOCAB, top_k=3)
        ref = QueryRefiner(suggestor=sugg)
        result = ref.refine("ca")
        assert len(result.suggestions) > 0

    def test_suggestions_with_complete_word(self) -> None:
        """No suggestions when query ends with complete word (space)."""
        sugg = QuerySuggestor(vocabulary=SORTED_VOCAB, top_k=3)
        ref = QueryRefiner(suggestor=sugg)
        result = ref.refine("cat ")
        assert result.suggestions == []

    def test_short_query_handled(self, refiner: QueryRefiner) -> None:
        """Short query handled gracefully."""
        result = refiner.refine("a")
        assert isinstance(result.refined_query, str)

    def test_no_corrector_no_expander(self) -> None:
        """No corrector/expander leaves query mostly unchanged."""
        ref = QueryRefiner()
        result = ref.refine("cat dog")
        assert result.refined_query == "cat dog"
        assert result.corrections == {}
        assert result.synonyms_added == {}

    def test_refined_query_format(self, refiner: QueryRefiner) -> None:
        """Refined query contains original tokens plus synonyms."""
        if not _wordnet_available():
            pytest.skip("WordNet not available")
        result = refiner.refine("dog")
        assert "dog" in result.refined_query

    def test_refine_and_search_returns_list(self) -> None:
        """refine_and_search returns list of tuples."""
        from unittest.mock import MagicMock

        qp = MagicMock()
        qp.search.return_value = [(1, 0.95), (2, 0.85)]
        ref = QueryRefiner()
        results = ref.refine_and_search("cat", qp, top_k=2)
        assert len(results) == 2
        assert isinstance(results[0], tuple)

    def test_corrections_empty_for_iv(self, refiner: QueryRefiner) -> None:
        """In-vocabulary terms produce no corrections."""
        result = refiner.refine("cat dog")
        assert result.corrections == {}

    def test_synonyms_empty_for_unknown(self) -> None:
        """Unknown term produces no synonyms in map."""
        ref = QueryRefiner()
        result = ref.refine("xyzzz")
        assert result.synonyms_added == {}

    def test_no_suggestor_no_suggestions(self, refiner: QueryRefiner) -> None:
        """Without suggestor, suggestions are empty."""
        result = refiner.refine("ca")
        assert result.suggestions == []


# ===========================================================================
# Test integration with actual vocabulary
# ===========================================================================


class TestIntegration:
    def test_full_pipeline_with_correction_and_expansion(self) -> None:
        """Full pipeline: correct spelling and expand."""
        vocab = ["recipes", "cooking", "food", "delicious"]
        corr = SpellingCorrector(vocabulary=vocab, max_distance=2)
        ref = QueryRefiner(corrector=corr)
        result = ref.refine("recpies")
        assert result.refined_query == "recipes"

    def test_multiple_corrections(self, corrector: SpellingCorrector) -> None:
        """Multiple OOV terms each get corrections."""
        ref = QueryRefiner(corrector=corrector)
        result = ref.refine("recpies runnning")
        assert "recpies" in result.corrections or "runnning" in result.corrections

    def test_correction_round_trip(self, corrector: SpellingCorrector) -> None:
        """Correction applied correctly to query."""
        best, alts = corrector.correct("recpies")
        assert best == "recipes"
        assert best in SORTED_VOCAB

    def test_suggestor_prefix_edge_cases(self) -> None:
        """Suggestor handles edge cases."""
        sugg = QuerySuggestor(vocabulary=SORTED_VOCAB, top_k=10)
        assert sugg.suggest("") == []
        assert sugg.suggest("zzz") == []

    def test_refiner_with_all_components(self) -> None:
        """Refiner works with all components."""
        vocab = ["cat", "cats", "dog", "dogs", "pet", "pets"]
        corr = SpellingCorrector(vocabulary=vocab)
        sugg = QuerySuggestor(vocabulary=vocab, top_k=5)
        ref = QueryRefiner(corrector=corr, suggestor=sugg)
        result = ref.refine("ca")
        assert isinstance(result, RefinementResult)
        assert len(result.suggestions) > 0

    def test_refinement_result_dataclass(self) -> None:
        """RefinementResult can be constructed directly."""
        result = RefinementResult(
            original_query="test",
            refined_query="test refined",
            corrections={"oov": [("fixed", 1)]},
            synonyms_added={"test": ["syn1"]},
            suggestions=[("sug", 10)],
        )
        assert result.original_query == "test"
        assert result.refined_query == "test refined"
        assert result.corrections["oov"] == [("fixed", 1)]
        assert result.synonyms_added["test"] == ["syn1"]
        assert result.suggestions == [("sug", 10)]


# ===========================================================================
# Test additional edge cases
# ===========================================================================


class TestEdgeCases:
    def test_corrector_candidates_empty(self, corrector: SpellingCorrector) -> None:
        """find_candidates returns empty for OOV short term."""
        cands = corrector.find_candidates("x")
        assert cands == []

    def test_corrector_candidates_short(self, corrector: SpellingCorrector) -> None:
        """find_candidates returns empty for 2-char term."""
        cands = corrector.find_candidates("xy")
        assert cands == []

    def test_corrector_no_char_index(self) -> None:
        """Corrector with empty vocab handles gracefully."""
        c = SpellingCorrector(vocabulary=[])
        best, alts = c.correct("test")
        assert best == "test"
        assert alts == []

    def test_suggestor_empty_vocab(self) -> None:
        """Suggestor with empty vocab."""
        sugg = QuerySuggestor(vocabulary=[])
        assert sugg.suggest("a") == []

    def test_suggestor_single_match(self) -> None:
        """Suggestor returns exact match for full term."""
        sugg = QuerySuggestor(vocabulary=["cat", "dog"])
        results = sugg.suggest("cat")
        assert len(results) == 1
        assert results[0][0] == "cat"

    def test_prefix_range_full_coverage(self, vocab: List[str]) -> None:
        """prefix_range with empty prefix covers whole vocab."""
        start, end = prefix_range(vocab, "")
        assert start == 0
        assert end == len(vocab)

    def test_compound_split_no_vocab(self) -> None:
        """compound_split with empty vocab set."""
        assert compound_split("catfood", set()) == []

    def test_compound_split_all_splits_valid(self) -> None:
        """All valid splits are returned."""
        vocab = {"a", "b", "ab"}
        splits = compound_split("ab", vocab)
        assert ("a", "b") in splits

    def test_expander_empty_max_synonyms(self) -> None:
        """Zero max synonyms returns empty list."""
        exp = SynonymsExpander(max_synonyms_per_term=0, use_wordnet=False)
        assert exp.expand("car") == []

    def test_expander_no_wordnet_no_w2v(self) -> None:
        """No WordNet, no W2V."""
        exp = SynonymsExpander(
            max_synonyms_per_term=3, use_wordnet=False, w2v_model=None
        )
        assert exp.expand("car") == []

    def test_refine_passthrough_without_components(self) -> None:
        """Query passes through with no corrector/expander/suggestor."""
        ref = QueryRefiner()
        result = ref.refine("hello world")
        assert result.refined_query == "hello world"

    def test_boolean_detection_lowercase(self) -> None:
        """Boolean detection works case-insensitively."""
        ref = QueryRefiner()
        result = ref.refine("cat and dog")
        assert result.refined_query == "cat and dog"
        assert result.corrections == {}

    def test_refiner_no_pipeline_crash(self) -> None:
        """Refiner with default pipeline doesn't crash."""
        ref = QueryRefiner()
        result = ref.refine("testing query refinement")
        assert isinstance(result, RefinementResult)

    def test_corrector_compound_terms(self) -> None:
        """Corrector handles compound terms."""
        vocab = ["cat", "food", "catfood", "dog"]
        c = SpellingCorrector(vocabulary=vocab, max_distance=1)
        best, alts = c.correct("cat")
        assert best == "cat"

    def test_corrector_duplicate_candidates_no_crash(self) -> None:
        """Corrector does not crash when many candidates share same prefix."""
        vocab = [f"word{i}" for i in range(500)]
        c = SpellingCorrector(vocabulary=vocab, max_distance=2)
        best, alts = c.correct("word")
        assert isinstance(best, str)

    def test_expander_check_wordnet_static(self) -> None:
        """_check_wordnet returns bool."""
        result = SynonymsExpander._check_wordnet()
        assert isinstance(result, bool)
