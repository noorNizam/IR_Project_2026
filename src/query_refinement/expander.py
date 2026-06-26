"""Synonym expansion via WordNet with Word2Vec fallback.

The :class:`SynonymsExpander` retrieves synonyms for a given term,
using WordNet synsets as the primary source and falling back to
Word2Vec ``most_similar`` when WordNet yields insufficient results.
"""

from typing import List, Optional, Set

from nltk.stem import WordNetLemmatizer


class SynonymsExpander:
    """Synonym expansion via WordNet, with Word2Vec fallback.

    Parameters
    ----------
    max_synonyms_per_term : int, default=3
        Maximum number of synonyms to return per term.
    min_similarity : float, default=0.6
        Minimum cosine similarity threshold for W2V fallback.
    use_wordnet : bool, default=True
        Whether to attempt WordNet-based expansion.
    w2v_model : Optional[KeyedVectors], optional
        Gensim ``KeyedVectors`` from ``Word2VecEncoder._model.wv``.
    """

    def __init__(
        self,
        max_synonyms_per_term: int = 3,
        min_similarity: float = 0.6,
        use_wordnet: bool = True,
        w2v_model: object = None,
    ) -> None:
        self._max_synonyms = max_synonyms_per_term
        self._min_similarity = min_similarity
        self._use_wordnet = use_wordnet
        self._w2v_model = w2v_model
        self._lemmatizer = WordNetLemmatizer()
        self._wordnet_available = self._check_wordnet()

    @staticmethod
    def _check_wordnet() -> bool:
        """Check whether NLTK WordNet is available.

        Returns
        -------
        bool
            ``True`` if WordNet can be imported successfully.
        """
        try:
            from nltk.corpus import wordnet

            wordnet.synsets("car")
            return True
        except Exception:
            return False

    def expand(self, term: str) -> List[str]:
        """Return synonym list (not including *term*).

        Tier 1: WordNet synsets (lemmatize term → synsets → lemma_names).
        Tier 2: W2V ``most_similar`` (if Tier 1 yields < 1 synonym and
        *w2v_model* is available).

        Parameters
        ----------
        term : str
            The term to expand.

        Returns
        -------
        List[str]
            List of synonyms, deduplicated and excluding *term*.
            Empty if no synonyms found.
        """
        if not term:
            return []

        synonyms: List[str] = []

        if self._use_wordnet and self._wordnet_available:
            synonyms = self._expand_wordnet(term)

        if len(synonyms) < 1 and self._w2v_model is not None:
            synonyms = self._expand_w2v(term)

        seen: Set[str] = set()
        result: List[str] = []
        for s in synonyms:
            if s not in seen and s != term:
                seen.add(s)
                result.append(s)
        return result[: self._max_synonyms]

    def _expand_wordnet(self, term: str) -> List[str]:
        """Expand *term* using WordNet synsets.

        Parameters
        ----------
        term : str
            The term to expand.

        Returns
        -------
        List[str]
            Synonym candidates from WordNet.
        """
        from nltk.corpus import wordnet
        from ..preprocessing.pipeline import _get_stopwords

        stopwords: set[str] = set(_get_stopwords())

        lemmatized = self._lemmatizer.lemmatize(term)
        synsets = wordnet.synsets(lemmatized)

        synonyms: List[str] = []
        seen: Set[str] = set()

        for syn in synsets:
            for lemma_name in syn.lemma_names():
                name = lemma_name.lower().replace("_", " ")
                if name in seen:
                    continue
                seen.add(name)
                if name == term:
                    continue
                if name in stopwords:
                    continue
                if " " in name:
                    continue
                synonyms.append(name)

        return synonyms

    def _expand_w2v(self, term: str) -> List[str]:
        """Expand *term* using Word2Vec ``most_similar``.

        Parameters
        ----------
        term : str
            The term to expand.

        Returns
        -------
        List[str]
            Synonym candidates from W2V, filtered by *min_similarity*.
        """
        try:
            similar = self._w2v_model.most_similar(
                term, topn=self._max_synonyms * 2
            )
        except KeyError:
            return []

        result: List[str] = []
        for candidate, sim in similar:
            if sim >= self._min_similarity:
                result.append(candidate)
        return result
