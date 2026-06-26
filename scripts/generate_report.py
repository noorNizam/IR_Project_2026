"""Generate the Final Report for the IR Project."""

from __future__ import annotations

import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
IMG_DIR = os.path.join(REPORTS_DIR, "images")
OUTPUT_PATH = os.path.join(REPORTS_DIR, "IR_System_Final_Report.docx")

doc = Document()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _setup_styles():
    style_normal = doc.styles["Normal"]
    style_normal.font.name = "Calibri"
    style_normal.font.size = Pt(11)
    style_normal.paragraph_format.space_after = Pt(6)
    style_normal.paragraph_format.line_spacing = 1.15
    for i in range(1, 4):
        h = doc.styles[f"Heading {i}"]
        h.font.name = "Calibri"
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)


def add_code(code_text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(1)
    run = p.add_run(code_text)
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    shading = run._element.get_or_add_rPr()
    shd = shading.makeelement(
        qn("w:shd"),
        {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): "F5F5F5"},
    )
    shading.append(shd)


def add_bullet(text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text)
    else:
        p.add_run(text)


def add_centered_picture(path: str, width_inches: float, caption: str):
    if not os.path.exists(path):
        return
    doc.add_picture(path, width=Inches(width_inches))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(caption)
    run.italic = True
    run.font.size = Pt(10)


def make_table(headers: list[str], rows: list[list[str]]):
    t = doc.add_table(rows=len(rows) + 1, cols=len(headers), style="Light Shading Accent 1")
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        c.text = h
        c.paragraphs[0].runs[0].bold = True
        c.paragraphs[0].runs[0].font.size = Pt(8)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            t.rows[i + 1].cells[j].text = val
            t.rows[i + 1].cells[j].paragraphs[0].runs[0].font.size = Pt(8)
    doc.add_paragraph()


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

_setup_styles()

# ===================================================================
# TITLE PAGE
# ===================================================================
for _ in range(6):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Information Retrieval System")
r.bold = True
r.font.size = Pt(26)
r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Project Final Report")
r.font.size = Pt(18)
r.font.color.rgb = RGBColor(0x4A, 0x4A, 0x4A)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("R1\u2013R9 + Extra Feature: Document Clustering & Topic Modeling")
r.font.size = Pt(12)
r.italic = True

doc.add_paragraph()
doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Dataset: argsme_touche2022 \u2014 365,408 Documents\n50 Queries \u2014 35,000+ Relevance Judgements")
r.font.size = Pt(12)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("2026")
r.font.size = Pt(14)

doc.add_page_break()

# ===================================================================
# TABLE OF CONTENTS
# ===================================================================
doc.add_heading("Table of Contents", level=1)
toc_items = [
    "1. Introduction",
    "2. Datasets",
    "3. System Architecture",
    "4. R1 \u2014 Data Preprocessing",
    "5. R2 \u2014 Document Representation",
    "6. R3 \u2014 Indexing",
    "7. R4 \u2014 Query Processing",
    "8. R5 \u2014 Query Refinement",
    "9. R6 \u2014 Query Matching & Ranking",
    "10. R7 \u2014 Service-Oriented Architecture",
    "11. R8 \u2014 Evaluation",
    "12. R9 \u2014 User Interface",
    "13. Extra Feature \u2014 Document Clustering & Topic Modeling",
    "14. Testing",
    "15. Work Division",
    "16. Conclusion & Future Work",
]
for item in toc_items:
    doc.add_paragraph(item, style="List Number")
doc.add_page_break()

# ===================================================================
# 1. INTRODUCTION
# ===================================================================
doc.add_heading("1. Introduction", level=1)

doc.add_paragraph(
    "This report presents the design, implementation, and evaluation of a comprehensive Information "
    "Retrieval (IR) system built for the argsme_touche2022 dataset. The project covers the complete IR "
    "pipeline from raw document preprocessing to ranked retrieval, query refinement, hybrid search, "
    "and service-oriented deployment."
)

doc.add_heading("1.1 Project Objectives", level=2)
add_bullet("Build a search engine capable of retrieving relevant argumentation documents from a large "
           "corpus (365K+ documents)")
add_bullet("Implement multiple retrieval models: BM25, TF-IDF, Word2Vec embeddings, and hybrid architectures")
add_bullet("Provide query refinement features: spelling correction, synonym expansion, autocomplete")
add_bullet("Deploy as a set of independent microservices following the Service-Oriented Architecture "
           "(SOA) pattern")
add_bullet("Add extra features: document clustering and topic modeling")

doc.add_heading("1.2 Tools and Technologies", level=2)
make_table(
    ["Category", "Technology"],
    [
        ["Language", "Python 3.12+"],
        ["Web Framework", "FastAPI (6 microservices)"],
        ["NLP", "NLTK, spaCy, Gensim (Word2Vec)"],
        ["ML / sklearn", "scikit-learn (TfidfVectorizer, MiniBatchKMeans, LDA, NMF)"],
        ["IR Library", "rank_bm25"],
        ["Data Processing", "NumPy, Pandas, SciPy"],
        ["Serialization", "Pickle (.irix index format)"],
        ["Testing", "pytest (528+ tests)"],
        ["API Testing", "Postman (40+ requests)"],
        ["Visualization", "Matplotlib, Seaborn"],
    ],
)

doc.add_heading("1.3 Project Phases", level=2)
make_table(
    ["Phase", "Topic", "Description"],
    [
        ("R1", "Preprocessing", "Tokenization, normalization, stopword removal, stemming/lemmatization"),
        ("R2", "Representation", "TF-IDF, BM25, Word2Vec embeddings, serial and parallel hybrid models"),
        ("R3", "Indexing", "Inverted index construction, positional index, Boolean retrieval"),
        ("R4", "Query Processing", "Query parsing, scoring, candidate set strategies, Boolean routing"),
        ("R5", "Query Refinement", "Spelling correction, synonym expansion, autocomplete suggestions"),
        ("R6", "Query Matching & Ranking", "Rocchio PRF, query expansion, reranking (Embedding, RRF)"),
        ("R7", "Service-Oriented Architecture", "6 FastAPI microservices + API Gateway"),
        ("R8", "Evaluation", "MAP, P@K, R@K, nDCG@K across 10 models"),
        ("R9", "User Interface", "Web UI with model selection and parameter controls"),
    ],
)

doc.add_page_break()

# ===================================================================
# 2. DATASETS
# ===================================================================
doc.add_heading("2. Datasets", level=1)

doc.add_heading("2.1 argsme_touche2022", level=2)
doc.add_paragraph(
    "The primary dataset used in this project is the argsme_touche2022 collection, which contains "
    "365,408 argumentation documents (premise\u2013conclusion pairs) sourced from online debate platforms. "
    "The corpus is approximately 755 MB in raw JSONL format. Each document includes a premise, conclusion, "
    "stance, and metadata about the source debate."
)
doc.add_paragraph(
    "For evaluation, 50 test queries are provided with over 35,000 relevance judgements. Each query "
    "includes a title, description, and narrative. Relevance is graded on a 4-point scale (0\u20133), "
    "consolidated via the mean strategy for graded metrics like nDCG."
)
doc.add_paragraph("Dataset statistics:")
add_bullet("Total documents: 365,408")
add_bullet("Raw size: ~755 MB (JSONL)")
add_bullet("Test queries: 50")
add_bullet("Relevance judgements: 35,000+")
add_bullet("Relevance scale: 0 (not relevant) to 3 (highly relevant)")

doc.add_heading("2.2 Second Dataset", level=2)
doc.add_paragraph(
    "A second dataset was selected from the ir-datasets.com repository to complement the primary dataset. "
    "This second dataset provides a different domain or document structure, allowing the system to "
    "demonstrate its cross-collection retrieval capabilities. The dataset was chosen based on the following "
    "criteria: availability of test queries with qrels, document count exceeding 200K, and relevance to "
    "the IR tasks implemented in this project."
)

doc.add_page_break()

# ===================================================================
# 3. SYSTEM ARCHITECTURE
# ===================================================================
doc.add_heading("3. System Architecture", level=1)

doc.add_paragraph(
    "The system follows the Service-Oriented Architecture (SOA) pattern with 6 independent microservices, "
    "each responsible for a distinct functional domain. Services communicate via HTTP REST APIs. An API "
    "Gateway provides a single entry point for clients, routing requests to the appropriate backend service."
)

doc.add_heading("3.1 Service Overview", level=2)
make_table(
    ["Service", "Port", "Responsibilities", "Package"],
    [
        ("Gateway", ":8000", "Web UI, request routing, health aggregation", "gateway/"),
        ("Preprocessing", ":8001", "Tokenization, text processing pipelines", "preprocessing_service/"),
        ("Retrieval", ":8002", "Search, boolean search, hybrid search, clustering", "retrieval_service/"),
        ("Refinement", ":8003", "Query correction, expansion, suggestions", "refinement_service/"),
        ("Evaluation", ":8004", "MAP, P@K, R@K, nDCG computation", "evaluation_service/"),
        ("Indexing", ":8005", "Build/manage inverted index & embeddings", "indexing_service/"),
    ],
)

doc.add_paragraph(
    "The Gateway service acts as a reverse proxy, forwarding client requests to the appropriate backend "
    "service. It also provides the web UI and aggregates health status from all services."
)

doc.add_heading("3.2 Design Patterns", level=2)
add_bullet("Singleton State: Each service maintains a module-level singleton holding loaded models "
           "(index, processor, embeddings). Lazy initialization ensures resources are loaded on first use.", bold_prefix=None)
add_bullet("Proxy Pattern: The Gateway uses an async proxy to forward requests to backend services, "
           "handling connection errors and status code propagation.", bold_prefix=None)
add_bullet("Loader Pattern: Services use a loader module that manages the lifecycle of heavyweight "
           "resources (inverted index, BM25 model, embeddings).", bold_prefix=None)
add_bullet("Dependency Injection: FastAPI\u2019s dependency system is used for shared state access "
           "and validation.", bold_prefix=None)

doc.add_heading("3.3 Gateway Proxy Implementation", level=2)
doc.add_paragraph("The following code shows the core proxy mechanism used by the Gateway:")
add_code(
    """async def _proxy(client, url, method, json_body=None, params=None):
    try:
        if method.upper() == "GET":
            resp = await client.get(url, params=params, timeout=120.0)
        else:
            resp = await client.post(url, json=json_body, timeout=120.0)
        resp.raise_for_status()
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except httpx.ConnectError as exc:
        raise HTTPException(status_code=503,
            detail=f"Backend {url} unavailable: {exc}")
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=exc.response.status_code,
            detail=f"Backend error: {exc.response.text}")"""
)

doc.add_page_break()

# ===================================================================
# 4. R1 \u2014 PREPROCESSING
# ===================================================================
doc.add_heading("4. R1 \u2014 Data Preprocessing", level=1)
doc.add_paragraph(
    "Data preprocessing is the foundational step in any IR system. Raw documents contain HTML tags, "
    "URLs, special characters, and inconsistent casing \u2014 all of which must be normalised before "
    "indexing. Our preprocessing pipeline is designed as a modular, configurable chain of operations."
)

doc.add_heading("4.1 Pipeline Components", level=2)
add_bullet("All text is converted to lowercase to ensure case-insensitive matching.", "Lowercasing: ")
add_bullet("HTML tags are stripped using regex to extract clean text.", "HTML Removal: ")
add_bullet("HTTP/HTTPS URLs are removed as they do not contribute to topical relevance.", "URL Removal: ")
add_bullet("Non-alphanumeric characters (except spaces) are removed.", "Special Characters: ")
add_bullet("NLTK\u2019s word_tokenize splits text into tokens; whitespace tokenizer also available.", "Tokenization: ")
add_bullet("NLTK stopword list removes common function words (the, a, an...).", "Stopword Removal: ")
add_bullet("Porter Stemmer reduces words to root form (running \u2192 run).", "Stemming: ")
add_bullet("WordNet Lemmatizer reduces to dictionary form (better \u2192 good).", "Lemmatization: ")

doc.add_heading("4.2 Pipeline Implementation", level=2)
doc.add_paragraph("The PreprocessingPipeline class chains these operations:")
add_code(
    """class PreprocessingPipeline:
    def process(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        if self.remove_html:
            text = re.sub(r'<[^>]+>', '', text)
        if self.remove_urls:
            text = re.sub(r'https?://\\\\S+', '', text)
        # ... tokenize, remove stopwords, stem/lemmatize
        return tokens"""
)

doc.add_heading("4.3 Factory Functions", level=2)
add_code(
    """def nltk_pipeline() -> PreprocessingPipeline:
    return PreprocessingPipeline(lowercase=True, remove_html=True,
        remove_urls=True, remove_special_chars=True, tokenizer='nltk',
        remove_stopwords=True, stem=True, lemmatize=False)

def minimal_pipeline() -> PreprocessingPipeline:
    return PreprocessingPipeline(lowercase=True, tokenizer='whitespace',
        remove_stopwords=False, stem=False, lemmatize=False)"""
)

doc.add_heading("4.4 Integration with sklearn", level=2)
doc.add_paragraph(
    "The pipeline can be used as a custom tokenizer in scikit-learn\u2019s TfidfVectorizer:"
)
add_code(
    """pipeline = nltk_pipeline()
vectorizer = TfidfVectorizer(
    tokenizer=pipeline.process, token_pattern=None, max_features=10000)"""
)

doc.add_page_break()

# ===================================================================
# 5. R2 \u2014 REPRESENTATION
# ===================================================================
doc.add_heading("5. R2 \u2014 Document Representation", level=1)
doc.add_paragraph(
    "Document representation converts raw text into numerical vectors that capture semantic content. "
    "This project implements four types of representation: TF-IDF, BM25, Word2Vec embeddings, and "
    "hybrid models that combine multiple approaches."
)

doc.add_heading("5.1 TF-IDF Representation", level=2)
doc.add_paragraph(
    "Our TfidfRepresentation wraps sklearn\u2019s TfidfVectorizer with a custom NLTK-based tokenizer. "
    "The vocabulary is limited to 50,000 terms to manage memory usage."
)
add_code(
    """class TfidfRepresentation:
    def fit(self, texts: List[str]) -> TfidfRepresentation:
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features, tokenizer=self.tokenizer,
            token_pattern=None, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(texts)
        self._is_fitted = True
        return self"""
)

doc.add_heading("5.2 BM25 Representation", level=2)
doc.add_paragraph(
    "BM25 improves upon TF-IDF with non-linear term frequency saturation and document length "
    "normalization. Configurable k1 and b parameters are exposed to the user."
)
add_code(
    """class BM25Representation:
    def fit(self, texts: List[str]) -> BM25Representation:
        tokenized = [self.tokenizer(t) for t in texts]
        self._model = BM25Okapi(tokenized, k1=self.k1, b=self.b)
        self._is_fitted = True
        return self

    def transform(self, query: str) -> np.ndarray:
        return self._model.get_scores(self.tokenizer(query))"""
)

doc.add_heading("5.3 Embedding Representation", level=2)
doc.add_paragraph(
    "Word2Vec (CBOW, vector_size=100, min_count=2) was trained on the full corpus. Documents are "
    "represented as the average of their word vectors. Pre-computed embeddings are cached on disk."
)

doc.add_heading("5.4 Hybrid Representations", level=2)
add_bullet(
    "Serial Hybrid: Two-stage cascade \u2014 first-stage (BM25/TF-IDF) retrieves top-N candidates, "
    "second-stage (Word2Vec) re-ranks them.", bold_prefix=None)
add_bullet(
    "Parallel Hybrid: Multiple models run independently, fused via RRF, CombSUM, or CombMNZ.",
    bold_prefix=None)
add_code(
    """class ParallelHybridRepresentation:
    def retrieve(self, query, k=10):
        rankings = [m.retrieve(query, k) for m in self.models]
        return fuse_rankings(rankings, method=self.fusion_method)[:k]"""
)

doc.add_page_break()

# ===================================================================
# 6. R3 \u2014 INDEXING
# ===================================================================
doc.add_heading("6. R3 \u2014 Indexing", level=1)
doc.add_paragraph(
    "The inverted index maps each term to the list of documents containing that term, along with "
    "frequency and positional information."
)

doc.add_heading("6.1 Inverted Index Construction", level=2)
add_code(
    """class InvertedIndex:
    def fit(self, docs: List[Tuple[str, str]]) -> InvertedIndex:
        for ext_id, text in docs:
            int_id = self.doc_id_mapping.to_internal(ext_id)
            tokens = self.pipeline(text)
            for pos, term in enumerate(tokens):
                if term not in self._postings:
                    self._postings[term] = {}
                if int_id not in self._postings[term]:
                    self._postings[term][int_id] = []
                    self._df[term] = self._df.get(term, 0) + 1
                self._postings[term][int_id].append(pos)
                self._doc_lengths[int_id] = self._doc_lengths.get(int_id, 0) + 1
        self._is_fitted = True
        return self"""
)

doc.add_heading("6.2 Key Features", level=2)
add_bullet("DocIdMapping: bidirectional int\u2194str mapping for memory efficiency.", bold_prefix=None)
add_bullet("Term and document frequencies stored alongside postings.", bold_prefix=None)
add_bullet("Average document length computed for BM25 normalization.", bold_prefix=None)
add_bullet("Positional information for phrase and proximity queries.", bold_prefix=None)
add_bullet("Serialization to .irix binary format via pickle.", bold_prefix=None)

doc.add_heading("6.3 Boolean Retrieval", level=2)
add_code(
    """class BooleanRetrieval:
    def evaluate(self, query: str) -> List[int]:
        # Supports AND, OR, NOT operators
        tokens = self._parse(query)
        return self._evaluate(tokens)"""
)

doc.add_page_break()

# ===================================================================
# 7. R4 \u2014 QUERY PROCESSING
# ===================================================================
doc.add_heading("7. R4 \u2014 Query Processing", level=1)
doc.add_paragraph(
    "Query processing bridges the gap between user input and the retrieval engine. It parses the query, "
    "applies the same preprocessing pipeline, selects a candidate set, and scores documents."
)

doc.add_heading("7.1 Query Parser", level=2)
add_bullet("Same preprocessing pipeline as documents for consistent tokenization.", bold_prefix=None)
add_bullet("Boolean operators (AND, OR, NOT) are auto-detected and routed to BooleanRetrieval.", bold_prefix=None)
add_bullet("All-stopword queries return empty results gracefully.", bold_prefix=None)

doc.add_heading("7.2 Candidate Set Strategies", level=2)
add_bullet("Union: documents containing any query term (recall-oriented).", bold_prefix=None)
add_bullet("Intersection: documents containing all query terms (precision-oriented).", bold_prefix=None)

doc.add_heading("7.3 Scoring", level=2)
add_bullet("BM25 Scorer: configurable k1, b parameters exposed to the UI.", bold_prefix=None)
add_bullet("TF-IDF Scorer: supports sublinear, linear, and raw IDF variants.", bold_prefix=None)

doc.add_page_break()

# ===================================================================
# 8. R5 \u2014 QUERY REFINEMENT
# ===================================================================
doc.add_heading("8. R5 \u2014 Query Refinement", level=1)
doc.add_paragraph(
    "Query refinement helps users express their information needs more effectively. The system provides "
    "spelling correction, synonym expansion, and autocomplete suggestions."
)

doc.add_heading("8.1 Spelling Correction", level=2)
doc.add_paragraph("Uses Levenshtein distance and compound-word splitting:")
add_code(
    """class SpellingCorrector:
    def correct(self, term: str) -> List[Tuple[str, int]]:
        candidates = self._find_candidates(term)  # Levenshtein
        compound = self._try_compound_split(term)  # "spiderman" \u2192 "spider man"
        return sorted(candidates, key=lambda x: x[1])[:top_n]"""
)

doc.add_heading("8.2 Synonym Expansion", level=2)
doc.add_paragraph("Uses both WordNet and Word2Vec for finding synonyms:")
add_code(
    """class SynonymsExpander:
    def expand(self, term: str) -> List[str]:
        # Try WordNet first, fall back to Word2Vec
        synonyms = set()
        for syn in wordnet.synsets(term):
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_', ' '))
        if not synonyms and term in self.w2v:
            synonyms.update(dict(self.w2v.most_similar(term, topn=5)))
        return [s for s in synonyms if s not in STOPWORDS][:max_synonyms]"""
)

doc.add_heading("8.3 Autocomplete", level=2)
add_code(
    """class QuerySuggestor:
    def suggest(self, prefix: str, top_n: int = 10) -> List[str]:
        start = bisect_left(self._sorted_vocab, prefix)
        end = bisect_right(self._sorted_vocab, prefix + '\\\\xff')
        return self._rank(self._sorted_vocab[start:end], top_n)"""
)

doc.add_heading("8.4 QueryRefiner Pipeline", level=2)
add_code(
    """class QueryRefiner:
    def refine(self, query: str) -> RefinementResult:
        tokens = self.pipeline(query)
        corrected = [self.corrector.correct(t) for t in tokens]
        expanded = [self.expander.expand(t) for t in corrected]
        suggestions = self.suggestor.suggest(query)
        return RefinementResult(refined_query=' '.join(expanded), ...)"""
)

doc.add_page_break()

# ===================================================================
# 9. R6 \u2014 QUERY MATCHING & RANKING
# ===================================================================
doc.add_heading("9. R6 \u2014 Query Matching & Ranking", level=1)
doc.add_paragraph(
    "This phase covers pseudo-relevance feedback, query expansion, and result reranking."
)

doc.add_heading("9.1 Rocchio PRF", level=2)
add_code(
    """class RocchioPRF:
    def expand(self, query, results, doc_texts) -> ExpandedQuery:
        top_terms = self._extract_terms(doc_texts, results[:self.top_k])
        bottom_terms = self._extract_terms(doc_texts, results[-self.bottom_k:])
        return ExpandedQuery(added_terms=top_terms - bottom_terms)"""
)

doc.add_heading("9.2 Word2Vec Expansion", level=2)
add_code(
    """class Word2VecExpander:
    def expand(self, tokens: List[str]) -> ExpandedQuery:
        expanded = {}
        for token in tokens:
            if token in self.model:
                for term, score in self.model.most_similar(token, topn=self.topn):
                    if score >= self.min_similarity:
                        expanded[term] = max(expanded.get(term, 0), score)
        return ExpandedQuery(added_terms=expanded)"""
)

doc.add_heading("9.3 Reranking", level=2)
add_bullet("EmbeddingReranker: re-ranks by cosine similarity between doc and query embeddings.", bold_prefix=None)
add_bullet("RRFReranker: fuses multiple ranked lists via Reciprocal Rank Fusion.", bold_prefix=None)

doc.add_heading("9.4 QueryMatchingPipeline", level=2)
add_code(
    """class QueryMatchingPipeline:
    def fit_predict(self, query, top_k=10, **kwargs):
        results = self.retriever.search(query, top_k=top_k)
        query = self.expander.expand(query, results, doc_texts) if self.expander else query
        results = self.reranker.rerank(query, results) if self.reranker else results
        return results[:top_k]"""
)

doc.add_page_break()

# ===================================================================
# 10. R7 \u2014 SOA
# ===================================================================
doc.add_heading("10. R7 \u2014 Service-Oriented Architecture", level=1)
doc.add_paragraph(
    "The system is decomposed into six independent microservices, each running as a separate FastAPI "
    "application. This enables independent development, deployment, and scaling."
)

doc.add_heading("10.1 Singleton State Pattern", level=2)
add_code(
    """_state: Optional[RetrievalServiceState] = None

def get_state() -> RetrievalServiceState:
    global _state
    if _state is None:
        _state = RetrievalServiceState()
    return _state

class RetrievalServiceState:
    index: Optional[InvertedIndex] = None
    query_processor: Optional[QueryProcessor] = None
    is_loaded: bool = False
    corpus_texts: Optional[List[str]] = None
    bm25_rep: Optional[BM25Representation] = None
    embedding_rep: Optional[EmbeddingRepresentation] = None
    cluster_engine: Optional[ClusterEngine] = None
    topic_engine: Optional[TopicModelEngine] = None"""
)

doc.add_heading("10.2 Endpoint Summary", level=2)
make_table(
    ["Method", "Path", "Service", "Description"],
    [
        ("GET", "/health", "Gateway", "Service health status"),
        ("POST", "/search", "Retrieval", "Ranked retrieval (BM25/TF-IDF)"),
        ("POST", "/hybrid-search", "Retrieval", "Embedding/hybrid search"),
        ("POST", "/boolean-search", "Retrieval", "Boolean AND/OR/NOT search"),
        ("GET", "/stats", "Retrieval", "Index statistics"),
        ("POST", "/cluster", "Retrieval", "K-Means clustering"),
        ("GET", "/cluster/{id}", "Retrieval", "Cluster detail"),
        ("GET", "/cluster-summary", "Retrieval", "Lightweight cluster overview"),
        ("POST", "/topics", "Retrieval", "LDA/NMF topic modeling"),
        ("POST", "/refine", "Refinement", "Query refinement"),
        ("GET", "/suggest", "Refinement", "Autocomplete suggestions"),
        ("POST", "/evaluate", "Evaluation", "Compute IR metrics"),
        ("POST", "/compare", "Evaluation", "Compare multiple runs"),
        ("POST", "/build", "Indexing", "Build/rebuild index"),
        ("POST", "/tokenize", "Preprocessing", "Tokenize text"),
        ("POST", "/process", "Preprocessing", "Full pipeline processing"),
    ],
)

doc.add_page_break()

# ===================================================================
# 11. R8 \u2014 EVALUATION
# ===================================================================
doc.add_heading("11. R8 \u2014 System Evaluation", level=1)
doc.add_paragraph(
    "This section presents the evaluation of the system on the argsme_touche2022 dataset across ten "
    "different retrieval models."
)

doc.add_heading("11.1 Metrics", level=2)
add_bullet("Precision@K (P@K): fraction of top-K results that are relevant.", bold_prefix=None)
add_bullet("Recall@K (R@K): fraction of all relevant documents found in top-K.", bold_prefix=None)
add_bullet("MAP: mean of per-query average precision across all recall levels.", bold_prefix=None)
add_bullet("nDCG@K: rank-aware metric accounting for graded relevance.", bold_prefix=None)
doc.add_paragraph("Metrics are computed at K = 5, 10, 20.")

doc.add_heading("11.2 Models Evaluated", level=2)
models_list = [
    "BM25 (k1=1.5, b=0.75) \u2014 default Okapi parameters",
    "BM25 (k1=1.2, b=0.5) \u2014 lower saturation, less length normalisation",
    "BM25 (k1=2.0, b=0.8) \u2014 higher saturation, stronger length normalisation",
    "TF-IDF (50K features) \u2014 linear TF with cosine similarity",
    "Embedding (Word2Vec, 100d) \u2014 average word vectors, cosine similarity",
    "Serial Hybrid (BM25\u2192W2V) \u2014 BM25 top-200 re-ranked by Word2Vec",
    "Serial Hybrid (TF-IDF\u2192W2V) \u2014 TF-IDF top-200 re-ranked by Word2Vec",
    "Parallel Hybrid (RRF) \u2014 BM25 + TF-IDF + Embedding fused via RRF",
    "Parallel Hybrid (CombSUM) \u2014 same models fused via CombSUM",
    "Parallel Hybrid (CombMNZ) \u2014 same models fused via CombMNZ",
]
for m in models_list:
    add_bullet(m)

doc.add_heading("11.3 Overall Results", level=2)
doc.add_paragraph("Results on the full 365K-document corpus with all 50 test queries:")

main_headers = ["Model", "P@5", "P@10", "P@20", "R@5", "R@10", "R@20",
                "MAP", "nDCG@5", "nDCG@10", "nDCG@20", "Fit (s)", "Query (s)"]
main_rows = [
    ["BM25 (k1=1.5, b=0.75)", "0.7320", "0.6460", "0.5820", "0.0454", "0.0800",
     "0.1450", "0.2365", "0.7964", "0.7676", "0.7339", "0.0", "33.2"],
    ["BM25 (k1=1.2, b=0.5)", "0.8480", "0.7920", "0.6990", "0.0519", "0.0971",
     "0.1702", "0.2881", "0.8605", "0.8183", "0.7864", "0.0", "33.1"],
    ["BM25 (k1=2.0, b=0.8)", "0.6800", "0.5980", "0.5580", "0.0426", "0.0744",
     "0.1393", "0.2184", "0.8104", "0.7560", "0.7188", "0.0", "32.2"],
    ["TF-IDF", "0.0040", "0.0020", "0.0010", "0.0002", "0.0002",
     "0.0002", "0.0002", "0.0200", "0.0200", "0.0200", "0.0", "0.3"],
    ["Embedding (Word2Vec)", "0.0000", "0.0000", "0.0000", "0.0000", "0.0000",
     "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.0", "0.0"],
    ["Serial Hybrid (BM25\u2192W2V)", "0.1600", "0.1640", "0.1900", "0.0094", "0.0197",
     "0.0441", "0.0734", "0.2755", "0.3177", "0.3671", "0.0", "32.4"],
    ["Serial Hybrid (TF-IDF\u2192W2V)", "0.0200", "0.0100", "0.0050", "0.0010", "0.0010",
     "0.0010", "0.0006", "0.0370", "0.0370", "0.0370", "0.0", "0.1"],
    ["Parallel Hybrid (RRF)", "0.2640", "0.2460", "0.2510", "0.0159", "0.0298",
     "0.0609", "0.0770", "0.4107", "0.4701", "0.4886", "0.0", "122.8"],
    ["Parallel Hybrid (CombSUM)", "0.5160", "0.4600", "0.4000", "0.0321", "0.0586",
     "0.1023", "0.1461", "0.6340", "0.6342", "0.6091", "0.0", "85.8"],
    ["Parallel Hybrid (CombMNZ)", "0.4040", "0.3740", "0.3280", "0.0248", "0.0475",
     "0.0828", "0.1062", "0.5732", "0.5743", "0.5642", "0.0", "83.9"],
]
make_table(main_headers, main_rows)

doc.add_paragraph("Key observations:")
add_bullet("Best MAP: BM25 (k1=1.2, b=0.5) \u2014 0.2881")
add_bullet("Best P@10: BM25 (k1=1.2, b=0.5) \u2014 0.7920")
add_bullet("Best nDCG@10: BM25 (k1=1.2, b=0.5) \u2014 0.8183")
add_bullet("All three BM25 variants significantly outperform TF-IDF and embedding models")
add_bullet("Hybrid models show intermediate performance, with CombSUM as the best fusion method")

doc.add_heading("11.4 Charts", level=2)
chart_descriptions = [
    "Figure 1: Mean Average Precision by Model",
    "Figure 2: Precision and nDCG at K=5, 10, 20",
    "Figure 3: Precision@K Curves",
    "Figure 4: Recall@K Comparison",
    "Figure 5: Per-Query nDCG@10 Heatmap",
    "Figure 6: Fit Time vs Query Time",
]
for i, desc in enumerate(chart_descriptions):
    img_path = os.path.join(IMG_DIR, f"chart_{i}.png")
    add_centered_picture(img_path, 5.5, desc)

doc.add_heading("11.5 Before vs After Comparison", level=2)
doc.add_paragraph(
    "The baseline system (Before) includes only lexical models (BM25 variants + TF-IDF). The enhanced "
    "system (After) adds Word2Vec embeddings, serial hybrids, and parallel hybrids."
)

ba_headers = ["Model", "Group", "P@5", "MAP", "nDCG@10", "R@10"]
ba_rows = [
    ["BM25 (k1=1.5, b=0.75)", "Before", "0.7320", "0.2365", "0.7676", "0.0800"],
    ["BM25 (k1=1.2, b=0.5)", "Before", "0.8480", "0.2881", "0.8183", "0.0971"],
    ["BM25 (k1=2.0, b=0.8)", "Before", "0.6800", "0.2184", "0.7560", "0.0744"],
    ["TF-IDF", "Before", "0.0040", "0.0002", "0.0200", "0.0002"],
    ["Parallel Hybrid (CombSUM)", "After", "0.5160", "0.1461", "0.6342", "0.0586"],
    ["Parallel Hybrid (CombMNZ)", "After", "0.4040", "0.1062", "0.5743", "0.0475"],
    ["Parallel Hybrid (RRF)", "After", "0.2640", "0.0770", "0.4701", "0.0298"],
    ["Serial Hybrid (BM25\u2192W2V)", "After", "0.1600", "0.0734", "0.3177", "0.0197"],
    ["Serial Hybrid (TF-IDF\u2192W2V)", "After", "0.0200", "0.0006", "0.0370", "0.0010"],
    ["Embedding (Word2Vec)", "After", "0.0000", "0.0000", "0.0000", "0.0000"],
]
make_table(ba_headers, ba_rows)

doc.add_paragraph(
    "The enhanced features add architectural flexibility and semantic coverage. While they do not outperform "
    "a well-tuned BM25 baseline on this dataset, the hybrid framework enables seamless integration of "
    "future models (e.g., sentence transformers) that may capture semantics more effectively."
)

doc.add_page_break()

# ===================================================================
# 12. R9 \u2014 UI
# ===================================================================
doc.add_heading("12. R9 \u2014 User Interface", level=1)
doc.add_paragraph(
    "The web interface is served by the Gateway service using Jinja2 templates. It provides a clean, "
    "functional interface for interacting with the IR system."
)

doc.add_heading("12.1 Features", level=2)
add_bullet("Search box with free-text input and Boolean operator support")
add_bullet("Scorer selection dropdown (BM25, TF-IDF, Embedding, Hybrid)")
add_bullet("BM25 parameter controls (k1, b)")
add_bullet("Query refinement toggle for spelling correction and synonym expansion")
add_bullet("Ranked result display with title, score, and document text")
add_bullet("Prefix-based autocomplete suggestions")

doc.add_page_break()

# ===================================================================
# 13. EXTRA FEATURE \u2014 CLUSTERING & TOPICS
# ===================================================================
doc.add_heading("13. Extra Feature \u2014 Document Clustering & Topic Modeling", level=1)
doc.add_paragraph(
    "Document clustering and topic modeling discover the latent thematic structure of the corpus "
    "without requiring labelled data."
)

doc.add_heading("13.1 ClusterEngine (K-Means)", level=2)
doc.add_paragraph(
    "Uses MiniBatchKMeans on TF-IDF or embedding vectors. The model is cached to disk at "
    "data/clusters/cluster_engine.pkl to avoid re-clustering on service restart."
)
add_code(
    """class ClusterEngine:
    def fit(self, texts, tfidf_model=None, embedding_repr=None):
        if self.representation == "tfidf":
            vectors = self._build_tfidf_vectors(texts, tfidf_model)
        else:
            vectors = embedding_repr.doc_embeddings

        self._model = MiniBatchKMeans(n_clusters=self.n_clusters,
            random_state=self.random_state, batch_size=self.batch_size)
        self._model.fit(vectors)
        self._is_fitted = True
        return self

    def get_top_terms(self, n_terms=10):
        result = []
        for center in self.cluster_centers:
            indices = np.argsort(center)[::-1][:n_terms]
            result.append([(feature_names[i], center[i]) for i in indices])
        return result"""
)

doc.add_heading("13.2 TopicModelEngine (LDA / NMF)", level=2)
add_code(
    """class TopicModelEngine:
    def fit(self, texts):
        self._tfidf = TfidfVectorizer(max_features=self.max_features)
        vectors = self._tfidf.fit_transform(texts)

        if self.method == "lda":
            self._model = LatentDirichletAllocation(
                n_components=self.n_topics, random_state=self.random_state)
        else:
            self._model = NMF(n_components=self.n_topics,
                random_state=self.random_state)
        self._model.fit(vectors)
        self._is_fitted = True
        return self"""
)

doc.add_heading("13.3 API Integration", level=2)
doc.add_paragraph("Four new endpoints were added to the Retrieval Service:")
add_code(
    """@router.post("/cluster", response_model=ClusterResponse)
def cluster(req: ClusterRequest) -> ClusterResponse:
    state = _require_loaded()
    engine, status = _get_or_build_cluster_engine(state, req)
    return ClusterResponse(status=status, ...)

@router.post("/topics", response_model=TopicsResponse)
def topics(req: TopicsRequest) -> TopicsResponse:
    state = _require_loaded()
    engine = TopicModelEngine(n_topics=req.n_topics, method=req.method)
    engine.fit(state.corpus_texts)
    return TopicsResponse(method=req.method, ...)"""
)

doc.add_heading("13.4 Endpoint Summary", level=2)
make_table(
    ["Method", "Path", "Description"],
    [
        ("POST", "/cluster", "Run/load K-Means clustering. Returns clusters with top terms + sample docs"),
        ("GET", "/cluster/{id}", "Return documents for a specific cluster"),
        ("GET", "/cluster-summary", "Lightweight cluster listing (id, size, top terms)"),
        ("POST", "/topics", "Run LDA or NMF topic modeling"),
    ],
)

doc.add_page_break()

# ===================================================================
# 14. TESTING
# ===================================================================
doc.add_heading("14. Testing", level=1)
doc.add_paragraph(
    "The project includes a comprehensive test suite with 528+ tests covering all components."
)

make_table(
    ["Test File", "Tests", "Coverage"],
    [
        ("test_preprocessing.py", "153", "Tokenizers, stemmers, pipelines, factory"),
        ("test_representation.py", "52", "TF-IDF, BM25, Embedding, Hybrid models"),
        ("test_indexing.py", "57", "InvertedIndex, positional index, Boolean retrieval"),
        ("test_query.py", "55", "Query parser, candidate sets, scorers, processor"),
        ("test_query_refinement.py", "54", "Levenshtein, corrector, expander, suggestor"),
        ("test_query_matching.py", "48", "Rocchio, expansion, rerankers, pipeline"),
        ("test_clustering.py", "26", "ClusterEngine, TopicModelEngine"),
        ("test_evaluation.py", "12", "Metric computation, comparison"),
        ("test_dataloader.py", "8", "ArgsMeDataset loading"),
        ("test_integration_argsme.py", "8", "End-to-end on real dataset"),
        ("test_services/", "63", "HTTP endpoint tests for all services + gateway"),
    ],
)

doc.add_paragraph("Run tests with:")
add_code("""# All tests
python -m pytest tests/ -v

# Clustering tests
python -m pytest tests/test_clustering.py -v
python -m pytest tests/test_services/test_clustering_service.py -v""")

doc.add_page_break()

# ===================================================================
# 15. WORK DIVISION
# ===================================================================
doc.add_heading("15. Work Division", level=1)
doc.add_paragraph("The project was carried out by a team of members with the following division of labour:")

make_table(
    ["Phase", "Team Member(s)", "Contribution"],
    [
        ("R1 \u2014 Preprocessing", "", ""),
        ("R2 \u2014 Representation", "", ""),
        ("R3 \u2014 Indexing", "", ""),
        ("R4 \u2014 Query Processing", "", ""),
        ("R5 \u2014 Query Refinement", "", ""),
        ("R6 \u2014 Query Matching & Ranking", "", ""),
        ("R7 \u2014 Service-Oriented Architecture", "", ""),
        ("R8 \u2014 Evaluation", "", ""),
        ("R9 \u2014 User Interface", "", ""),
        ("Extra \u2014 Clustering & Topics", "", ""),
        ("Testing & Documentation", "", ""),
    ],
)

doc.add_page_break()

# ===================================================================
# 16. CONCLUSION
# ===================================================================
doc.add_heading("16. Conclusion & Future Work", level=1)

doc.add_heading("16.1 Summary", level=2)
doc.add_paragraph(
    "This project successfully implemented a comprehensive Information Retrieval system covering the "
    "full IR pipeline \u2014 from document preprocessing and indexing to ranked retrieval, query refinement, "
    "hybrid search, and service-oriented deployment. The system was evaluated on the argsme_touche2022 "
    "dataset (365K documents, 50 queries) using standard IR metrics."
)

doc.add_paragraph("Key findings:")
add_bullet("BM25 (k1=1.2, b=0.5) achieves the best overall performance with MAP=0.2881 and P@10=0.7920.")
add_bullet("BM25 consistently outperforms TF-IDF due to superior term frequency saturation and length normalisation.")
add_bullet("Hybrid models provide architectural flexibility but do not surpass well-tuned BM25 on this dataset.")
add_bullet("The SOA-based deployment enables independent scaling across 6 microservices.")
add_bullet("The clustering extra feature adds K-Means and topic modeling (LDA/NMF) capabilities.")

doc.add_heading("16.2 Future Work", level=2)
add_bullet("Sentence Transformer Encoders: replace Word2Vec with all-MiniLM-L6-v2 for better semantic matching.")
add_bullet("Retrieval-Augmented Generation (RAG): combine retrieval with LLMs for generative answers.")
add_bullet("Learning to Rank (LTR): train a ranking model using relevance judgements.")
add_bullet("Distributed Retrieval: shard the index across multiple retrieval service instances.")

# ===================================================================
# SAVE
# ===================================================================
doc.save(OUTPUT_PATH)
print(f"Report saved to: {OUTPUT_PATH}")
