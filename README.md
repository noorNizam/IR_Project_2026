# IR Project — Information Retrieval System

A service-oriented information retrieval system built on the **argsme Touché 2022**
argument corpus (**365,408 documents**). It implements multiple retrieval models
(TF-IDF, BM25, Word2Vec embeddings, and serial/parallel hybrids), query refinement,
document clustering, and a standard IR evaluation suite (MAP, Recall, P@K, nDCG),
exposed through a set of FastAPI microservices with a web UI.

> Language: **Python 3.10+** · Dataset: a single corpus (`argsme_touche2022`)

---

## Features

- **Preprocessing** — tokenization, normalization, HTML/URL stripping, stopword removal,
  Porter stemming, WordNet lemmatization (NLTK).
- **Representation** — `TfidfRepresentation` (sklearn), `BM25Representation` (rank-bm25),
  `EmbeddingRepresentation` (gensim Word2Vec; optional Sentence-Transformers/BERT),
  `SerialHybrid` (retrieve → rerank), `ParallelHybrid` (fusion: RRF / CombSUM / CombMNZ).
- **Indexing** — inverted index + positional index, variable-byte/gamma/delta compression,
  binary `.irix` serialization, Boolean retrieval (AND/OR/NOT).
- **Query processing** — same preprocessing pipeline as documents; BM25/TF-IDF scoring;
  candidate-set strategies.
- **Query refinement** — spelling correction (Levenshtein), synonym expansion
  (WordNet + Word2Vec), autocomplete; Rocchio PRF and co-occurrence expansion.
- **Evaluation** — MAP, Precision@K, Recall@K, nDCG@K; before/after (basic vs. enhanced)
  comparison; charts.
- **Extra feature** — document clustering (MiniBatchKMeans) and topic modeling (LDA/NMF).
- **SOA** — 6 independent FastAPI services behind an API gateway with a web UI.

## Architecture

| Service        | Port | Responsibility                                   |
|----------------|------|--------------------------------------------------|
| Gateway        | 8000 | Single entry point, web UI, request routing      |
| Preprocessing  | 8001 | Tokenization / text processing                   |
| Retrieval      | 8002 | Index search, BM25/TF-IDF, Boolean, hybrid, clustering |
| Refinement     | 8003 | Spelling correction, expansion, autocomplete     |
| Evaluation     | 8004 | IR metric computation (MAP, nDCG, P@K, R@K)       |
| Indexing       | 8005 | Build / manage the inverted index + embeddings   |

Services communicate over HTTP; the gateway proxies requests to the appropriate backend.

---

## Quick Start

### 1. Install dependencies

Dependencies are declared in `pyproject.toml`. Install them (Python 3.10+):

```bash
pip install nltk scikit-learn rank-bm25 gensim fastapi uvicorn httpx numpy pandas jinja2 pydantic scipy
# optional, only for the Sentence-Transformers/BERT encoder:
# pip install sentence-transformers
```

Download the required NLTK data:

```bash
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 averaged_perceptron_tagger_eng
```

### 2. Get the dataset

The dataset is **not** committed (it is downloadable — see `.gitignore`). 

Download it from: https://drive.google.com/file/d/1HB6a2u7sIZvyQZ3-gL2F--QTuXG2P6lk/view?usp=sharing

Then Place it under
`argsme_touche2022/`:

```
argsme_touche2022/
├── docs.jsonl       # 365,408 argument documents
├── queries.jsonl    # 50 test queries
└── qrels.tsv        # relevance judgements
```

### 3. Build the index

```bash
python scripts/build_full_index.py            # full corpus
# python scripts/build_full_index.py --sample 10000   # quick sample
```

### 4. (Optional) Train Word2Vec embeddings

Required for the embedding and hybrid scorers:

```bash
python scripts/train_embeddings.py            # writes data/embeddings/{word2vec.model, doc_embeddings.npy}
```

### 5. Run the services

```powershell
powershell -File scripts/run_services.ps1
```

Then open the web UI at **http://127.0.0.1:8000**.

The UI lets you pick the scorer (BM25 / TF-IDF / Embedding / Serial Hybrid / Parallel
Hybrid), toggle Basic vs. Basic+Extra mode, adjust BM25 `k1`/`b`, choose the fusion method,
run Boolean queries, and browse document clusters/topics.

---

## Evaluation (R8)

Run the full evaluation over the 10 models, then generate the charts:

```bash
python scripts/r8_run_evaluation.py     # -> reports/eval_all_models.json, reports/eval_per_query.json
python scripts/r8_generate_charts.py    # -> reports/charts/*.png
```

### Key results (full corpus, 50 queries)

| Model | MAP | P@10 | nDCG@10 |
|-------|-----|------|---------|
| **BM25 (k1=1.2, b=0.5)** | **0.2881** | **0.7920** | **0.8183** |
| BM25 (default k1=1.5, b=0.75) | 0.2365 | 0.6460 | 0.7676 |
| BM25 (k1=2.0, b=0.8) | 0.2184 | 0.5980 | 0.7560 |
| Parallel Hybrid (CombSUM) | 0.1461 | 0.4600 | 0.6342 |
| TF-IDF | 0.1188 | 0.3960 | 0.5862 |
| Parallel Hybrid (CombMNZ) | 0.1062 | 0.3740 | 0.5743 |
| Parallel Hybrid (RRF) | 0.0770 | 0.2460 | 0.4701 |
| Serial Hybrid (BM25→W2V) | 0.0734 | 0.1640 | 0.3177 |
| Serial Hybrid (TF-IDF→W2V) | 0.0197 | 0.0700 | 0.1696 |
| Embedding (Word2Vec) | 0.0083 | 0.0680 | 0.1499 |

Tuned BM25 is the strongest model. Mean-pooled Word2Vec is the weakest (static averaged
embeddings carry little discriminative signal on long argument documents), which is why
the W2V-based hybrids do not surpass BM25.

---

## Project Structure

```
├── scripts/             # Index build, embedding training, evaluation, charts, service launcher
├── src/
│   ├── dataloader/      # Dataset reader, qrels parser
│   ├── preprocessing/   # Tokenizers, cleaners, pipeline, factory
│   ├── representation/  # TF-IDF, BM25, Embedding, Serial/Parallel hybrids
│   ├── indexing/        # Inverted/positional index, compression, serialization, Boolean
│   ├── query/           # Query parser, scorers, processor
│   ├── query_refinement/# Spelling, synonyms, suggestions
│   ├── query_matching/  # PRF, expansion, reranking, clustering
│   ├── evaluation/      # IR metrics (MAP, nDCG, P@K, R@K)
│   └── services/        # 6 FastAPI microservices (+ gateway UI)
├── tests/               # pytest suite
└── pyproject.toml       # Dependencies & pytest config
```

## Testing

```bash
python -m pytest tests/ -v
```

---

## Notes

- Reproducible / large artifacts are **git-ignored** to keep the repo small:
  the dataset (`argsme_touche2022/`), models & embeddings & index (`data/`), and all
  evaluation outputs, charts, and caches (`reports/`). Regenerate them with the scripts above.
