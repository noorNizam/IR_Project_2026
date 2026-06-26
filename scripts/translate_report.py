"""Translate the IR System Final Report from English to Arabic.

Preserves:
- Technical terms (libraries, metrics, models, class names, etc.) in English
- Inline code (backtick-quoted text) in English
- Code blocks (Consolas paragraphs) entirely
- Tables (all cell content) entirely
- Images and chart figures entirely
- Chart captions (italic, centered, starting with "Figure") in English

Sets document direction to right-to-left (RTL) for Arabic text.
"""

from __future__ import annotations

import os
import re
import sys
import time

from deep_translator import GoogleTranslator
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from lxml import etree

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
INPUT = os.path.join(
    os.path.dirname(__file__), "..", "reports", "IR_System_Final_Report.docx"
)
OUTPUT = INPUT.replace(".docx", "_AR.docx")
DELAY_BETWEEN_CALLS = 0.5  # seconds

# ---------------------------------------------------------------------------
# Technical terms that must stay in English
# ---------------------------------------------------------------------------
TECHNICAL_TERMS = sorted(
    [
        "FâstAPI", "scikit-learn", "NLTK", "spaCy", "Gensim", "NumPy",
        "Pandas", "SciPy", "Matplotlib", "Seaborn", "pytest", "Postman",
        "Jinja2", "Consolas", "Calibri",
        "BM25", "TF-IDF", "Word2Vec", "K-Means", "MiniBâthKMeans", "LDA",
        "NMF", "RRF", "CombSUM", "CombMNZ", "CBOW", "Rocchio PRF",
        "Rocchio", "Levenshtein",
        "MAP", "nDCG",
        "Precision@K", "Recall@K", "P@K", "R@K", "nDCG@K",
        "P@5", "P@10", "P@20", "R@5", "R@10", "R@20",
        "nDCG@5", "nDCG@10", "nDCG@20",
        "Precision@K", "Recall@K",
        "Service-Oriented Architecture", "SOA", "Singleton State",
        "Proxy Pattern", "Loader Pattern", "Dependency Injection",
        "Gateway", "Retrieval Service", "Preprocessing Service",
        "Refinement Service", "Evaluation Service", "Indexing Service",
        "InvertedIndex", "ClusterEngine", "TopicModelEngine",
        "PreprocessingPipeline", "DocIdMapping", "BooleanRetrieval",
        "QueryProcessor", "QueryMatchingPipeline", "QueryRefiner",
        "SpellingCorrector", "SynonymsExpander", "QuerySuggestor",
        "TfidfRepresentation", "BM25Okapi",
        "LatentDirichletAllocation",
        "argsme_touche2022", "ir-datasets.com",
        ":8000", ":8001", ":8002", ":8003", ":8004", ":8005",
        "JSONL", "irix", "pkl",
        "Python 3.12",
        "API Gateway", "IR",
        "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9",
        "R1â\u20ac\u201cR9",
    ],
    key=len,
    reverse=True,
)

TERM_PATTERN = re.compile("|".join(re.escape(t) for t in TECHNICAL_TERMS))
CODE_PATTERN = re.compile(r"`([^`]+)`")


# ---------------------------------------------------------------------------
# Protection helpers
# ---------------------------------------------------------------------------

def _protect(text: str) -> tuple[str, dict[str, str]]:
    """Wrap protected terms and inline code with @@ placeholders."""
    mapping: dict[str, str] = {}

    def _code(m: re.Match) -> str:
        ph = f"@@CODE_{len(mapping)}@@"
        mapping[ph] = m.group(1)
        return ph

    text = CODE_PATTERN.sub(_code, text)

    def _term(m: re.Match) -> str:
        ph = f"@@TERM_{len(mapping)}@@"
        mapping[ph] = m.group(0)
        return ph

    text = TERM_PATTERN.sub(_term, text)
    return text, mapping


def _restore(text: str, mapping: dict[str, str]) -> str:
    for ph, orig in mapping.items():
        text = text.replace(ph, orig)
    return text


# ---------------------------------------------------------------------------
# Paragraph classification
# ---------------------------------------------------------------------------

def _is_code_paragraph(para) -> bool:
    if not para.runs:
        return False
    return all(
        r.font.name == "Consolas" for r in para.runs if r.text.strip()
    )


def _is_chart_caption(para) -> bool:
    text = para.text.strip()
    if not text.startswith("Figure "):
        return False
    if para.alignment != WD_ALIGN_PARAGRAPH.CENTER:
        return False
    return True


def _set_rtl(para) -> None:
    pPr = para._element.get_or_add_pPr()
    bidi = pPr.find(qn("w:bidi"))
    if bidi is None:
        etree.SubElement(pPr, qn("w:bidi"))


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_text(text: str, translator: GoogleTranslator) -> str:
    if not text.strip():
        return text
    protected, mapping = _protect(text)
    try:
        result = translator.translate(protected)
    except Exception:
        result = text
    time.sleep(DELAY_BETWEEN_CALLS)
    return _restore(result, mapping)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    input_path = sys.argv[1] if len(sys.argv) > 1 else INPUT
    output_path = (
        sys.argv[2]
        if len(sys.argv) > 2
        else input_path.replace(".docx", "_AR.docx")
    )

    print(f"Reading: {input_path}")
    doc = Document(input_path)
    translator = GoogleTranslator(source="en", target="ar")

    total = len(doc.paragraphs)
    print(f"Processing {total} paragraphs...")

    for i, para in enumerate(doc.paragraphs):
        text = para.text

        # Skip empty paragraphs
        if not text.strip():
            continue

        # Skip code blocks (Consolas)
        if _is_code_paragraph(para):
            continue

        # Skip chart captions (italic centered "Figure ...")
        if _is_chart_caption(para):
            continue

        translated = translate_text(text, translator)

        # Replace run content – keep paragraph style intact
        for run in para.runs:
            run.text = ""
        if para.runs:
            para.runs[0].text = translated
        else:
            para.add_run(translated)

        _set_rtl(para)

        if (i + 1) % 30 == 0:
            done = i + 1
            print(f"  {done}/{total} paragraphs translated ({done/total*100:.0f}%)")

    # Final RTL pass on any paragraphs that may have been missed
    for para in doc.paragraphs:
        _set_rtl(para)

    print(f"Saving: {output_path}")
    doc.save(output_path)
    print("Done!")


if __name__ == "__main__":
    main()
