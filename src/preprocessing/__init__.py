"""Preprocessing module for the IR system."""

from .pipeline import PreprocessingPipeline
from .factory import nltk_pipeline, lemmatizing_pipeline, minimal_pipeline

__all__ = [
    "PreprocessingPipeline",
    "nltk_pipeline",
    "lemmatizing_pipeline",
    "minimal_pipeline",
]
