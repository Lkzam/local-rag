"""local-rag — a tiny, fully local Retrieval-Augmented Generation pipeline.

Public API:
    build_index()        -> (re)build the vector index from ./data
    search(query)        -> return the most relevant chunks
    answer_question(q)   -> run the full RAG pipeline and get a grounded answer
"""
from __future__ import annotations

from . import config
from .llm import OllamaLLM
from .pipeline import Answer, answer_question
from .store import build_index, search

__all__ = [
    "config",
    "OllamaLLM",
    "Answer",
    "answer_question",
    "build_index",
    "search",
]
