"""The RAG pipeline: retrieve the most relevant chunks, then have the local LLM
answer the question grounded strictly in them.

This "retrieve, then generate" step is the heart of RAG — the model answers from
your documents instead of from its own (possibly outdated or wrong) memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, store
from .llm import OllamaLLM

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "context provided. If the answer is not in the context, say you don't know "
    "based on the documents — do not make anything up. Be concise, and mention "
    "which source file(s) you used."
)

PROMPT_TEMPLATE = """Use only the context below to answer the question.

# Context
{context}

# Question
{question}

# Answer
"""


@dataclass
class Answer:
    """An answer plus the source chunks it was grounded in."""

    text: str
    sources: list[dict] = field(default_factory=list)


def _format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[source: {h['source']} #{h['chunk']}]\n{h['text']}" for h in hits)


def answer_question(question: str, top_k: int | None = None, llm: OllamaLLM | None = None) -> Answer:
    """Run the full RAG pipeline for a single question."""
    hits = store.search(question, top_k=top_k or config.TOP_K)
    if not hits:
        return Answer(
            text="No documents are indexed yet. Add files to ./data and build the index first.",
            sources=[],
        )

    prompt = PROMPT_TEMPLATE.format(context=_format_context(hits), question=question)
    llm = llm or OllamaLLM()
    reply = llm.generate(prompt, system=SYSTEM_PROMPT)
    return Answer(text=reply.strip(), sources=hits)
