"""Command-line interface for the local RAG assistant.

Examples:
    python cli.py index               # build the vector index from ./data
    python cli.py ask "What is RAG?"  # ask a single question
    python cli.py chat                # interactive chat loop
"""
from __future__ import annotations

import argparse
import sys

from rag import answer_question, build_index, config
from rag.llm import OllamaLLM


def _check_ollama() -> OllamaLLM | None:
    llm = OllamaLLM()
    if not llm.is_available():
        print(f"[!] Ollama model '{config.OLLAMA_MODEL}' is not available.")
        print("    1. Install & start Ollama:  https://ollama.com")
        print(f"    2. Pull the model:          ollama pull {config.OLLAMA_MODEL}")
        return None
    return llm


def _print_answer(answer) -> None:
    print("\n" + answer.text + "\n")
    if answer.sources:
        seen = set()
        print("Sources:")
        for s in answer.sources:
            key = (s["source"], s["chunk"])
            if key in seen:
                continue
            seen.add(key)
            print(f"  - {s['source']} (chunk {s['chunk']}, score {s['score']})")


def cmd_index(_args) -> None:
    print(f"Indexing documents from {config.DATA_DIR} ...")
    count = build_index()
    if count:
        print(f"Done. Indexed {count} chunks.")
    else:
        print("No supported documents (.md / .txt / .pdf) found in the data folder.")


def cmd_ask(args) -> None:
    llm = _check_ollama()
    if not llm:
        sys.exit(1)
    _print_answer(answer_question(args.question, llm=llm))


def cmd_chat(_args) -> None:
    llm = _check_ollama()
    if not llm:
        sys.exit(1)
    print("Local RAG chat — ask about your documents. Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        _print_answer(answer_question(question, llm=llm))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local RAG assistant — Ollama + ChromaDB, 100% offline."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="(re)build the vector index from ./data").set_defaults(func=cmd_index)

    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question", help="the question to ask")
    ask.set_defaults(func=cmd_ask)

    sub.add_parser("chat", help="interactive chat loop").set_defaults(func=cmd_chat)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
