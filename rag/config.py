"""Central configuration for the local RAG pipeline.

Every tunable lives here, so the rest of the code stays clean and free of magic
numbers. Each value can also be overridden with an environment variable (or a
`.env` file), which makes the app easy to reconfigure without touching code.
"""
from __future__ import annotations

import os
from pathlib import Path

# Load a .env file if one exists (optional dependency — ignored if missing).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# --- Paths ----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT_DIR / "data"))
DB_DIR = Path(os.getenv("RAG_DB_DIR", ROOT_DIR / ".chroma"))

# --- Vector store ---------------------------------------------------------
COLLECTION_NAME = "documents"
# Local sentence-transformer model used to turn text into embeddings.
# Small, fast, and downloaded automatically on first run (~90 MB).
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# --- Chunking -------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))        # characters per chunk
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))  # overlap between chunks

# --- Retrieval ------------------------------------------------------------
TOP_K = int(os.getenv("RAG_TOP_K", "4"))                    # chunks fed to the LLM

# --- LLM (Ollama, runs locally) -------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# --- Ingestion ------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
