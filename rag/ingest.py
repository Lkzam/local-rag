"""Load documents from the data directory and split them into overlapping chunks.

Chunking matters in RAG: chunks that are too big bury the relevant sentence in
noise, while chunks that are too small lose context. A small overlap keeps ideas
that straddle a boundary from being cut in half.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass
class Chunk:
    """A single piece of a document, ready to be embedded and stored."""

    text: str
    source: str
    index: int


def _read_file(path: Path) -> str:
    """Return the plain text of a .md, .txt, or .pdf file."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into chunks of `size` characters that overlap by `overlap`."""
    text = text.strip()
    if not text:
        return []
    step = max(1, size - overlap)
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def load_chunks(data_dir: Path | None = None) -> list[Chunk]:
    """Read every supported file under `data_dir` and return all their chunks."""
    data_dir = Path(data_dir or config.DATA_DIR)
    chunks: list[Chunk] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
            continue
        raw = _read_file(path)
        for i, piece in enumerate(_chunk_text(raw, config.CHUNK_SIZE, config.CHUNK_OVERLAP)):
            chunks.append(Chunk(text=piece, source=path.name, index=i))
    return chunks
