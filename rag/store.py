"""A ChromaDB-backed vector store with local sentence-transformer embeddings.

ChromaDB keeps the embeddings on disk (in `.chroma/`) so the index survives
between runs, and the embedding model runs locally — nothing leaves your machine.
"""
from __future__ import annotations

from . import config
from .ingest import load_chunks


def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(config.DB_DIR))


def _embedding_fn():
    from chromadb.utils import embedding_functions

    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )


def get_collection():
    """Return the (persistent) collection, creating it if needed."""
    return _client().get_or_create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )


def build_index(reset: bool = True) -> int:
    """(Re)build the vector index from every document in the data directory.

    Returns the number of chunks indexed.
    """
    client = _client()
    if reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass  # Collection didn't exist yet — fine.

    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )

    chunks = load_chunks()
    if not chunks:
        return 0

    collection.add(
        ids=[f"{c.source}::{c.index}" for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source, "chunk": c.index} for c in chunks],
    )
    return len(chunks)


def search(query: str, top_k: int | None = None) -> list[dict]:
    """Return the `top_k` chunks most similar to `query`.

    Each hit is a dict with `text`, `source`, `chunk`, and a `score` in [0, 1]
    (higher is more relevant).
    """
    top_k = top_k or config.TOP_K
    collection = get_collection()
    result = collection.query(query_texts=[query], n_results=top_k)

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    hits: list[dict] = []
    for text, meta, dist in zip(documents, metadatas, distances):
        hits.append(
            {
                "text": text,
                "source": (meta or {}).get("source", "unknown"),
                "chunk": (meta or {}).get("chunk", 0),
                "score": round(1 - float(dist), 3),  # cosine distance -> similarity
            }
        )
    return hits
