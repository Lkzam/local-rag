# About this project (local-rag)

local-rag is a small, fully local Retrieval-Augmented Generation demo. It lets
you ask questions about your own documents, and it answers using only those
documents.

## What makes it "local"

- **Embeddings** are computed on your machine with a sentence-transformer model
  (`all-MiniLM-L6-v2`). No embedding API is called.
- **The vector database** is ChromaDB, stored on disk in a local `.chroma/`
  folder.
- **The language model** runs through Ollama, directly on your computer.

Because every part runs locally, the project needs **no API keys**, costs
nothing to run, and keeps your documents private.

## How to use your own documents

1. Put `.md`, `.txt`, or `.pdf` files into the `data/` folder.
2. Rebuild the index (the "Rebuild index" button in the web app, or
   `python cli.py index`).
3. Ask away — in the web app or with `python cli.py chat`.

## How the answer stays grounded

The system prompt tells the model to answer using only the retrieved context and
to admit when the documents do not contain the answer. Every answer also lists
the source files and chunks it used, so the response is auditable.

## Example questions to try

- "What is RAG and why does it exist?"
- "What is an embedding?"
- "Does this project send my data to the cloud?"
- "How do I add my own documents?"
