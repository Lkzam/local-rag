# What is RAG?

RAG stands for **Retrieval-Augmented Generation**. It is a technique for making a
large language model (LLM) answer questions using a specific set of documents
instead of relying only on what the model memorized during training.

## Why RAG exists

A plain LLM has two big limitations:

1. **Knowledge cutoff** — it only knows what was in its training data, so it is
   unaware of your private documents, recent events, or internal company data.
2. **Hallucination** — when it does not know something, it often invents a
   confident-sounding but wrong answer.

RAG fixes both by giving the model the relevant source text *at question time*.

## How RAG works

A RAG pipeline has two phases.

**Indexing (done once, ahead of time):**
1. Load your documents (PDFs, Markdown, text, web pages).
2. Split them into small **chunks**.
3. Convert each chunk into an **embedding** — a vector of numbers that captures
   its meaning.
4. Store those vectors in a **vector database**.

**Querying (done for every question):**
1. Embed the user's question with the same model.
2. **Retrieve** the chunks whose embeddings are most similar to the question.
3. Put those chunks into the prompt as context.
4. The LLM **generates** an answer grounded in that context, and can cite its
   sources.

## Key terms

- **Embedding**: a numeric vector representing the meaning of a piece of text.
  Texts with similar meanings have embeddings that are close together.
- **Chunk**: a small slice of a document. Good chunking keeps answers focused.
- **Vector database**: a store optimized for finding the nearest vectors to a
  query vector (e.g. ChromaDB, FAISS, pgvector, Pinecone).
- **Top-k retrieval**: fetching the `k` most relevant chunks for each question.
- **Grounding**: forcing the model to answer from the retrieved context so it
  does not hallucinate.
