<div align="center">

# 📚 local-rag

### Chat with your own documents — **100% local. No API keys. No cloud. $0.**

A tiny but complete **Retrieval-Augmented Generation (RAG)** project: it reads
your files, finds the passages that matter, and lets a local LLM answer your
questions — grounded in your documents and citing its sources.

[![Python](https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-000000)](https://ollama.com/)
[![ChromaDB](https://img.shields.io/badge/vector%20db-ChromaDB-ff6f61)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

![local-rag web app: asking a question and getting an answer grounded in the documents, with source citations and similarity scores](docs/screenshot.jpg)

## ✨ Why this project

Most RAG demos quietly send your documents to a paid cloud API. This one does
**everything on your machine**:

- 🔒 **Private** — your files never leave your computer.
- 💸 **Free** — no OpenAI/Anthropic key, no usage bill.
- 🔌 **Offline** — once the model is pulled, it runs with no internet.
- 🧩 **Readable** — a small, commented codebase you can actually understand.

> A clear, end-to-end example of the pattern behind every "chat with your docs"
> product — built from scratch, not glued together with a framework.

## 🧠 What is RAG? (30-second version)

A language model only knows what it was trained on, and it makes things up when
it doesn't know. **RAG** fixes that: before answering, it *retrieves* the most
relevant passages from your documents and hands them to the model as context, so
the answer is grounded in real sources instead of guesswork.

## 🏗️ How it works

```mermaid
flowchart LR
    A[📄 Your documents<br/>.md / .txt / .pdf] --> B[✂️ Chunk]
    B --> C[🔢 Embed locally<br/>sentence-transformers]
    C --> D[(🗄️ ChromaDB<br/>vector store)]
    Q[❓ Your question] --> E[🔢 Embed question]
    E --> F[🔎 Retrieve top-k<br/>similar chunks]
    D --> F
    F --> G[🤖 Ollama LLM<br/>answers from context]
    G --> H[✅ Grounded answer<br/>+ sources]
```

**Indexing** (once): load → chunk → embed → store.
**Querying** (per question): embed question → retrieve top-k chunks → the LLM
answers using only those chunks, and cites them.

## 🧰 Tech stack

| Part | Tool | Why |
|------|------|-----|
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Fast, local, no API |
| Vector store | **ChromaDB** (persistent, on disk) | Simple, great for learning |
| LLM | **Ollama** (`llama3.2` by default) | Runs models locally, free |
| Web UI | **Streamlit** | Clean chat interface in a few lines |
| Docs | `pypdf` | Reads PDFs alongside Markdown/text |

## 🚀 Quickstart

**1. Install [Ollama](https://ollama.com) and pull a model**
```bash
ollama pull llama3.2
```

**2. Install the Python dependencies**
```bash
pip install -r requirements.txt
```

**3. Build the index from the sample docs in `data/`**
```bash
python cli.py index
```

**4. Ask away**

Web app (recommended):
```bash
streamlit run app.py
```
…or straight from the terminal:
```bash
python cli.py ask "What is RAG and why does it exist?"
python cli.py chat
```

## 💬 Using your own documents

1. Drop `.md`, `.txt`, or `.pdf` files into the **`data/`** folder.
2. Rebuild the index (the **Rebuild index** button in the web app, or
   `python cli.py index`).
3. Ask questions about them.

## 📁 Project structure

```
local-rag/
├── rag/
│   ├── config.py      # all settings in one place (env-overridable)
│   ├── ingest.py      # load documents + chunk them
│   ├── store.py       # ChromaDB vector store + local embeddings
│   ├── llm.py         # thin Ollama client
│   └── pipeline.py    # retrieve → build prompt → generate (the RAG core)
├── data/              # your documents (ships with two samples)
├── app.py             # Streamlit web UI
├── cli.py             # command-line interface
├── requirements.txt
└── .env.example       # optional configuration
```

## 🎓 Concepts this project demonstrates

- Document **chunking** with overlap, and why chunk size is a trade-off.
- **Embeddings** and cosine similarity for semantic search.
- A **persistent vector database** (ChromaDB) instead of re-embedding every run.
- **Top-k retrieval** and prompt construction.
- **Grounding** the LLM in context + returning **source citations** to fight
  hallucination.
- A clean separation of concerns: ingest → store → retrieve → generate.

## 🛠️ Configuration

Everything has a sensible default. To change anything, copy `.env.example` to
`.env` and edit it (model, `top_k`, chunk size, embedding model, Ollama host).

## 📄 License

[MIT](LICENSE) — free to use, fork, and build on.

<div align="center">
<sub>Built to learn RAG by building it — end to end, and entirely on-device.</sub>
</div>
