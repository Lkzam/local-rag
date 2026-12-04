"""Streamlit web UI for the local RAG assistant.

Run it with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from rag import answer_question, build_index, config
from rag.llm import OllamaLLM
from rag.store import get_collection

st.set_page_config(page_title="Local RAG", page_icon="📚", layout="centered")

st.title("📚 Local RAG")
st.caption("Chat with your own documents — 100% local, no API keys, no cloud.")

# --- Sidebar: setup & controls -------------------------------------------
with st.sidebar:
    st.header("⚙️ Setup")

    llm = OllamaLLM()
    ollama_ready = llm.is_available()
    if ollama_ready:
        st.success(f"Ollama ready · `{config.OLLAMA_MODEL}`")
    else:
        st.error("Ollama is not reachable.")
        st.caption("Start Ollama and pull the model:")
        st.code(f"ollama pull {config.OLLAMA_MODEL}", language="bash")

    try:
        indexed = get_collection().count()
    except Exception:
        indexed = 0
    st.metric("Indexed chunks", indexed)

    if st.button("🔄 (Re)build index from ./data", use_container_width=True):
        with st.spinner("Reading, chunking and embedding documents..."):
            n = build_index()
        st.success(f"Indexed {n} chunks.")
        st.rerun()

    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, config.TOP_K)

    st.divider()
    st.caption(
        "Drop your own `.md`, `.txt` or `.pdf` files into the **data/** folder, "
        "then rebuild the index."
    )

# --- Chat -----------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask something about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not ollama_ready:
            st.warning("Start Ollama first (see the sidebar), then ask again.")
        elif indexed == 0:
            st.warning("No documents indexed yet — click **(Re)build index** in the sidebar.")
        else:
            with st.spinner("Retrieving and thinking..."):
                answer = answer_question(question, top_k=top_k, llm=llm)
            st.markdown(answer.text)
            if answer.sources:
                with st.expander("📎 Sources used"):
                    for s in answer.sources:
                        st.markdown(
                            f"- **{s['source']}** · chunk {s['chunk']} · similarity `{s['score']}`"
                        )
            st.session_state.messages.append({"role": "assistant", "content": answer.text})
