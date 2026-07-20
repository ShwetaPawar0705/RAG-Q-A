"""
Streamlit frontend for the RAG Q&A API.

Run the FastAPI backend first:
    uvicorn app.main:app --reload

Then run this:
    streamlit run streamlit_app.py
"""

import streamlit as st
import requests

API_BASE_URL = "http://localhost:8000"

st.set_page_config(page_title="RAG Q&A", page_icon="📄", layout="wide")

st.title("📄 RAG Q&A")
st.caption("Upload a document, then ask questions about it. Answers are grounded in the document with source citations.")

# ---- Session state ----
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingested_files" not in st.session_state:
    st.session_state.ingested_files = []

# ---- Sidebar: document upload + status ----
with st.sidebar:
    st.header("📁 Documents")

    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])

    if uploaded_file is not None:
        if st.button("Ingest document", type="primary", use_container_width=True):
            with st.spinner(f"Processing {uploaded_file.name}..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                    response = requests.post(f"{API_BASE_URL}/ingest", files=files, timeout=120)

                    if response.status_code == 200:
                        data = response.json()
                        st.success(f"✅ Added {data['chunks_added']} chunks from {data['filename']}")
                        st.session_state.ingested_files.append(uploaded_file.name)
                    else:
                        st.error(f"Failed: {response.json().get('detail', response.text)}")
                except requests.exceptions.ConnectionError:
                    st.error("Can't reach the API. Is it running at http://localhost:8000?")
                except Exception as e:
                    st.error(f"Error: {e}")

    if st.session_state.ingested_files:
        st.subheader("Ingested so far")
        for fname in st.session_state.ingested_files:
            st.write(f"• {fname}")

    st.divider()

    if st.button("🗑️ Reset vector store", use_container_width=True):
        try:
            response = requests.delete(f"{API_BASE_URL}/reset", timeout=30)
            if response.status_code == 200:
                st.session_state.ingested_files = []
                st.session_state.chat_history = []
                st.success("Vector store cleared.")
                st.rerun()
            else:
                st.error("Failed to reset.")
        except requests.exceptions.ConnectionError:
            st.error("Can't reach the API.")

    st.divider()
    top_k = st.slider("Number of source chunks to retrieve (top_k)", min_value=1, max_value=10, value=4)

# ---- Main: chat interface ----
for entry in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry["sources"]:
            with st.expander(f"📚 View {len(entry['sources'])} source(s)"):
                for i, src in enumerate(entry["sources"], start=1):
                    st.markdown(
                        f"**Source {i}** — `{src['source']}`"
                        + (f" (page {src['page']})" if src.get("page") is not None else "")
                        + f" · similarity score: `{src['similarity_score']}`"
                    )
                    st.caption(src["excerpt"])

question = st.chat_input("Ask a question about your uploaded documents...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/ask",
                    json={"question": question, "top_k": top_k},
                    timeout=60,
                )

                if response.status_code == 200:
                    data = response.json()
                    st.write(data["answer"])

                    if data["sources"]:
                        with st.expander(f"📚 View {len(data['sources'])} source(s)"):
                            for i, src in enumerate(data["sources"], start=1):
                                st.markdown(
                                    f"**Source {i}** — `{src['source']}`"
                                    + (f" (page {src['page']})" if src.get("page") is not None else "")
                                    + f" · similarity score: `{src['similarity_score']}`"
                                )
                                st.caption(src["excerpt"])

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": data["answer"],
                        "sources": data["sources"],
                    })
                else:
                    st.error(f"Error: {response.json().get('detail', response.text)}")
            except requests.exceptions.ConnectionError:
                st.error("Can't reach the API. Make sure it's running at http://localhost:8000")
            except Exception as e:
                st.error(f"Error: {e}")