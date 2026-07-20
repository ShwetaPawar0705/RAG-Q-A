# RAG Q&A API

A production-style Retrieval-Augmented Generation (RAG) API. Upload documents (PDF/TXT), then ask questions and get answers grounded in your documents — with source citations and similarity scores, so every answer is traceable back to its origin.

## Why this exists
Generic LLM chat can't answer questions about your private documents and is prone to hallucination. This API solves that with a retrieve-then-generate pipeline: relevant chunks are retrieved from a vector database first, and the LLM is instructed to answer only from that retrieved context.

## Architecture
```
Upload (PDF/TXT)
      |
      v
Chunking (RecursiveCharacterTextSplitter, 800 chars, 120 overlap)
      |
      v
Embedding (HuggingFace all-MiniLM-L6-v2, local, free)
      |
      v
ChromaDB (persistent vector store)

Question --> similarity search (top-k) --> context --> Groq LLM (llama-3.1-8b-instant) --> Answer + Sources
```

**Stack:** FastAPI · LangChain · ChromaDB · HuggingFace Sentence Transformers · Groq (Llama 3.1)

## Setup

```bash
git clone <your-repo-url>
cd rag-qa-api
pip install -r requirements.txt
cp .env.example .env
# Add your free Groq API key to .env (https://console.groq.com/keys)
```

## Run

```bash
export GROQ_API_KEY=your_key_here   # or use a .env loader
uvicorn app.main:app --reload
```

API docs (interactive): http://localhost:8000/docs

## Frontend (Streamlit)

A simple chat-style UI is included so you can use the API without writing curl commands.

Run the backend first (in one terminal):
```bash
uvicorn app.main:app --reload
```

Then, in a second terminal (same venv activated):
```bash
streamlit run streamlit_app.py
```

This opens a browser tab where you can:
- Upload a PDF/TXT from the sidebar and click "Ingest document"
- Ask questions in the chat box
- Expand "View sources" under each answer to see which chunks and similarity scores backed the response
- Reset the vector store with one click

## Example usage (API directly, without the UI)

**1. Ingest a document**
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@sample.pdf"
```
Response:
```json
{
  "message": "Document ingested successfully",
  "filename": "sample.pdf",
  "chunks_added": 14
}
```

**2. Ask a question**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?", "top_k": 4}'
```
Response:
```json
{
  "answer": "The refund policy allows returns within 30 days of purchase with a valid receipt.",
  "sources": [
    {
      "source": "sample.pdf",
      "page": 2,
      "similarity_score": 0.82,
      "excerpt": "All returns must be made within 30 days..."
    }
  ]
}
```

**3. Reset the store**
```bash
curl -X DELETE http://localhost:8000/reset
```

## Deployment
Deploys for free on [Render](https://render.com) or [Railway](https://railway.app):
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
- Set `GROQ_API_KEY` as an environment variable in the dashboard

## Possible extensions
- Swap Groq for a local Ollama model for fully offline inference
- Add reranking (e.g. Cohere rerank or a cross-encoder) to improve retrieval precision
- Add per-user document namespaces for multi-tenant use
- Add RAGAS evaluation harness to measure faithfulness/answer relevance

## License
MIT
