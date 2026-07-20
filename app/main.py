"""
RAG Q&A API
-----------
Upload documents, then ask questions and get answers with cited sources.

Run locally:
    uvicorn app.main:app --reload

Endpoints:
    GET  /health          -> health check
    POST /ingest           -> upload a document (pdf/txt) into the vector store
    POST /ask               -> ask a question, get an answer + source chunks
    DELETE /reset          -> clear the vector store
"""

import os
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.rag_engine import RAGEngine

app = FastAPI(
    title="RAG Q&A API",
    description="Upload documents and ask questions with source-cited answers.",
    version="1.0.0",
)

UPLOAD_DIR = Path("uploaded_docs")
UPLOAD_DIR.mkdir(exist_ok=True)

# Single shared RAG engine instance (loads/creates the Chroma store on disk)
engine = RAGEngine()


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """
    Accepts a PDF or TXT file, splits it into chunks, embeds them,
    and stores them in the vector database.
    """
    allowed_ext = {".pdf", ".txt"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_ext:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'. Use PDF or TXT.")

    # Save upload to disk with a unique name to avoid collisions
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = UPLOAD_DIR / saved_name
    with open(saved_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        num_chunks = engine.ingest_file(str(saved_path), original_name=file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {e}")

    return {
        "message": "Document ingested successfully",
        "filename": file.filename,
        "chunks_added": num_chunks,
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """
    Answers a question using retrieval-augmented generation over
    all previously ingested documents. Returns the answer plus the
    source chunks used, so the response is traceable.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = engine.ask(request.question, top_k=request.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")

    return JSONResponse(content=result)


@app.delete("/reset")
def reset_store():
    """Clears all ingested documents from the vector store."""
    engine.reset()
    return {"message": "Vector store cleared."}
