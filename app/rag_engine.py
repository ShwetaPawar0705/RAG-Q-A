"""
Core RAG logic: document loading, chunking, embedding, retrieval,
and answer generation with source citations.
"""

import os
import shutil

from dotenv import load_dotenv
load_dotenv()  # reads GROQ_API_KEY from a .env file in the project root, if present

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

PERSIST_DIR = "chroma_store"
COLLECTION_NAME = "rag_docs"

# Free local embedding model - no API key needed, runs on CPU
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SYSTEM_PROMPT = """You are a precise assistant answering questions using ONLY the provided context.
Rules:
- If the answer is not contained in the context, say "I don't have enough information in the provided documents to answer this."
- Do not make up information.
- Keep answers concise and directly grounded in the context.
"""


class RAGEngine:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=PERSIST_DIR,
        )

        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            raise RuntimeError(
                "GROQ_API_KEY environment variable not set. "
                "Get a free key at https://console.groq.com/keys"
            )

        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=groq_api_key,
            temperature=0,
        )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
        )

    def ingest_file(self, filepath: str, original_name: str) -> int:
        """Loads a file, splits it into chunks, embeds and stores them."""
        if filepath.lower().endswith(".pdf"):
            loader = PyPDFLoader(filepath)
        else:
            loader = TextLoader(filepath, encoding="utf-8")

        docs = loader.load()

        # Tag each doc with the original filename for citation purposes
        for d in docs:
            d.metadata["source"] = original_name

        chunks = self.splitter.split_documents(docs)
        if not chunks:
            return 0

        self.vectorstore.add_documents(chunks)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4) -> dict:
        """Retrieves relevant chunks and generates a grounded answer."""
        retrieved = self.vectorstore.similarity_search_with_score(question, k=top_k)

        if not retrieved:
            return {
                "answer": "I don't have enough information in the provided documents to answer this.",
                "sources": [],
            }

        context_blocks = []
        sources = []
        for doc, score in retrieved:
            context_blocks.append(doc.page_content)
            sources.append({
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", None),
                "similarity_score": round(float(score), 4),
                "excerpt": doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else ""),
            })

        context = "\n\n---\n\n".join(context_blocks)

        prompt = f"""{SYSTEM_PROMPT}

Context:
{context}

Question: {question}

Answer:"""

        response = self.llm.invoke(prompt)
        answer_text = response.content if hasattr(response, "content") else str(response)

        return {
            "answer": answer_text,
            "sources": sources,
        }

    def reset(self):
        """Clears all documents from the vector store without touching the folder on disk.

        Note: we deliberately avoid deleting the persist_directory folder itself.
        On Windows, ChromaDB's underlying SQLite file can still be held open by
        this process, so an rmtree() right after delete_collection() can fail
        with a PermissionError (file in use by another process).
        """
        try:
            self.vectorstore.delete_collection()
        except Exception:
            # Collection may already be empty/missing - safe to ignore and recreate
            pass

        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=PERSIST_DIR,
        )