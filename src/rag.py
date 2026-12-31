"""RAG ingestion, chunking, and retrieval with FAISS + Ollama embeddings and TF-IDF fallback."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import AppConfig


@dataclass
class IndexSummary:
    """Summary returned after building the document index."""

    backend: str  # "faiss_ollama" or "tfidf_fallback"
    document_count: int
    chunk_count: int
    filenames: List[str]
    note: str = ""


def extract_documents_from_bytes(filename: str, data: bytes) -> List[Document]:
    """Extract LangChain Documents from PDF, TXT, or Markdown file bytes."""
    suffix = Path(filename).suffix.lower()
    docs: List[Document] = []

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": idx},
                    )
                )
    elif suffix in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": 1},
                )
            )
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}' for '{filename}'. Use PDF, TXT, or MD."
        )

    return docs


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """Split documents into overlapping chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


class RAGKnowledgeBase:
    """Unified RAG store that prefers Ollama+FAISS locally and falls back to TF-IDF."""

    def __init__(self) -> None:
        self.chunks: List[Document] = []
        self.filenames: List[str] = []
        self.backend: str = "none"
        self.note: str = ""
        self._faiss_store = None
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None

    @property
    def is_ready(self) -> bool:
        return bool(self.chunks) and self.backend != "none"

    def clear(self) -> None:
        self.chunks = []
        self.filenames = []
        self.backend = "none"
        self.note = ""
        self._faiss_store = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

    def build_index(
        self,
        raw_documents: List[Document],
        config: AppConfig,
    ) -> IndexSummary:
        """Chunk documents and index them with FAISS (Ollama) or TF-IDF fallback."""
        if not raw_documents:
            raise ValueError("No readable text was found in the uploaded document(s).")

        chunks = chunk_documents(
            raw_documents,
            chunk_size=config.rag_chunk_size,
            chunk_overlap=config.rag_chunk_overlap,
        )
        if not chunks:
            raise ValueError("Document splitting produced zero text chunks.")

        self.chunks = chunks
        self.filenames = sorted(
            {str(doc.metadata.get("source", "unknown")) for doc in raw_documents}
        )
        self._faiss_store = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        # Prefer real vector embeddings via Ollama + FAISS when running locally.
        if config.llm_provider == "ollama":
            try:
                from langchain_community.vectorstores import FAISS
                from langchain_ollama import OllamaEmbeddings

                embeddings = OllamaEmbeddings(
                    model=config.ollama_embed_model,
                    base_url=config.ollama_base_url,
                )
                self._faiss_store = FAISS.from_documents(chunks, embeddings)
                self.backend = "faiss_ollama"
                self.note = f"Indexed with FAISS + Ollama ({config.ollama_embed_model})."
                return IndexSummary(
                    backend=self.backend,
                    document_count=len(self.filenames),
                    chunk_count=len(chunks),
                    filenames=self.filenames,
                    note=self.note,
                )
            except Exception as exc:
                self.note = (
                    f"Ollama embeddings unavailable ({exc}); "
                    "using lightweight TF-IDF retrieval fallback."
                )
        else:
            self.note = (
                "Cloud mode active — using lightweight TF-IDF retrieval "
                "(no heavy embedding model required)."
            )

        # Lightweight, zero-dependency-download fallback so cloud deploy always works.
        texts = [c.page_content for c in chunks]
        self._tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
        self.backend = "tfidf_fallback"

        return IndexSummary(
            backend=self.backend,
            document_count=len(self.filenames),
            chunk_count=len(chunks),
            filenames=self.filenames,
            note=self.note,
        )

    def retrieve(self, query: str, top_k: int = 4) -> List[Tuple[Document, float]]:
        """Return up to top_k (Document, relevance_score) pairs."""
        if not self.is_ready or not query.strip():
            return []

        k = max(1, min(top_k, len(self.chunks)))

        if self.backend == "faiss_ollama" and self._faiss_store is not None:
            results = self._faiss_store.similarity_search_with_score(query, k=k)
            # Convert FAISS L2 distance to a bounded 0..1 similarity-like score.
            return [(doc, float(1.0 / (1.0 + dist))) for doc, dist in results]

        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            q_vec = self._tfidf_vectorizer.transform([query])
            scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
            ranked_indices = np.argsort(scores)[::-1][:k]
            return [
                (self.chunks[int(idx)], float(scores[int(idx)]))
                for idx in ranked_indices
            ]

        return []

    @staticmethod
    def format_context(results: List[Tuple[Document, float]]) -> tuple[str, List[dict]]:
        """Format retrieved chunks for grounded prompting and UI citations."""
        context_blocks: List[str] = []
        sources: List[dict] = []

        for idx, (doc, score) in enumerate(results, start=1):
            source = str(doc.metadata.get("source", "document"))
            page = doc.metadata.get("page", 1)
            tag = f"Source {idx}"
            excerpt = doc.page_content.strip()
            context_blocks.append(f"[{tag} | {source}, p.{page}]\n{excerpt}")
            sources.append(
                {
                    "tag": tag,
                    "source": source,
                    "page": page,
                    "score": round(score, 3),
                    "excerpt": excerpt[:320] + ("..." if len(excerpt) > 320 else ""),
                }
            )

        return "\n\n---\n\n".join(context_blocks), sources
